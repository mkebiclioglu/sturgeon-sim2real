"""Per-frame post-processing and export (runs inside the simulation pod; numpy + OpenCV + imageio only).

Every exported column is listed with its provenance kind in docs/METADATA.md:
  ground_truth  exact simulator state (PhysX pose/velocity, renderer depth/segmentation, configured fish pose)
  simulated     a sensor reading = ground truth passed through a documented sensor model (noise, offsets)
  derived       computed from ground truth (accelerations by finite difference, projections, masks)
  configured    constant scene settings copied into each row for convenience
"""
from __future__ import annotations

import csv
import json
import math
import os

import cv2
import imageio.v3 as iio
import numpy as np

CLASSES = {"water": 0, "seabed": 1, "rock": 2, "atlantic_sturgeon": 3}
PATH_CLASSES = (("/World/Sturgeon", 3), ("/World/Rocks", 2), ("/World/Seabed", 1))
SEG_COLORS = {0: (20, 45, 110), 1: (150, 120, 60), 2: (90, 90, 90), 3: (235, 40, 40)}
P_ATM = 101325.0
BARO_OFFSET_BODY = np.array([-0.1, 0.0, -0.05])  # Bar30 position in the vehicle frame (estimated)
G = 9.81


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(M):
    tr = np.trace(M)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s])
    i = int(np.argmax(np.diag(M)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + M[i, i] - M[j, j] - M[k, k]) * 2
    q = np.zeros(4)
    q[0] = (M[k, j] - M[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (M[j, i] + M[i, j]) / s
    q[1 + k] = (M[k, i] + M[i, k]) / s
    return q


def euler_zyx(q):
    """roll, pitch, yaw (rad) from quaternion w,x,y,z."""
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def rle_encode(mask):
    """COCO uncompressed RLE (column-major)."""
    flat = mask.T.ravel().astype(np.uint8)
    counts, prev, run = [], 0, 0
    for v in flat:
        if v != prev:
            counts.append(run)
            run, prev = 0, v
        run += 1
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def imu_sample(t, pos, quat, v, w, acc_w, info, dev, rng):
    """ICM-20602-style IMU reading: body-frame specific force and angular rate + white noise (estimated densities)."""
    R = quat_to_mat(quat)
    imu = dev["sensors"]["imu"]
    rate = imu["rate_hz"]
    f_b = R.T @ (acc_w + np.array([0.0, 0.0, G]))
    w_b = R.T @ w
    sg = math.radians(imu["gyro_noise_dps_per_rthz"]) * math.sqrt(rate)
    sa = imu["accel_noise_ug_per_rthz"] * 1e-6 * G * math.sqrt(rate)
    return {"t_s": round(t, 6),
            "gt_specific_force_body_x": f_b[0], "gt_specific_force_body_y": f_b[1], "gt_specific_force_body_z": f_b[2],
            "gt_rate_body_x": w_b[0], "gt_rate_body_y": w_b[1], "gt_rate_body_z": w_b[2],
            "imu_accel_x": f_b[0] + rng.normal(0, sa), "imu_accel_y": f_b[1] + rng.normal(0, sa),
            "imu_accel_z": f_b[2] + rng.normal(0, sa),
            "imu_gyro_x": w_b[0] + rng.normal(0, sg), "imu_gyro_y": w_b[1] + rng.normal(0, sg),
            "imu_gyro_z": w_b[2] + rng.normal(0, sg),
            "thrust_surge_n": info["thrust_body_n"][0], "thrust_sway_n": info["thrust_body_n"][1],
            "thrust_heave_n": info["thrust_body_n"][2], "thrust_yaw_nm": info["yaw_moment_nm"]}


class ClipWriter:
    def __init__(self, out, job, W, H):
        self.out, self.job, self.W, self.H = out, job, W, H
        for d in ("rgb", "rgb_clean", "depth_mm", "semantic", "instance"):
            os.makedirs(os.path.join(out, "frames", d), exist_ok=True)
        cam = job["device"]["camera"]
        self.fx = (W / 2) / math.tan(math.radians(cam["horizontal_fov_deg"]) / 2)
        self.fy = self.fx
        self.cx, self.cy = W / 2, H / 2
        opt = job["optics"]["oceansim"]
        self.beta_d = np.array(opt["atten_coeff"], np.float32)
        self.beta_b = np.array(opt["backscatter_coeff"], np.float32)
        self.binf = np.array(opt["backscatter_value"], np.float32)
        self.rows, self.fish_rows, self.coco_anns = [], [], []
        self.label_maps = {}
        self.seg_vs_geo = []
        self.passes = {"frame": [], "amb": [], "lamp": [], "range": []}
        self.geo_override = True
        self.uw, self.clean, self.fish_masks, self.zdepth_small, self.sem_small = [], [], [], [], []
        self.noise = float(job["render"].get("sensor_noise_std", 0.0))
        self.rng_noise = np.random.default_rng(job["seed"] + 7)
        cz = job["cosmos"]
        self.cw, self.ch = cz.get("width", 832), cz.get("height", 480)
        # center-crop the render to the Cosmos aspect ratio before resizing
        target_w = int(round(H * self.cw / self.ch))
        self.crop_x = max(0, (W - target_w) // 2)

    # ------------------------------------------------------------ geometry helpers
    def project(self, P_world, cam_tf):
        """World points (N,3) -> pixel (u,v), OpenCV depth z (m). cam_tf: camera->world 4x4 (USD camera axes)."""
        inv = np.linalg.inv(cam_tf)
        Pc = (inv[:3, :3] @ P_world.T + inv[:3, 3:4]).T
        x, y, z = Pc[:, 0], -Pc[:, 1], -Pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * x / z + self.cx
            v = self.fy * y / z + self.cy
        return np.stack([u, v], 1), z

    def raster_mask(self, uv, z, faces, zdep, tol=0.02):
        H, W = self.H, self.W
        zb = np.full((H, W), np.inf, np.float32)
        fz = z[faces].mean(1)
        ok = (z[faces] > 0.05).all(1)
        pts = uv[faces]
        inview = ok & (pts[..., 0].max(1) >= 0) & (pts[..., 0].min(1) < W) & (pts[..., 1].max(1) >= 0) & \
            (pts[..., 1].min(1) < H)
        span = np.ptp(z[faces], axis=1)  # large faces (fins) get a tolerance equal to their own depth range
        tb = np.zeros((H, W), np.float32)
        order = np.argsort(-fz[inview])
        P = np.round(pts[inview][order] * 16).astype(np.int32)  # 4 fractional bits for sub-pixel accuracy
        for tri, d, sp in zip(P, fz[inview][order], span[inview][order]):
            cv2.fillConvexPoly(zb, tri, float(d), lineType=cv2.LINE_8, shift=4)
            cv2.fillConvexPoly(tb, tri, float(sp), lineType=cv2.LINE_8, shift=4)
        valid = np.isfinite(zdep) & (zdep > 0)
        return np.isfinite(zb) & valid & (np.abs(zb - np.where(valid, zdep, 0)) < tol + 0.01 * zb + 0.5 * tb)

    def small(self, img, nearest=False):
        crop = img[:, self.crop_x:self.W - self.crop_x]
        return cv2.resize(crop, (self.cw, self.ch), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)

    # ------------------------------------------------------------ per frame
    def add_frame(self, i, t, amb, lamp, rng_m, zdep, sem, ins, bb, rov, cam_tf, fish, baro_offset, temp_offset,
                  rng):
        H, W = self.H, self.W
        valid = np.isfinite(rng_m) & (rng_m > 0) & (rng_m < 1e4)
        r = np.where(valid, rng_m, 1e4)[..., None]
        # lamp light travels lamp->object as well as object->camera (lamps co-located with the camera)
        J = amb + lamp * np.exp(-self.beta_d * r)
        trans = np.exp(-self.beta_d * r)
        I = J * trans + self.binf * (1 - np.exp(-self.beta_b * r))  # OceanSim UW_render_2 equation, linear radiance
        if self.noise > 0:
            I = I + self.rng_noise.normal(0, self.noise, I.shape).astype(np.float32)
        rgb = to_u8(srgb(I))
        clean = to_u8(srgb(amb + lamp))
        # Classes are derived from the instance map (instance id -> prim path), which is deterministic. The semantic
        # annotator's label table is logged for comparison: in our runs it intermittently dropped the sturgeon label.
        ins_ids = np.asarray(ins["data"]).reshape(H, W).astype(np.uint32)
        self.label_maps.setdefault(json.dumps(sem["info"]["idToLabels"], sort_keys=True, default=str), []).append(i)
        cls = np.zeros((H, W), np.uint8)
        for k, v in ins["info"]["idToLabels"].items():
            path = v if isinstance(v, str) else json.dumps(v)
            cid = next((c for prefix, c in PATH_CLASSES if prefix in path), 0)
            if cid:
                cls[ins_ids == int(k)] = cid
        # Geometric fish mask: rasterise the deformed mesh (painter's algorithm on per-face depth) and keep pixels
        # where the renderer's own depth agrees within 2 cm, i.e. the fish is the visible surface there.
        Rf_ = quat_to_mat(fish["quat"])
        Vw_ = (Rf_ @ fish["verts_local"].T).T + fish["pos"]
        uv_, zf_ = self.project(Vw_, cam_tf)
        geo = self.raster_mask(uv_, zf_, fish["faces"], zdep)
        seg_fish = cls == CLASSES["atlantic_sturgeon"]
        u_ = np.logical_or(geo, seg_fish).sum()
        self.seg_vs_geo.append(float(np.logical_and(geo, seg_fish).sum() / u_) if u_ else float("nan"))
        cls[geo] = CLASSES["atlantic_sturgeon"]
        cls[seg_fish & ~geo] = 0 if self.geo_override else CLASSES["atlantic_sturgeon"]
        fish_mask = cls == CLASSES["atlantic_sturgeon"]
        iio.imwrite(os.path.join(self.out, "frames", "rgb", f"{i:04d}.png"), rgb)
        iio.imwrite(os.path.join(self.out, "frames", "rgb_clean", f"{i:04d}.png"), clean)
        dmm = np.where(np.isfinite(zdep) & (zdep > 0) & (zdep < 65), zdep * 1000, 0).astype(np.uint16)
        iio.imwrite(os.path.join(self.out, "frames", "depth_mm", f"{i:04d}.png"), dmm)
        iio.imwrite(os.path.join(self.out, "frames", "semantic", f"{i:04d}.png"), cls)
        iio.imwrite(os.path.join(self.out, "frames", "instance", f"{i:04d}.png"), (ins_ids % 65536).astype(np.uint16))
        # visibility-gated controls (what the camera could see at all): transmission of the green channel
        visible = (trans[..., 1] > self.job["cosmos"].get("visibility_gate", 0.02)) & valid
        if i % 8 == 0:  # linear radiance passes for the optics validation (exposure-normalised, Cosmos resolution)
            self.passes["frame"].append(i)
            self.passes["amb"].append(self.small(amb.astype(np.float32)).astype(np.float16))
            self.passes["lamp"].append(self.small(lamp.astype(np.float32)).astype(np.float16))
            self.passes["range"].append(self.small(np.where(valid, rng_m, 0).astype(np.float32), nearest=True))
        self.uw.append(rgb)
        self.clean.append(clean)
        self.fish_masks.append(self.small(fish_mask.astype(np.uint8), nearest=True).astype(bool))
        zg = np.where(visible, zdep, 0).astype(np.float32)
        self.zdepth_small.append(self.small(zg, nearest=True))
        self.sem_small.append(self.small(np.where(visible, cls, 0).astype(np.uint8), nearest=True))
        # ------------------------------------------------ telemetry (ROV)
        pos, quat, v, w = rov["pos"], rov["quat"], rov["v"], rov["w"]
        Rb = quat_to_mat(quat)
        roll, pitch, yaw = euler_zyx(quat)
        vb = Rb.T @ v
        dev, water = self.job["device"], self.job["water"]
        rho = self.job["seawater_density_kg_m3"]
        sens = dev["sensors"]["pressure"]
        depth_sensor = -(pos[2] + (Rb @ BARO_OFFSET_BODY)[2])  # Bar30 mounted aft/below centre (estimated)
        p_true_mbar = (P_ATM + rho * G * depth_sensor) / 100.0
        p_meas = p_true_mbar + baro_offset + rng.normal(0, sens["noise_std_mbar"])
        p_meas = round(p_meas / sens["resolution_mbar"]) * sens["resolution_mbar"]
        rho_cfg = self.job["autopilot_fluid_density_kg_m3"]
        cam_R = cam_tf[:3, :3] @ np.diag([1, -1, -1])  # OpenCV camera axes in world
        cam_q = mat_to_quat(cam_R)
        row = {"frame": i, "t_s": round(t, 6), "t_physics_s": round(float(rov["t_phys"]), 6),
               "rov_x_m": pos[0], "rov_y_m": pos[1], "rov_z_m": pos[2], "rov_depth_m": -pos[2],
               "rov_qw": quat[0], "rov_qx": quat[1], "rov_qy": quat[2], "rov_qz": quat[3],
               "rov_roll_deg": math.degrees(roll), "rov_pitch_deg": math.degrees(pitch),
               "rov_yaw_deg": math.degrees(yaw), "rov_vx_m_s": v[0], "rov_vy_m_s": v[1], "rov_vz_m_s": v[2],
               "rov_u_body_m_s": vb[0], "rov_v_body_m_s": vb[1], "rov_w_body_m_s": vb[2],
               "rov_p_rad_s": w[0], "rov_q_rad_s": w[1], "rov_r_rad_s": w[2],
               "cam_x_m": cam_tf[0, 3], "cam_y_m": cam_tf[1, 3], "cam_z_m": cam_tf[2, 3],
               "cam_qw_cv": cam_q[0], "cam_qx_cv": cam_q[1], "cam_qy_cv": cam_q[2], "cam_qz_cv": cam_q[3],
               "baro_true_mbar": p_true_mbar, "baro_meas_mbar": p_meas,
               # ArduSub zeroes the pressure at the surface on power-up, which cancels the absolute-accuracy offset
               "depth_from_baro_m": (p_meas - (P_ATM / 100.0 + baro_offset)) * 100 / (rho_cfg * G),
               "baro_sensor_depth_true_m": depth_sensor,
               "water_temp_true_c": water["temperature_c"],
               "water_temp_meas_c": round(water["temperature_c"] + temp_offset + rng.normal(0, 0.01), 2),
               "salinity_psu": water["salinity_psu"], "kd_par_per_m": water["kd_par_per_m"],
               "beam_c550_per_m": self.job["optics"]["c550_per_m"],
               "current_x_m_s": water["current_m_s"][0], "current_y_m_s": water["current_m_s"][1]}
        self.rows.append(row)
        # ------------------------------------------------ sturgeon ground truth + annotation
        Rf = quat_to_mat(fish["quat"])
        Vw = (Rf @ fish["verts_local"].T).T + fish["pos"]
        kp_names = list(fish["keypoints"])
        kp_w = Vw[[fish["keypoints"][k] for k in kp_names]]
        kp_px, kp_z = self.project(kp_w, cam_tf)
        uvs, zs = self.project(Vw, cam_tf)
        infront = zs > 0.05
        on_img = infront & (uvs[:, 0] >= 0) & (uvs[:, 0] < W) & (uvs[:, 1] >= 0) & (uvs[:, 1] < H)
        dist = float(np.linalg.norm(fish["pos"] - cam_tf[:3, 3]))
        mask_px = int(fish_mask.sum())
        ys, xs = np.nonzero(fish_mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if mask_px else None
        L = self.job["species"]["body"]["total_length_m"]
        fr = {"frame": i, "t_s": round(t, 6), "fish_x_m": fish["pos"][0], "fish_y_m": fish["pos"][1],
              "fish_z_m": fish["pos"][2], "fish_depth_m": -fish["pos"][2],
              "fish_heading_deg": math.degrees(fish["psi"]), "fish_pitch_deg": math.degrees(fish["pitch"]),
              "fish_qw": fish["quat"][0], "fish_qx": fish["quat"][1], "fish_qy": fish["quat"][2],
              "fish_qz": fish["quat"][3], "fish_vx_m_s": fish["vel"][0], "fish_vy_m_s": fish["vel"][1],
              "fish_speed_m_s": float(np.linalg.norm(fish["vel"])),
              "fish_speed_bl_s": float(np.linalg.norm(fish["vel"])) / L,
              "fish_height_above_bottom_m": float(Vw[:, 2].min() - fish["seabed_z"]),
              "fish_total_length_m": L, "distance_cam_to_fish_m": dist,
              "fish_vertices_in_view_frac": float(on_img.mean()), "fish_mask_pixels": mask_px,
              "rov_fish_min_distance_m": float(np.linalg.norm(Vw - pos, axis=1).min()),
              "bbox_x": bbox[0] if bbox else -1, "bbox_y": bbox[1] if bbox else -1,
              "bbox_w": bbox[2] if bbox else 0, "bbox_h": bbox[3] if bbox else 0}
        for k, (u_, v_), z_ in zip(kp_names, kp_px, kp_z):
            fr[f"kp_{k}_u"], fr[f"kp_{k}_v"], fr[f"kp_{k}_z_m"] = float(u_), float(v_), float(z_)
        self.fish_rows.append(fr)
        if mask_px:
            kps = []
            for (u_, v_), z_ in zip(kp_px, kp_z):
                inside = z_ > 0 and 0 <= u_ < W and 0 <= v_ < H
                vis = 2 if inside and fish_mask[int(v_), int(u_)] else (1 if inside else 0)
                kps += [round(float(u_), 2), round(float(v_), 2), vis]
            self.coco_anns.append({"id": len(self.coco_anns) + 1, "image_id": i, "category_id": 1, "iscrowd": 0,
                                   "bbox": bbox, "area": mask_px, "segmentation": rle_encode(fish_mask),
                                   "keypoints": kps, "num_keypoints": sum(1 for j in kps[2::3] if j > 0),
                                   "attributes": {"distance_m": dist, "speed_bl_s": fr["fish_speed_bl_s"],
                                                  "visibility_m": self.job["optics"]["visibility_black_target_m"]}})
        self.kp_names = kp_names

    # ------------------------------------------------------------ outputs
    def _write_csv(self, name, rows):
        with open(os.path.join(self.out, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    def _mp4(self, name, frames, fps):
        iio.imwrite(os.path.join(self.out, name), np.stack(frames), fps=fps, codec="libx264",
                    output_params=["-crf", "14", "-preset", "slow"], macro_block_size=1)

    def finish(self, imu_rows, meta_extra):
        fps = self.job["render"]["fps"]
        self._write_csv("telemetry.csv", self.rows)
        self._write_csv("sturgeon_ground_truth.csv", self.fish_rows)
        if imu_rows:
            self._write_csv("imu.csv", [{k: (float(v) if not isinstance(v, (int, str)) else v) for k, v in r.items()}
                                        for r in imu_rows])
        self._mp4("sim_underwater.mp4", self.uw, fps)
        self._mp4("sim_clean.mp4", self.clean, fps)
        # ---- Cosmos inputs at the Cosmos resolution
        vision = [self.small(f) for f in self.uw]
        self._mp4("cosmos_input_vision.mp4", vision, fps)
        zs = np.stack(self.zdepth_small)
        pos = zs[zs > 0]
        zmin, zmax = (float(np.percentile(pos, 1)), float(pos.max())) if pos.size else (0.1, 10.0)
        inv = np.where(zs > 0, (1 / np.maximum(zs, zmin) - 1 / zmax) / (1 / zmin - 1 / zmax), 0.0)
        depth_ctrl = [np.repeat(to_u8(d)[..., None], 3, 2) for d in inv]
        self._mp4("cosmos_control_depth.mp4", depth_ctrl, fps)
        seg_ctrl = []
        for s in self.sem_small:
            c = np.zeros((*s.shape, 3), np.uint8)
            for cid, col in SEG_COLORS.items():
                c[s == cid] = col
            seg_ctrl.append(c)
        self._mp4("cosmos_control_seg.mp4", seg_ctrl, fps)
        # Canny "medium" thresholds (100/200, as in Cosmos' edge preset) on a contrast-stretched copy: underwater
        # frames span only a few grey levels, so the stretch (one 1-99 percentile window for the whole clip, to avoid
        # flicker) is needed for any edges to survive. It cannot create edges the camera could not resolve.
        grays = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in vision]).astype(np.float32)
        lo, hi = np.percentile(grays, 1), np.percentile(grays, 99)
        edge = []
        for g in grays:
            n = np.clip((g - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
            e = cv2.Canny(cv2.GaussianBlur(n, (5, 5), 0), 100, 200)
            edge.append(np.repeat(e[..., None], 3, 2))
        self.edge_stretch = [float(lo), float(hi)]
        self._mp4("cosmos_control_edge.mp4", edge, fps)
        np.savez_compressed(os.path.join(self.out, "gt_cosmos_res.npz"), fish_mask=np.stack(self.fish_masks),
                            semantic=np.stack(self.sem_small), depth_m=zs.astype(np.float16))
        np.savez_compressed(os.path.join(self.out, "optics_passes.npz"), frame=np.array(self.passes["frame"]),
                            amb=np.stack(self.passes["amb"]), lamp=np.stack(self.passes["lamp"]),
                            range_m=np.stack(self.passes["range"]).astype(np.float16))
        # ---- COCO annotations (full render resolution)
        coco = {"info": {"description": f"{self.job['clip_name']} synthetic Atlantic sturgeon observation",
                         "version": "0.1"},
                "images": [{"id": i, "file_name": f"frames/rgb/{i:04d}.png", "width": self.W, "height": self.H,
                            "t_s": r["t_s"]} for i, r in enumerate(self.rows)],
                "categories": [{"id": 1, "name": "atlantic_sturgeon", "supercategory": "fish",
                                "keypoints": self.kp_names, "skeleton": []}],
                "annotations": self.coco_anns}
        json.dump(coco, open(os.path.join(self.out, "annotations_coco.json"), "w"))
        meta = {"clip": self.job["clip_name"], "experiment": self.job["experiment"], "seed": self.job["seed"],
                "fps": fps, "n_frames": len(self.rows), "render_size": [self.W, self.H],
                "cosmos_size": [self.cw, self.ch], "cosmos_crop_x": self.crop_x,
                "intrinsics": {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                               "model": "pinhole, no distortion (refraction at the port not modelled)"},
                "depth_control": {"encoding": "normalised inverse depth, near=bright, 0 = water/not visible",
                                  "zmin_m": zmin, "zmax_m": zmax},
                "edge_control": {"canny": [100, 200], "gaussian_blur": 5, "stretch_gray_range": self.edge_stretch},
                "seg_control_colors": {k: SEG_COLORS[v] for k, v in CLASSES.items()},
                "classes": CLASSES, "annotator_label_maps": {k: v[:3] for k, v in self.label_maps.items()},
                "fish_mask_qa": {"method": "rasterised mesh + renderer depth agreement (2 cm + 1%)",
                                 "iou_vs_segmentation_annotator_mean": float(np.nanmean(self.seg_vs_geo)) if
                                 np.isfinite(self.seg_vs_geo).any() else None,
                                 "frames_where_annotator_missed_fish": int(sum(1 for v in self.seg_vs_geo if v == 0))}, "optics": self.job["optics"], "water": self.job["water"],
                "provenance": self.job["provenance"], **meta_extra}
        json.dump(meta, open(os.path.join(self.out, "clip_meta.json"), "w"), indent=1, default=float)
