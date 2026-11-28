"""Four-layer validation (local, CPU). Reads one experiment output folder and writes validation_report.{json,md}.

Layer 1  physical accuracy      simulator vs equations / measured inputs
Layer 2  biological accuracy    sturgeon geometry + behaviour vs cited literature ranges
Layer 3  annotation fidelity    Cosmos-enhanced footage vs simulator ground truth (independent models as instruments)
Layer 4  real-world usefulness  A/B/C/D detector experiment on held-out real footage (needs a real dataset)

Status values: PASS / FAIL / PENDING (needs data or people) / INFO (reported, no target).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .. import config
from ..assets import sturgeon as sturgeon_mod


def _csv(path):
    with open(path) as f:
        return [{k: (float(v) if _isnum(v) else v) for k, v in r.items()} for r in csv.DictReader(f)]


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def check(name, value, target=None, status=None, unit="", source="", note=""):
    if status is None:
        status = "INFO" if target is None else ("PASS" if target(value) else "FAIL")
    return {"check": name, "value": value, "unit": unit, "status": status, "source": source, "note": note}


def srgb_to_lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def video_frames(path):
    import imageio.v3 as iio
    return np.stack(list(iio.imiter(path)))


# ============================================================ layer 1: physical
def layer_physical(clip: Path, meta: dict) -> list:
    out = []
    tel = _csv(clip / "telemetry.csv")
    rho = meta.get("seawater_density_kg_m3") or meta["provenance"]["derived.seawater_density_kg_m3"]["value"]
    # P1 barometer model: depth reported by the autopilot (fixed density 1025) vs ground-truth depth
    d_true = np.array([r["rov_depth_m"] for r in tel])
    d_baro = np.array([r["depth_from_baro_m"] for r in tel])
    err = d_baro - d_true
    out.append(check("Autopilot depth vs vehicle-origin depth (mean)", float(err.mean()), unit="m", status="INFO",
                     note=f"std {err.std():.4f} m; includes the sensor's 0.05 m mounting offset; autopilot density "
                          f"1025 vs in-situ {rho:.2f} kg/m3"))
    p_true = np.array([r["baro_true_mbar"] for r in tel])
    if "baro_sensor_depth_true_m" in tel[0]:
        d_sens = np.array([r["baro_sensor_depth_true_m"] for r in tel])
    else:  # older outputs: reconstruct the sensor depth from the pose
        from ..sim.frames import BARO_OFFSET_BODY, quat_to_mat
        d_sens = np.array([-(r["rov_z_m"] + (quat_to_mat([r["rov_qw"], r["rov_qx"], r["rov_qy"], r["rov_qz"]])
                                              @ BARO_OFFSET_BODY)[2]) for r in tel])
    hyd = (101325 + rho * 9.81 * d_sens) / 100
    out.append(check("Hydrostatic pressure at the sensor vs p_atm + rho g z", float(np.abs(p_true - hyd).max()),
                     target=lambda v: v < 0.01, unit="mbar", source="TEOS-10 density, hydrostatic equation"))
    err_s = d_baro - d_sens
    out.append(check("Depth readout error vs true sensor depth (noise, quantisation, density setting)",
                     float(np.abs(err_s).max()), unit="m", status="INFO",
                     note=f"mean {err_s.mean():.4f} m; expected density bias {(rho / 1025 - 1) * d_sens.mean():.4f} m"))
    # P2 kinematic consistency of the PhysX state: integrate logged velocity, compare to logged position
    t = np.array([r["t_s"] for r in tel])
    for ax in "xyz":
        p = np.array([r[f"rov_{ax}_m"] for r in tel])
        v = np.array([r[f"rov_v{ax}_m_s"] for r in tel])
        integ = p[0] + np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
        out.append(check(f"Position vs integrated velocity ({ax})", float(np.abs(integ - p).max()),
                         target=lambda e: e < 0.005, unit="m", source="kinematics, trapezoidal integration"))
    yaw = np.unwrap(np.radians([r["rov_yaw_deg"] for r in tel]))
    r_ = np.array([r["rov_r_rad_s"] for r in tel])
    yaw_int = yaw[0] + np.concatenate([[0], np.cumsum(0.5 * (r_[1:] + r_[:-1]) * np.diff(t))])
    out.append(check("Yaw vs integrated yaw rate", float(np.degrees(np.abs(yaw_int - yaw).max())),
                     target=lambda e: e < 0.5, unit="deg", note="small-roll/pitch approximation"))
    # P3 vehicle limits and station keeping
    speed = np.sqrt([r["rov_vx_m_s"] ** 2 + r["rov_vy_m_s"] ** 2 + r["rov_vz_m_s"] ** 2 for r in tel])
    vmax = meta["device_max_speed"]
    out.append(check("ROV speed within BlueROV2 Heavy max surge speed", float(speed.max()),
                     target=lambda s: s <= vmax, unit="m/s", source=f"von Benzon et al. 2022: {vmax} m/s"))
    drift = np.sqrt((np.array([r["rov_x_m"] for r in tel]) - tel[0]["rov_x_m"]) ** 2 +
                    (np.array([r["rov_y_m"] for r in tel]) - tel[0]["rov_y_m"]) ** 2 +
                    (d_true - d_true[0]) ** 2)
    out.append(check("Station-keeping excursion (max)", float(drift.max()), unit="m",
                     note="ROV holds position against current and +buoyancy while panning to follow the fish"))
    imu_path = clip / "imu.csv"
    if imu_path.exists():
        imu = _csv(imu_path)
        thr = max(abs(r["thrust_surge_n"]) for r in imu)
        out.append(check("Peak commanded surge thrust", thr, target=lambda v: v <= meta["max_thrust"]["surge_n"] + 1e-6,
                         unit="N", source="von Benzon et al. 2022 Table 4"))
        fz = np.array([r["gt_specific_force_body_z"] for r in imu])
        out.append(check("IMU specific force z (mean)", float(fz.mean()), target=lambda v: abs(v - 9.81) < 0.2,
                         unit="m/s^2", note="hovering vehicle should read ~+g"))
    # P4 optics: recover the beam attenuation from the rendered frames via the fish's apparent contrast
    out += optics_check(clip, meta)
    # P5 environment provenance
    opt = meta["optics"]
    out.append(check("Derived black-target visibility y = 4.8/c", opt["visibility_black_target_m"], unit="m",
                     source="Zaneveld & Pegau 2003", note=f"c(550) = {opt['c550_per_m']:.2f} 1/m from Secchi "
                                                          f"{opt['secchi_m']:.2f} m ({opt['secchi_source']}) "
                                                          f"and Kd {opt['kd_par_per_m']:.2f} 1/m"))
    return out


def optics_check(clip: Path, meta: dict) -> list:
    """End-to-end check of the underwater image formation on the *exported 8-bit frames*.

    For every 8th frame the simulator saved the linear daylight pass A and lamp pass L (exposure-normalised) and
    the range r. The exported pixel (sRGB-decoded) should satisfy I = (A + L t) t + B (1 - t), t = exp(-c r)
    (lamp light travels to the object and back). Solving this quadratic per pixel for t gives an estimate of c
    that is independent of the value used to render, up to quantisation, noise and resampling."""
    import cv2
    import imageio.v3 as iio
    p = clip / "optics_passes.npz"
    if not p.exists():
        return [check("Optics: beam attenuation recovered from exported frames", None, status="PENDING",
                      note="optics_passes.npz missing (simulated with an older version)")]
    d = np.load(p)
    ch = meta["optics"]["channels"]
    names = ("R", "G", "B")
    B = np.array(meta["optics"]["oceansim"]["backscatter_value"], np.float32)
    cw, chh = meta["cosmos_size"]
    cx = meta["cosmos_crop_x"]
    est = {k: [] for k in names}
    resid = []
    for n, f in enumerate(d["frame"]):
        full = iio.imread(clip / "frames" / "rgb" / f"{int(f):04d}.png")
        I = srgb_to_lin(cv2.resize(full[:, cx:full.shape[1] - cx], (cw, chh), interpolation=cv2.INTER_AREA))
        A, L, r = d["amb"][n].astype(np.float32), d["lamp"][n].astype(np.float32), d["range_m"][n].astype(np.float32)
        for k, name in enumerate(names):
            c_true = ch[name]["c_per_m"]
            a_, l_, i_ = A[..., k], L[..., k], I[..., k]
            # forward model check (what the exporter should have produced)
            t_true = np.exp(-c_true * r)
            pred = (a_ + l_ * t_true) * t_true + B[k] * (1 - t_true)
            m = (r > 0.2) & (t_true > 0.05) & (a_ + l_ < 0.95)
            if m.sum() > 500:
                resid.append(float(np.median(np.abs(pred[m] - i_[m]))))
            # inverse: solve l t^2 + (a - B) t + (B - I) = 0. I(t) is monotonic on [0, 1] when a >= B or
            # B - a >= 2 l; only then is the root unique. Stable closed form: t = 2|I - B| / (|a - B| + sqrt(disc)).
            disc = (a_ - B[k]) ** 2 - 4 * l_ * (B[k] - i_)
            mono = (a_ >= B[k]) | (B[k] - a_ >= 2 * l_)
            same_side = np.sign(i_ - B[k]) == np.sign(a_ - B[k])
            with np.errstate(invalid="ignore", divide="ignore"):
                t_q = 2 * np.abs(i_ - B[k]) / (np.abs(a_ - B[k]) + np.sqrt(np.maximum(disc, 0)))
            # well-conditioned pixels only: the object must differ from the veil by >= 0.02 (linear, ~5 levels in
            # 8-bit) in the *exported* frame, otherwise quantisation dominates the inversion
            good = m & mono & same_side & (disc >= 0) & (np.abs(a_ + l_ - B[k]) > 0.1) & \
                (np.abs(i_ - B[k]) > 0.02) & (t_q > 0.02) & (t_q < 0.98)
            if good.sum() > 200:
                est[name].append(float(np.median(-np.log(t_q[good]) / r[good])))
    out = []
    for name in names:
        if not est[name]:
            out.append(check(f"Optics: beam attenuation c recovered from exported frames ({name})", None,
                             status="PENDING", note="not enough well-conditioned pixels (too little contrast)"))
            continue
        c_fit = float(np.median(est[name]))
        c_cfg = ch[name]["c_per_m"]
        rel = abs(c_fit - c_cfg) / c_cfg
        out.append(check(f"Optics: beam attenuation c recovered from exported frames ({name})", round(c_fit, 4),
                         target=lambda v, rel=rel: rel < 0.10, unit="1/m",
                         note=f"configured {c_cfg:.3f} 1/m (from MWRA Secchi/Kd), relative error {rel:.1%}"))
    if resid:
        out.append(check("Optics: forward-model residual of exported frames", round(float(np.median(resid)) * 255, 2),
                         target=lambda v: v < 3.0, unit="8-bit levels (linear)",
                         note="median |predicted - exported| over unsaturated pixels; includes sensor noise and "
                              "8-bit quantisation"))
    return out


_vcache: dict = {}


def video_frame(path, i):
    key = str(path)
    if key not in _vcache:
        _vcache.clear()
        _vcache[key] = video_frames(path)
    return _vcache[key][i]


def range_from_depth(z, meta):
    H, W = z.shape
    K = meta["intrinsics"]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    return z * np.sqrt(1 + ((u - K["cx"]) / K["fx"]) ** 2 + ((v - K["cy"]) / K["fy"]) ** 2)


# ============================================================ layer 2: biological
def layer_biological(clip: Path, meta: dict, species_yaml: Path) -> list:
    raw = config.load_yaml(species_yaml)
    prov: dict = {}
    sp = config.unwrap(raw, prov, "species")
    body = sp["body"]
    m = sturgeon_mod.build(body)
    V = m["V"]
    L = m["total_length_m"]
    fl = m["fork_length_m"]
    out = []

    def rng_check(name, val, key, unit="fraction of FL"):
        p = prov[f"species.body.{key}"]
        lo, hi = p.get("range", [p["value"], p["value"]])
        tol = 0.15 * (hi - lo + 1e-9) + 0.005
        return check(name, round(float(val), 4), target=lambda v: lo - tol <= v <= hi + tol, unit=unit,
                     source=p["source"], note=f"cited range {lo}-{hi}")

    tl_rng = prov["species.body.total_length_m"]["range"]
    out.append(check("Total length", L, target=lambda v: tl_rng[0] <= v <= tl_rng[1], unit="m",
                     source=prov["species.body.total_length_m"]["source"]))
    # measured on the generated mesh (body surface only, fins and scutes excluded)
    s = m["S"]
    body_v = V[m["P"] == 0]
    bins = np.linspace(0, 1, 101)
    idx = np.digitize(m["S"][m["P"] == 0], bins)
    depth_max = max(np.ptp(body_v[idx == k, 2]) for k in np.unique(idx) if (idx == k).sum() > 3)
    out.append(rng_check("Max body depth / FL (measured on mesh)", depth_max / fl, "max_depth_frac_fl"))
    kp = m["keypoints"]
    fl_mesh = V[kp["snout_tip"], 0] - V[kp["caudal_fork"], 0]
    out.append(check("Fork length / total length (measured on mesh)", round(float(fl_mesh / L), 4),
                     target=lambda v: abs(v - 1 / 1.14) < 0.03, source=prov["species.body.tl_minus_fl_fraction_of_fl"]["source"],
                     note="expected 1/1.14 = 0.877"))
    mass = 1.14e-6 * (L * 1000) ** 3.18 / 1000
    out.append(check("Implied body mass (Magnin 1962 length-weight)", round(mass, 1), unit="kg",
                     source="Murawski & Pacheco 1977", note="units inferred (g, mm); Gulf of Maine subadults 1.6-36 kg"))
    gt = _csv(clip / "sturgeon_ground_truth.csv")
    bl = np.array([r["fish_speed_bl_s"] for r in gt])
    p = prov["species.swimming.speed_body_lengths_per_s"]
    out.append(check("Swimming speed", round(float(bl.mean()), 3), target=lambda v: p["range"][0] <= v <= p["range"][1],
                     unit="BL/s", source=p["source"]))
    kin = sturgeon_mod.tailbeat(sp)
    # Strouhal number from the *rendered* tail motion: peak-to-peak lateral excursion of the tail tip
    tail = np.argmax(s)
    ts = np.linspace(0, 2 / kin["tailbeat_hz"], 200)
    ys = [sturgeon_mod.deform(V[tail:tail + 1], s[tail:tail + 1], t, kin)[0, 1] for t in ts]
    A = max(ys) - min(ys)
    St = kin["tailbeat_hz"] * A / kin["speed_m_s"]
    out.append(check("Strouhal number of rendered tail motion", round(St, 3), target=lambda v: 0.2 <= v <= 0.4,
                     source="Taylor, Nudds & Thomas 2003 (cruising swimmers St 0.2-0.4)",
                     note=f"tailbeat {kin['tailbeat_hz']:.2f} Hz, tail amplitude {A:.2f} m p-p"))
    out.append(check("Tailbeat frequency", round(kin["tailbeat_hz"], 2), unit="Hz", status="INFO",
                     note="No Atlantic-sturgeon measurement; 25-32 cm white sturgeon beat ~2.9 Hz at 1 L/s (Wilga & "
                          "Lauder 1999); frequency scales down with body size, so <1 Hz for a 1.4 m fish is plausible "
                          "but unverified"))
    hab = np.array([r["fish_height_above_bottom_m"] for r in gt])
    out.append(check("Height above bottom (lowest fin point)", round(float(hab.mean()), 3), unit="m",
                     status="INFO", note="assumption: no numeric value found in the literature (benthic feeder)"))
    depth = np.array([r["fish_depth_m"] for r in gt])
    dr = prov["species.habitat.depth_range_m"]["value"]
    out.append(check("Depth within occupied range", round(float(depth.mean()), 1),
                     target=lambda v: dr[0] <= v <= dr[1], unit="m", source=prov["species.habitat.depth_range_m"]["source"]))
    nf = sorted(k for k, v in prov.items() if v.get("kind") == "not_found")
    out.append(check("Parameters with no supporting source (assumptions)", len(nf), status="INFO",
                     note="; ".join(nf)))
    out.append(check("Independent expert assessment (1-5)", None, status="PENDING",
                     note="docs/expert_review_form.md; target >= 4/5"))
    return out


# ============================================================ layer 3: annotation fidelity
def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


def shape_ratio(mask):
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return float("nan")
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return max(w, h) / max(1e-6, min(w, h))


def unpack(p):
    n, H, W = p["sam2_shape"]
    return np.unpackbits(p["sam2_mask"], axis=-1)[..., :W].astype(bool).reshape(n, H, W)


def enhanced_variants(clip: Path) -> list[str]:
    return sorted(p.stem[len("preds_enh_"):] for p in clip.glob("preds_enh_*.npz"))


def layer_annotation(clip: Path, meta: dict, acc: dict) -> list:
    out = layer_sync(clip, meta, acc)
    vs = enhanced_variants(clip)
    if not vs:
        out.append(check("Cosmos annotation fidelity", None, status="PENDING", note="run `enhance` first"))
    for v in vs:
        out += layer_cosmos(clip, meta, acc, v)
    return out


def layer_sync(clip: Path, meta: dict, acc: dict) -> list:
    out = []
    a = acc["annotation_fidelity"]
    tel = _csv(clip / "telemetry.csv")
    gtc = _csv(clip / "sturgeon_ground_truth.csv")
    n = meta["n_frames"]
    # telemetry completeness + timestamps (independent of Cosmos)
    bad = sum(1 for r in tel for v in r.values() if isinstance(v, float) and not math.isfinite(v))
    missing = (n - len(tel)) + (n - len(gtc))
    out.append(check("Telemetry completeness (missing or non-finite values)", (bad + max(0, missing)) / (n * len(tel[0])),
                     target=lambda v: v <= a["telemetry_missing_max"], unit="fraction"))
    t = np.array([r["t_s"] for r in tel])
    fps = meta["fps"]
    sync = float(np.abs(t * fps - np.arange(len(t))).max())
    vids = {}
    for path in [clip / "sim_underwater.mp4", clip / "cosmos_input_vision.mp4", *sorted(clip.glob("cosmos_enhanced_*.mp4"))]:
        if path.exists():
            vids[path.name] = len(video_frames(path))
    nmax = max(abs(v - len(tel)) for v in vids.values()) if vids else 0
    out.append(check("Timestamp sync: telemetry time vs frame index", sync, target=lambda v: v <= a["timestamp_sync_max_frames"],
                     unit="frames", note=f"video frame counts {vids}, telemetry rows {len(tel)}"))
    out.append(check("Frame-count match (videos vs telemetry)", nmax, target=lambda v: v == 0, unit="frames"))
    return out


def layer_cosmos(clip: Path, meta: dict, acc: dict, variant: str) -> list:
    import cv2
    out = []
    a = acc["annotation_fidelity"]
    n = meta["n_frames"]
    tag = f"[{variant}] "
    gt = np.load(clip / "gt_cosmos_res.npz")
    gmask = gt["fish_mask"]
    ps = np.load(clip / "preds_sim.npz", allow_pickle=True)
    pe = np.load(clip / f"preds_enh_{variant}.npz", allow_pickle=True)
    ms, me = unpack(ps), unpack(pe)
    vis = gmask.reshape(len(gmask), -1).sum(1) >= 200
    iou_s = np.array([iou(ms[i], gmask[i]) for i in range(n)])
    iou_e = np.array([iou(me[i], gmask[i]) for i in range(n)])
    mean_e, mean_s = float(np.nanmean(iou_e[vis])), float(np.nanmean(iou_s[vis]))
    out.append(check(tag + "Segmentation fidelity: IoU(SAM2 on enhanced, simulator mask)", round(mean_e, 4),
                     target=lambda v: v >= a["segmentation_iou_min"], note=f"{int(vis.sum())} frames with a visible fish; "
                     f"min {np.nanmin(iou_e[vis]):.3f}"))
    out.append(check(tag + "Estimator calibration: IoU(SAM2 on original simulation, simulator mask)", round(mean_s, 4),
                     status="INFO", note="error floor of the SAM2 instrument on frames with exact ground truth"))
    out.append(check(tag + "Segmentation fidelity relative to the estimator floor", round(mean_e / mean_s, 4), status="INFO"))
    cs, ce = ps["gdino_count"], pe["gdino_count"]
    gtn = vis.astype(int)
    # attributable to Cosmos: more animals than both the original footage and the ground truth show, or fewer than
    # both (a real but faint fish that only becomes detectable after enhancement is not counted as "added")
    added = int(np.maximum(0, ce - np.maximum(cs, gtn)).sum())
    removed = int(np.maximum(0, np.minimum(cs, gtn) - ce).sum())
    out.append(check(tag + "Animals added or removed by Cosmos (Grounding DINO, summed over frames)", added + removed,
                     target=lambda v: v <= a["animals_added_or_removed_max"],
                     note=f"added {added}, removed {removed}; counts sim {np.bincount(cs).tolist()} enh {np.bincount(ce).tolist()} (histogram of detections per frame)"))
    gt_count = gtn
    out.append(check(tag + "Detector agreement with ground-truth count (enhanced)", float((ce == gt_count).mean()), status="INFO",
                     note=f"original simulation: {(cs == gt_count).mean():.3f}"))
    rg = np.array([shape_ratio(gmask[i]) for i in range(n)])
    re_ = np.array([shape_ratio(me[i]) for i in range(n)])
    dev = np.abs(re_ - rg) / rg
    sel = vis & np.isfinite(dev)
    out.append(check(tag + "Body proportion deviation (mask length/depth ratio)", round(float(np.nanmedian(dev[sel])), 4),
                     target=lambda v: v <= a["body_proportion_deviation_max"], unit="fraction (median)",
                     note=f"90th percentile {np.nanpercentile(dev[sel], 90):.3f}"))
    # temporal anomalies
    ru = acc["anomaly_rules"]
    sim_v = video_frames(clip / "cosmos_input_vision.mp4").astype(np.float32)
    enh_v = video_frames(clip / f"cosmos_enhanced_{variant}.mp4").astype(np.float32)
    d_s = np.abs(np.diff(sim_v, axis=0)).mean(axis=(1, 2, 3))
    d_e = np.abs(np.diff(enh_v, axis=0)).mean(axis=(1, 2, 3))
    z = (d_e - np.median(d_e)) / (1.4826 * np.median(np.abs(d_e - np.median(d_e))) + 1e-6)
    anomalies = np.zeros(n, bool)
    anomalies[1:] |= z > ru["flicker_zscore_above"]
    anomalies |= vis & (iou_e < ru["iou_drop_below"])
    anomalies |= (np.abs(np.diff(np.concatenate([[ce[0]], ce]))) > 0) & vis
    ok = 1 - anomalies.mean()
    out.append(check(tag + "Temporal consistency: frames without a major anomaly", round(float(ok), 4),
                     target=lambda v: v >= a["temporal_ok_frames_min"],
                     note=f"anomaly = IoU<{ru['iou_drop_below']}, frame-difference robust z>{ru['flicker_zscore_above']}, "
                          f"or detection-count jump; {int(anomalies.sum())} flagged; mean frame diff sim {d_s.mean():.2f} "
                          f"enh {d_e.mean():.2f} (8-bit levels)"))
    # depth consistency (scale/shift-invariant) in pixels the camera can see
    zt = gt["depth_m"].astype(np.float32)
    def depth_err(pred):
        errs = []
        for i in range(0, n, 4):
            mk = zt[i] > 0
            if mk.sum() < 500:
                continue
            g = 1.0 / zt[i][mk]
            p = pred[i].astype(np.float32)[mk]
            A_ = np.stack([p, np.ones_like(p)], 1)
            s_, *_ = np.linalg.lstsq(A_, g, rcond=None)
            errs.append(float(np.mean(np.abs(A_ @ s_ - g) / g)))
        return float(np.mean(errs)) if errs else float("nan")
    de, ds = depth_err(pe["depth_rel_inv"]), depth_err(ps["depth_rel_inv"])
    out.append(check(tag + "Depth consistency: AbsRel of Depth-Anything-V2 (aligned) vs simulator, enhanced", round(de, 4),
                     status="INFO", note=f"same on original simulation: {ds:.4f}; lower is better"))
    pr_e, pr_s = pe["clip_p_real"], ps["clip_p_real"]
    from scipy.stats import wilcoxon
    try:
        pval = float(wilcoxon(pr_e, pr_s, alternative="greater").pvalue)
    except ValueError:
        pval = float("nan")
    out.append(check(tag + "Realism proxy: CLIP P(real photo) enhanced vs original", round(float(pr_e.mean()), 4),
                     status="INFO", note=f"original {pr_s.mean():.4f}; paired one-sided Wilcoxon p = {pval:.2g}. "
                                         "Proxy only; the acceptance test is the blind human study."))
    out.append(check(tag + "Visual realism: blind human A/B study", None, status="PENDING",
                     note="docs/VALIDATION.md#blind-study; `s2r blind-study` builds the page"))
    # environment fidelity: does Cosmos keep the physically derived water clarity?
    sem = gt["semantic"]
    invisible = sem == 0  # open water or beyond the visibility gate (transmission < 1%)
    def edge_density(v):
        e = np.stack([cv2.Canny(cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2GRAY), 100, 200) > 0 for f in v])
        return float(e[invisible].mean())
    ed_s, ed_e = edge_density(sim_v), edge_density(enh_v)
    out.append(check(tag + "Detail beyond physical visibility: edge density where transmission < 1%", round(ed_e, 4),
                     status="INFO", note=f"original simulation {ed_s:.4f}. Higher = Cosmos draws structure (seabed, "
                                         f"surface, objects) the measured water clarity says a camera could not see"))
    def rms_contrast(v):
        g = v.mean(-1)
        return float((g.std(axis=(1, 2)) / (g.mean(axis=(1, 2)) + 1e-6)).mean())
    cs_, ce_ = rms_contrast(sim_v), rms_contrast(enh_v)
    out.append(check(tag + "Global RMS contrast, enhanced / original", round(ce_ / cs_, 3), status="INFO",
                     note=f"original {cs_:.3f}, enhanced {ce_:.3f}; turbid water should keep contrast low"))
    np.savez_compressed(clip / f"validation_per_frame_{variant}.npz", iou_sim=iou_s, iou_enh=iou_e, count_sim=cs, count_enh=ce,
                        anomalies=anomalies, shape_dev=dev, visible=vis)
    return out


# ============================================================ layer 4: real world
def layer_realworld() -> list:
    return [check("A/B/C/D detector experiment on held-out real Atlantic sturgeon footage", None, status="PENDING",
                  note="Blocked on data: FathomNet returned 0 images for Acipenser/Acipenseridae (checked 2026-11-28). "
                       "Harness: sturgeon_sim2real.validate.detector_experiment")]


# ============================================================ report
def validate(exp_dir: Path, exp_yaml: Path) -> dict:
    acc = config.load_yaml(config.ROOT / "configs" / "acceptance.yaml")
    exp = config.load_yaml(exp_yaml)
    species_yaml = (exp_yaml.parent / exp["species"]).resolve()
    dev = config.unwrap(config.load_yaml((exp_yaml.parent / exp["device"]).resolve()))
    report = {"experiment": exp["name"], "acceptance": acc, "clips": {}}
    for clip in sorted(p for p in exp_dir.iterdir() if (p / "clip_meta.json").exists()):
        meta = json.load(open(clip / "clip_meta.json"))
        meta["device_max_speed"] = dev["max_speed_m_s"]
        meta["max_thrust"] = dev["max_thrust"]
        meta.setdefault("seawater_density_kg_m3", meta["provenance"]["derived.seawater_density_kg_m3"]["value"])
        report["clips"][clip.name] = {
            "physical": layer_physical(clip, meta),
            "biological": layer_biological(clip, meta, species_yaml),
            "annotation_fidelity": layer_annotation(clip, meta, acc),
            "real_world": layer_realworld()}
    (exp_dir / "validation_report.json").write_text(json.dumps(report, indent=1, default=float))
    (exp_dir / "validation_report.md").write_text(to_markdown(report))
    return report


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def to_markdown(rep: dict) -> str:
    lines = [f"# Validation report: {rep['experiment']}", "",
             "Targets are proposed engineering criteria (configs/acceptance.yaml), not established standards.", ""]
    for clip, layers in rep["clips"].items():
        lines += [f"## {clip}", ""]
        for layer, rows in layers.items():
            lines += [f"### {layer.replace('_', ' ').title()}", "", "| Check | Value | Unit | Status | Notes |",
                      "|---|---|---|---|---|"]
            for r in rows:
                note = (r["note"] + (f" Source: {r['source']}" if r["source"] else "")).replace("|", "/")
                lines.append(f"| {r['check']} | {_fmt(r['value'])} | {r['unit']} | {r['status']} | {note} |")
            lines.append("")
    return "\n".join(lines)
