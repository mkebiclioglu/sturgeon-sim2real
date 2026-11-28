"""Isaac Sim scene runner (executed with the Isaac Sim Python, inside the simulation pod).

    python isaac_run.py --job job.json --out /work/out/<clip>

Authoritative physical ground truth:
- PhysX (Isaac Sim) integrates the BlueROV2 rigid body: thrust from a station-keeping controller, measured
  hydrodynamic damping, buoyancy, gravity and a water current. Its pose/velocity are read back every step.
- The RTX renderer produces the camera images, metric depth and semantic/instance segmentation.
- The sturgeon is a kinematic body: its path and undulation are *configured* behaviour (see species YAML), not
  simulated hydrodynamics. Its exact pose, velocity and keypoints are logged as ground truth of that configuration.
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
JOB = json.load(open(args.job))
R = JOB["render"]
W, H = R["width"], R["height"]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H, "renderer": "RaytracedLighting",
                     "anti_aliasing": 3})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import RigidPrim  # noqa: E402

sys.path.insert(0, JOB["src_dir"])
from sturgeon_sim2real.assets import seabed as seabed_mod  # noqa: E402
from sturgeon_sim2real.assets import sturgeon as sturgeon_mod  # noqa: E402
from sturgeon_sim2real.sim import frames as fr  # noqa: E402

OUT = args.out
os.makedirs(OUT, exist_ok=True)
T_START = time.time()
rng = np.random.default_rng(JOB["seed"])


def log(*a):
    print(f"[sim {time.time() - T_START:6.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- stage
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / R["physics_hz"], rendering_dt=1.0 / R["fps"])
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
scene = UsdPhysics.Scene.Get(stage, "/physicsScene") or UsdPhysics.Scene.Define(stage, "/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)


def semantic(prim, label):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, labels=[label], instance_name="class")
    except Exception:
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label)


def vertex_color_material(path, roughness):
    """UsdPreviewSurface whose diffuse colour reads the mesh's displayColor primvar."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, path + "/ColorReader")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def make_mesh(path, V, F, C, material):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F.ravel(), np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                               UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(C, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    return m


water = JOB["water"]
D = float(water["seabed_depth_m"])
sb = seabed_mod.build(water["seabed"], size_m=R["seabed_size_m"], res_m=R["seabed_res_m"], seed=JOB["seed"])
mat_sed = vertex_color_material("/World/Looks/Sediment", 0.95)
mat_fish = vertex_color_material("/World/Looks/FishSkin", 0.55)
seabed = make_mesh("/World/Seabed", sb["V"] + np.array([0, 0, -D], np.float32), sb["F"], sb["C"], mat_sed)
semantic(seabed.GetPrim(), "seabed")
UsdGeom.Xform.Define(stage, "/World/Rocks")
for i, rk in enumerate(sb["rocks"]):
    rv, rf = seabed_mod.rock_mesh(rk["radius"], rk["flatten"], rk["seed"])
    z0 = seabed_mod.height_at(sb, *rk["pos"]) - D - 0.25 * rk["radius"] * rk["flatten"]
    col = np.tile(seabed_mod.COLORS["rock"] * rng.uniform(0.7, 1.3), (len(rv), 1))
    m = make_mesh(f"/World/Rocks/rock_{i:03d}", rv + np.array([rk["pos"][0], rk["pos"][1], z0], np.float32), rf, col,
                  mat_sed)
    semantic(m.GetPrim(), "rock")
log(f"seabed {sb['n']}x{sb['n']} verts, {len(sb['rocks'])} rocks, depth {D} m")

# ---------------------------------------------------------------- sturgeon (kinematic)
species = JOB["species"]
fish = sturgeon_mod.build(species["body"])
kin = sturgeon_mod.tailbeat(species)
fish_x = UsdGeom.Xform.Define(stage, "/World/Sturgeon")
fish_mesh = make_mesh("/World/Sturgeon/Body", fish["V"], fish["F"], fish["C"], mat_fish)
semantic(fish_x.GetPrim(), species["semantic_label"])
fx_ops = (fish_x.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble), fish_x.AddOrientOp(
    precision=UsdGeom.XformOp.PrecisionDouble))
scen = JOB["scenario"]
U = kin["speed_m_s"]
n_frames = int(R["frames"])
T_total = (n_frames - 1) / R["fps"]
pitch = math.radians(species["swimming"]["body_pitch_deg"])
turn = math.radians(species["swimming"]["heading_drift_deg_per_s"]) * scen.get("turn_sign", 1)
hab = species["swimming"]["height_above_bottom_m"]
_cp, _sp = math.cos(pitch), math.sin(pitch)
# lowest point of the nose-up body (fins included) relative to the body origin; clearance `hab` is kept from it
Z_LOW = float(np.min(-fish["V"][:, 0] * _sp + fish["V"][:, 2] * _cp))


def fish_state(t):
    """Analytic path: constant speed, constant turn rate, centred so closest approach is mid-clip."""
    tc = t - T_total / 2
    psi0 = math.radians(scen["fish_heading_deg"])
    psi = psi0 + turn * tc
    if abs(turn) > 1e-9:
        x = scen["fish_pass_point"][0] + U / turn * (math.sin(psi) - math.sin(psi0))
        y = scen["fish_pass_point"][1] - U / turn * (math.cos(psi) - math.cos(psi0))
    else:
        x = scen["fish_pass_point"][0] + U * tc * math.cos(psi0)
        y = scen["fish_pass_point"][1] + U * tc * math.sin(psi0)
    zb = seabed_mod.height_at(sb, x, y) - D
    z = zb + hab - Z_LOW  # lowest body/fin point `hab` above the local seabed
    v = (U * math.cos(psi), U * math.sin(psi))
    return np.array([x, y, z]), psi, np.array([*v, 0.0]), zb


def quat_zyx(yaw, pitch_, roll=0.0):
    cy, sy, cp, sp, cr, sr = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch_ / 2), math.sin(pitch_ / 2),
                              math.cos(roll / 2), math.sin(roll / 2))
    return Gf.Quatd(cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy)


# ---------------------------------------------------------------- BlueROV2 rigid body
dev = JOB["device"]
rov = UsdGeom.Xform.Define(stage, "/World/ROV")
p0, fish_p0 = np.array(scen["rov_start"], float), None
rov.AddTranslateOp().Set(Gf.Vec3d(*p0))
rov.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(quat_zyx(math.radians(scen["rov_yaw_deg"]), 0))
hull = UsdGeom.Cube.Define(stage, "/World/ROV/Hull")
hull.AddScaleOp().Set(Gf.Vec3f(*[d / 2 for d in dev["dimensions_m"]]))
UsdGeom.Imageable(hull).MakeInvisible()
UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(rov.GetPrim())
mass = UsdPhysics.MassAPI.Apply(rov.GetPrim())
mass.CreateMassAttr(dev["mass_kg"])
mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*dev["inertia_kg_m2"]))
mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
prb = PhysxSchema.PhysxRigidBodyAPI.Apply(rov.GetPrim())
prb.CreateLinearDampingAttr(0.0)
prb.CreateAngularDampingAttr(0.0)

cam_cfg = dev["camera"]
cam = UsdGeom.Camera.Define(stage, "/World/ROV/Camera")
hfov = math.radians(cam_cfg["horizontal_fov_deg"])
f_mm = cam_cfg["focal_length_mm"]
cam.CreateFocalLengthAttr(f_mm)
cam.CreateHorizontalApertureAttr(2 * f_mm * math.tan(hfov / 2))
cam.CreateVerticalApertureAttr(2 * f_mm * math.tan(hfov / 2) * H / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
# USD camera looks down -Z with +Y up. M0: camera axes (columns X_c, Y_c, Z_c) in the body frame (x fwd, y left,
# z up) for a level camera; Ry(theta) pitches it down by theta = -tilt_deg.
tilt_down = math.radians(-cam_cfg["tilt_deg"])
M0 = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
Ry = np.array([[math.cos(tilt_down), 0, math.sin(tilt_down)], [0, 1, 0],
               [-math.sin(tilt_down), 0, math.cos(tilt_down)]])
R_cam_in_body = Ry @ M0


def mat_to_gfquat(M):
    return Gf.Quatd(Gf.Matrix3d(*np.asarray(M).T.ravel().tolist()).ExtractRotation().GetQuat())


q_cam = mat_to_gfquat(R_cam_in_body)
cam.AddTranslateOp().Set(Gf.Vec3d(*cam_cfg["mount_offset_m"]))
cam.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(q_cam)

# ---------------------------------------------------------------- lights
opt = JOB["optics"]
tint = [opt["channels"][k]["sun_tint"] for k in ("R", "G", "B")]
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateColorAttr(Gf.Vec3f(*tint))
sun.CreateAngleAttr(30.0)  # broad: light field is diffuse after scattering in the water column
sun_el = math.radians(water["surface_irradiance"]["sun_elevation_deg"])
sun_el_uw = math.acos(min(1.0, math.cos(sun_el) / 1.34))  # refraction at the surface (Snell), n_sw ~ 1.34
UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(0, math.degrees(math.pi / 2 - sun_el_uw), 30.0),
                                      UsdGeom.XformCommonAPI.RotationOrderXYZ)
dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
dome.CreateColorAttr(Gf.Vec3f(*tint))
SUN_I, DOME_I = 1.0, 0.6  # relative split direct/diffuse (configured); absolute scale set by calibration below
lamps = []
lc = dev["lights"]
for k in range(int(lc["count"])):
    yoff = (-0.12 if k % 2 == 0 else 0.12) * (1 if k < 2 else 1.5)
    zoff = 0.10 if k < 2 else -0.08
    lp = UsdLux.DiskLight.Define(stage, f"/World/ROV/Lamp{k}")  # emits along its local -Z
    lp.CreateRadiusAttr(0.02)
    lp.CreateEnableColorTemperatureAttr(True)
    lp.CreateColorTemperatureAttr(float(lc["color_temperature_k"]))
    sh = UsdLux.ShapingAPI.Apply(lp.GetPrim())
    sh.CreateShapingConeAngleAttr(lc["beam_angle_deg"] / 2)
    sh.CreateShapingConeSoftnessAttr(0.3)
    lp.AddTranslateOp().Set(Gf.Vec3d(0.22, yoff, zoff))
    # same orientation as the camera: local -Z = optical axis
    lp.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(q_cam)
    lamps.append(lp)


sun.CreateIntensityAttr(SUN_I * 1000.0)
dome.CreateIntensityAttr(DOME_I * 1000.0)
LAMP_BASE = 5.0e5  # renderer units; only the calibrated ratio matters, but a bright pass avoids amplifying leakage
for _lp in lamps:
    _lp.CreateIntensityAttr(LAMP_BASE)


def set_lights(ambient, lamp):
    """Switch light groups on/off by visibility (setting intensity to 0 was not honoured by RTX in our tests)."""
    for prim, on in ((sun, ambient > 0), (dome, ambient > 0), *((lp, lamp > 0) for lp in lamps)):
        im = UsdGeom.Imageable(prim)
        im.MakeVisible() if on else im.MakeInvisible()


# Calibration plate: created now and only toggled visible/invisible later. Adding or removing prims after the
# render product exists re-numbers the segmentation ids and corrupted the labels in an earlier version.
plate = UsdGeom.Cube.Define(stage, "/World/CalPlate")
plate.CreateDisplayColorAttr([Gf.Vec3f(1, 1, 1)])
p_t = plate.AddTranslateOp()
p_o = plate.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
p_s = plate.AddScaleOp()
p_s.Set(Gf.Vec3f(0.3, 0.3, 0.002))
p_t.Set(Gf.Vec3d(0, 0, 50.0))
UsdGeom.Imageable(plate).MakeInvisible()

# ---------------------------------------------------------------- render products / annotators
rp = rep.create.render_product("/World/ROV/Camera", (W, H))
ann = {}
for name in ("HdrColor", "distance_to_camera", "distance_to_image_plane", "semantic_segmentation",
             "instance_id_segmentation", "bounding_box_2d_tight"):
    kw = {"init_params": {"colorize": False}} if "segmentation" in name else {}
    a = rep.AnnotatorRegistry.get_annotator(name, **kw)
    a.attach(rp)
    ann[name] = a


def render(subframes):
    rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)


def hdr():
    return np.asarray(ann["HdrColor"].get_data(), np.float32)[..., :3]


world.reset()
rov_prim = RigidPrim("/World/ROV", name="rov")
rov_prim.initialize()
for _ in range(R["warmup_frames"]):
    render(2)
log("stage ready")

# ---------------------------------------------------------------- exposure / lamp calibration
# A white Lambertian plate measures (a) the ambient irradiance on a horizontal seabed patch and (b) the lamp
# irradiance on a plate 1 m in front of the camera. Gains then reproduce the physically estimated ratio
# `lamp_to_ambient` independent of the renderer's light units.
UsdGeom.Imageable(plate).MakeVisible()
pose0 = rov_prim.get_world_poses()
rp_pos = np.asarray(pose0[0])[0]
Rb = fr.quat_to_mat(np.asarray(pose0[1])[0])  # quaternion w, x, y, z
R_cam_w = Rb @ R_cam_in_body
cam_fwd = R_cam_w @ np.array([0, 0, -1.0])
cam_pos = rp_pos + Rb @ np.array(cam_cfg["mount_offset_m"])
cy_, cx_ = H // 2, W // 2
# (a) ambient: horizontal white plate on the camera ray at 1.2 m
p_t.Set(Gf.Vec3d(*(cam_pos + 1.2 * cam_fwd)))
p_o.Set(Gf.Quatd(1, 0, 0, 0))
set_lights(1000.0, 0.0)
for _ in range(4):
    render(8)
amb_white = float(np.median(hdr()[cy_ - 8:cy_ + 8, cx_ - 8:cx_ + 8, 1]))
# (b) lamps: plate facing the camera (plate z = camera +Z) at 1 m
p_t.Set(Gf.Vec3d(*(cam_pos + 1.0 * cam_fwd)))
p_o.Set(mat_to_gfquat(R_cam_w))
set_lights(0.0, 1000.0)
for _ in range(4):
    render(8)
lamp_white = float(np.median(hdr()[cy_ - 8:cy_ + 8, cx_ - 8:cx_ + 8, 1]))
if os.environ.get("CALIB_DEBUG"):
    import imageio.v3 as _iio
    for k in range(6):
        render(8)
        im = hdr()
        log(f"lamp pass repeat {k}: center {np.median(im[cy_ - 8:cy_ + 8, cx_ - 8:cx_ + 8, 1]):.4g} "
            f"img max {im.max():.4g} mean {im.mean():.4g}")
    _iio.imwrite(os.path.join(OUT, "calib_lamp.png"), (np.clip(im / max(im.max(), 1e-9), 0, 1) ** 0.45 * 255).astype(np.uint8))
    p_t.Set(Gf.Vec3d(*(cam_pos + 1.2 * cam_fwd)))
    p_o.Set(Gf.Quatd(1, 0, 0, 0))
    set_lights(1000.0, 0.0)
    for k in range(3):
        render(8)
        im = hdr()
        log(f"ambient repeat {k}: center {np.median(im[cy_ - 8:cy_ + 8, cx_ - 8:cx_ + 8, 1]):.4g}")
    _iio.imwrite(os.path.join(OUT, "calib_amb.png"), (np.clip(im / max(im.max(), 1e-9), 0, 1) ** 0.45 * 255).astype(np.uint8))
    log(f"cam_pos {cam_pos} cam_fwd {cam_fwd}")
    app.close()
    sys.exit(0)
UsdGeom.Imageable(plate).MakeInvisible()
p_t.Set(Gf.Vec3d(0, 0, 50.0))
ratio = float(opt.get("lamp_to_ambient", 1.0)) if R.get("lamps_on", True) else 0.0
EXPO = R["white_level"] / max(amb_white, 1e-9)          # ambient-lit white plate -> white_level
LAMP_GAIN = ratio * amb_white / max(lamp_white, 1e-9)   # lamp pass scaled to the target ratio
log(f"calibration: ambient white {amb_white:.4g}, lamp white@1m {lamp_white:.4g}, lamp/ambient target {ratio:.3f}")

# ---------------------------------------------------------------- controller + hydrodynamics
dt = 1.0 / R["physics_hz"]
sub = int(round(R["physics_hz"] / R["fps"]))
rho = JOB["seawater_density_kg_m3"]
g = 9.81
vol = dev["displaced_volume_m3"]
lin, quad = dev["damping_linear"], dev["damping_quadratic"]
amass = dev["added_mass"]
tmax = dev["max_thrust"]
m = dev["mass_kg"]
current = np.array(water["current_m_s"], float)
ctrl = JOB["controller"]


def body_forces(pos, quat, v_world, w_world, t):
    """Thrust (PD station keeping + yaw tracking of the fish), damping on water-relative velocity, buoyancy."""
    Rb = fr.quat_to_mat(quat)
    v_rel_b = Rb.T @ (v_world - current)
    w_b = Rb.T @ w_world
    # hydrodynamic damping (body frame): D(v) = lin + quad*|v|
    keys = ("surge", "sway", "heave")
    Fd_b = np.array([-(lin[k] + quad[k] * abs(v_rel_b[i])) * v_rel_b[i] for i, k in enumerate(keys)])
    Md_z = -(lin["yaw"] + quad["yaw"] * abs(w_b[2])) * w_b[2]
    # station keeping: target position fixed, yaw towards the fish (passive observation, no approach)
    fp, _, _, _ = fish_state(min(t, T_total))
    err_w = np.array(scen["rov_start"]) - pos
    F_cmd_w = ctrl["kp_pos"] * err_w - ctrl["kd_pos"] * v_world
    F_cmd_b = Rb.T @ F_cmd_w
    yaw = math.atan2(Rb[1, 0], Rb[0, 0])
    yaw_t = math.atan2(fp[1] - pos[1], fp[0] - pos[0])
    e_yaw = (yaw_t - yaw + math.pi) % (2 * math.pi) - math.pi
    M_cmd = ctrl["kp_yaw"] * e_yaw - ctrl["kd_yaw"] * w_b[2]
    lim = np.array([tmax["surge_n"], tmax["sway_n"], tmax["heave_n"]])
    # net buoyancy is compensated by the vertical thrusters (feed-forward)
    net_buoy_w = np.array([0, 0, rho * g * vol - m * g])
    F_cmd_b = F_cmd_b - Rb.T @ net_buoy_w
    F_thr_b = np.clip(F_cmd_b, -lim, lim)
    M_thr = float(np.clip(M_cmd, -tmax["yaw_nm"], tmax["yaw_nm"]))
    # added mass (diagonal): scale the hydrodynamic+thrust force by m/(m+m_a) per body axis
    am = np.array([amass["surge_kg"], amass["sway_kg"], amass["heave_kg"]])
    scale = m / (m + am)
    F_b = (F_thr_b + Fd_b) * scale
    Iz = dev["inertia_kg_m2"][2]
    M_z = (M_thr + Md_z) * Iz / (Iz + amass["yaw_kg_m2"])
    F_w = Rb @ F_b + np.array([0, 0, rho * g * vol])  # buoyancy (gravity is applied by PhysX)
    M_w = Rb @ np.array([0.0, 0.0, M_z])
    return F_w, M_w, {"thrust_body_n": F_thr_b.tolist(), "yaw_moment_nm": M_thr, "damping_body_n": Fd_b.tolist()}


# ---------------------------------------------------------------- main loop
writer = fr.ClipWriter(OUT, JOB, W, H)
imu_rows = []
t = 0.0
prev_v = None
sensor_rng = np.random.default_rng(JOB["seed"] + 1)
baro_offset = sensor_rng.normal(0, dev["sensors"]["pressure"]["accuracy_mbar"] / 2)  # fixed per run
temp_offset = sensor_rng.normal(0, dev["sensors"]["pressure"]["temperature_accuracy_c"] / 2)
for i in range(n_frames):
    # --- physics substeps (rendering pauses the timeline, so resume it before stepping PhysX)
    if i > 0:
        world.play()
    for k in range(sub if i > 0 else 0):
        pos, quat = (np.asarray(a)[0] for a in rov_prim.get_world_poses())
        v = np.asarray(rov_prim.get_linear_velocities())[0]
        w = np.asarray(rov_prim.get_angular_velocities())[0]
        F_w, M_w, info = body_forces(pos, quat, v, w, t)
        rov_prim.apply_forces_and_torques_at_pos(forces=F_w[None].astype(np.float32),
                                                 torques=M_w[None].astype(np.float32), is_global=True)
        world.step(render=False)
        t += dt
        v2 = np.asarray(rov_prim.get_linear_velocities())[0]
        w2 = np.asarray(rov_prim.get_angular_velocities())[0]
        pos2, quat2 = (np.asarray(a)[0] for a in rov_prim.get_world_poses())
        acc_w = (v2 - v) / dt
        imu_rows.append(fr.imu_sample(t, pos2, quat2, v2, w2, acc_w, info, dev, sensor_rng))
    t_frame = i / R["fps"]
    # --- sturgeon pose + body undulation at the frame time
    fpos, psi, fvel, zb = fish_state(t_frame)
    fx_ops[0].Set(Gf.Vec3d(*fpos))
    gq = quat_zyx(psi, -pitch)
    fx_ops[1].Set(gq)
    fq = [gq.GetReal(), *gq.GetImaginary()]
    Vd = sturgeon_mod.deform(fish["V"], fish["S"], t_frame, kin)
    fish_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(Vd))
    # --- two render passes (ambient only, lamps only) at the same instant
    p_before = np.asarray(rov_prim.get_world_poses()[0])[0].copy()
    set_lights(1000.0, 0.0)
    render(R["rt_subframes"])
    amb = hdr()
    rng_m = np.asarray(ann["distance_to_camera"].get_data(), np.float32)
    zdep = np.asarray(ann["distance_to_image_plane"].get_data(), np.float32)
    sem = ann["semantic_segmentation"].get_data()
    ins = ann["instance_id_segmentation"].get_data()
    bb = ann["bounding_box_2d_tight"].get_data()
    if R.get("lamps_on", True):
        set_lights(0.0, 1000.0)
        render(R["rt_subframes"])
        lamp = hdr()
    else:
        lamp = np.zeros_like(amb)
    pos, quat = (np.asarray(a)[0] for a in rov_prim.get_world_poses())
    v = np.asarray(rov_prim.get_linear_velocities())[0]
    w = np.asarray(rov_prim.get_angular_velocities())[0]
    if np.linalg.norm(pos - p_before) > 1e-6:
        log(f"WARNING: ROV moved {np.linalg.norm(pos - p_before):.2e} m during rendering (physics stepped by render)")
    cam_tf = np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(0)).T  # 4x4, column-vector convention
    writer.add_frame(i, t_frame, amb * EXPO, lamp * EXPO * LAMP_GAIN, rng_m, zdep, sem, ins, bb,
                     rov={"pos": pos, "quat": quat, "v": v, "w": w, "t_phys": t},
                     cam_tf=cam_tf, fish={"pos": fpos, "psi": psi, "pitch": pitch, "vel": fvel, "seabed_z": zb,
                                          "verts_local": Vd, "keypoints": fish["keypoints"], "quat": fq,
                                          "faces": fish["F"]},
                     baro_offset=baro_offset, temp_offset=temp_offset, rng=sensor_rng)
    if i in (0, 6):
        log(f"semantic idToLabels: {sem['info'].get('idToLabels')}")
        log(f"instance idToLabels: {ins['info'].get('idToLabels')}")
    if i % 24 == 0 or i < 3:
        log(f"frame {i}/{n_frames} t_phys {t:.3f} rov ({pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}) v ({v[0]:.4f},{v[1]:.4f},"
            f"{v[2]:.4f}) yaw_rate {w[2]:.4f} fish ({fpos[0]:.2f},{fpos[1]:.2f})")

writer.finish(imu_rows, meta_extra={
    "calibration": {"ambient_white": amb_white, "lamp_white_1m": lamp_white, "exposure_gain": EXPO,
                    "lamp_gain": LAMP_GAIN, "lamp_to_ambient_target": ratio},
    "fish_mesh": {"vertices": int(len(fish["V"])), "faces": int(len(fish["F"])),
                  "total_length_m": fish["total_length_m"], "fork_length_m": fish["fork_length_m"],
                  "max_depth_m": fish["max_depth_m"]},
    "kinematics": kin, "seabed": {"n": sb["n"], "res_m": sb["res"], "rocks": len(sb["rocks"])},
    "isaac_sim_version": __import__("isaacsim").__version__ if hasattr(__import__("isaacsim"), "__version__") else "5.1.0",
    "wall_seconds": time.time() - T_START})
log("done")
app.close()
