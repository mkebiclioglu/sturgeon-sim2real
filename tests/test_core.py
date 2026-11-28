"""Fast CPU tests for the pure-Python parts (no GPU, no Isaac Sim, no network)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sturgeon_sim2real import config, jobs, optics  # noqa: E402
from sturgeon_sim2real.assets import seabed, sturgeon  # noqa: E402
from sturgeon_sim2real.sim import frames  # noqa: E402

EXP = ROOT / "configs" / "experiments" / "poc_small.yaml"


def test_every_parameter_has_a_known_kind_and_source():
    for f in (ROOT / "configs").rglob("*.yaml"):
        if f.parent.name in ("experiments",) or f.name == "acceptance.yaml":
            continue
        prov = {}
        config.unwrap(config.load_yaml(f), prov, f.stem)
        assert prov, f
        for k, v in prov.items():
            assert v["kind"] in config.KINDS, (f, k)
            assert v.get("source"), (f, k)


def test_optics_secchi_relation_and_visibility():
    w = config.unwrap(config.load_yaml(ROOT / "configs/water/boston_harbor_august.yaml"))
    d = optics.derive(w, camera_depth_m=11.3, seabed_depth_m=12.0)
    # zSD = 8.7 / (c + Kd) must be reproduced exactly
    assert math.isclose(optics.SECCHI_GAMMA / (d["c550_per_m"] + d["kd_par_per_m"]), w["secchi_m"], rel_tol=1e-9)
    assert math.isclose(d["visibility_black_target_m"], 4.8 / d["c550_per_m"])
    # red light is attenuated more than green in daylight (water absorption)
    assert d["channels"]["R"]["kd_per_m"] > d["channels"]["G"]["kd_per_m"]


def test_render_underwater_limits():
    rgb = np.full((2, 2, 3), 200, np.uint8)
    c = {"atten_coeff": [1, 1, 1], "backscatter_coeff": [1, 1, 1], "backscatter_value": [0.2, 0.3, 0.4]}
    near = optics.render_underwater(rgb, np.full((2, 2), 1e-3), c)
    far = optics.render_underwater(rgb, np.full((2, 2), 1e3), c)
    assert np.all(np.abs(near.astype(int) - 200) <= 1)
    assert np.allclose(far[0, 0], [51, 76, 102], atol=1)


def test_sturgeon_mesh_proportions():
    sp = config.unwrap(config.load_yaml(ROOT / "configs/species/atlantic_sturgeon.yaml"))
    m = sturgeon.build(sp["body"])
    L = sp["body"]["total_length_m"]
    assert math.isclose(m["V"][:, 0].max() - m["V"][:, 0].min(), L, rel_tol=0.02)
    fl_ratio = (m["V"][m["keypoints"]["snout_tip"], 0] - m["V"][m["keypoints"]["caudal_fork"], 0]) / L
    assert abs(fl_ratio - 1 / 1.14) < 0.03
    kin = sturgeon.tailbeat(sp)
    assert math.isclose(kin["tailbeat_hz"] * kin["tail_amp_pp_m"] / kin["speed_m_s"], 0.30)
    V2 = sturgeon.deform(m["V"], m["S"], 0.4, kin)
    assert np.allclose(V2[:, [0, 2]], m["V"][:, [0, 2]])  # undulation is lateral only


def test_seabed_height_lookup():
    sb = seabed.build({"composition": {"sand": 0.6, "gravel": 0.3, "mud": 0.1, "cobble_boulder": 0.1},
                       "ripple_wavelength_m": 0.12, "ripple_height_m": 0.015}, size_m=4, res_m=0.1, seed=1)
    i, j = 7, 23
    x, y = sb["V"][i * sb["n"] + j, 0], sb["V"][i * sb["n"] + j, 1]
    assert math.isclose(seabed.height_at(sb, x, y), sb["Z"][i, j], abs_tol=1e-5)


def test_quaternion_roundtrip_and_rle():
    q = np.array([0.9, 0.1, -0.3, 0.2])
    q /= np.linalg.norm(q)
    q2 = frames.mat_to_quat(frames.quat_to_mat(q))
    assert np.allclose(q2 * np.sign(q2[0]), q)
    m = np.zeros((4, 5), bool)
    m[1:3, 2:4] = True
    r = frames.rle_encode(m)
    assert sum(r["counts"]) == 20 and r["counts"][0] == 9


def test_jobs_resolve_and_density():
    js = jobs.build_jobs(EXP)
    assert len(js) == 2
    for j in js:
        assert 1020 < j["seawater_density_kg_m3"] < 1030
        assert j["render"]["frames"] % 4 == 1  # Cosmos3 needs 4k+1 frames


def test_geometric_mask_respects_occlusion():
    job = jobs.build_jobs(EXP)[0]
    w = frames.ClipWriter("/tmp/_s2r_test", job, 64, 48)
    # camera at origin looking down world -z... use identity camera->world: USD camera looks along -Z
    tf = np.eye(4)
    V = np.array([[-0.5, -0.5, -2.0], [0.5, -0.5, -2.0], [0.0, 0.5, -2.0]])
    F = np.array([[0, 1, 2]])
    uv, z = w.project(V, tf)
    assert np.allclose(z, 2.0)
    open_water = np.full((48, 64), np.inf, np.float32)
    seen = np.full((48, 64), 2.0, np.float32)
    occluded = np.full((48, 64), 1.0, np.float32)  # something nearer than the triangle
    assert w.raster_mask(uv, z, F, seen).sum() > 50
    assert w.raster_mask(uv, z, F, occluded).sum() == 0
    assert w.raster_mask(uv, z, F, open_water).sum() == 0
