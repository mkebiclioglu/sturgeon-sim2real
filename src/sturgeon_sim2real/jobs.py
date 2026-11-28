"""Turn an experiment YAML into one self-contained job.json per clip (everything the simulator needs, as numbers)."""
from __future__ import annotations

import json
from pathlib import Path

from . import config, optics


def seawater_density(temp_c: float, sp_psu: float, depth_m: float, lat: float, lon: float) -> float:
    """In-situ density from TEOS-10 (gsw)."""
    import gsw
    p = gsw.p_from_z(-depth_m, lat)
    sa = gsw.SA_from_SP(sp_psu, p, lon, lat)
    ct = gsw.CT_from_t(sa, temp_c, p)
    return float(gsw.rho(sa, ct, p))


def build_jobs(exp_path: str | Path, pod_src_dir: str = "/work/src") -> list[dict]:
    cfg = config.resolve_experiment(exp_path)
    jobs = []
    for k, clip in enumerate(cfg["clips"]):
        water = clip["water"]
        D = float(water["seabed_depth_m"])
        alt = float(clip["rov_altitude_m"])
        lat, lon = water["location"]
        dev = cfg["device"]
        lights = {k2: dev["lights"][k2] for k2 in ("count", "lumens_each", "beam_angle_deg")}
        opt = optics.summarize(optics.derive(water, camera_depth_m=D - alt, seabed_depth_m=D, lights=lights))
        rho = seawater_density(water["temperature_c"], water["salinity_psu"], D - alt, lat, lon)
        d = float(clip["fish_pass_distance_m"])
        scenario = {
            "rov_start": [0.0, 0.0, -D + alt],
            "rov_yaw_deg": 90.0,                 # body +x faces world +y, towards the fish path
            "fish_pass_point": [0.0, d],
            "fish_heading_deg": 0.0,
            "turn_sign": clip.get("turn_sign", 1),
        }
        job = {"experiment": cfg["experiment"], "clip_name": clip["name"], "seed": cfg["seed"] + 101 * k,
               "species": cfg["species"], "device": dev, "water": water, "render": cfg["render"],
               "cosmos": cfg["cosmos"], "controller": cfg["controller"], "scenario": scenario, "optics": opt,
               "seawater_density_kg_m3": rho, "autopilot_fluid_density_kg_m3": dev["autopilot_fluid_density_kg_m3"],
               "provenance": clip["provenance"], "src_dir": pod_src_dir}
        job["provenance"]["derived.seawater_density_kg_m3"] = {
            "kind": "derived", "value": rho, "source": "TEOS-10 (gsw) from temperature, practical salinity, depth"}
        job["provenance"]["derived.beam_attenuation_c550"] = {
            "kind": "derived", "value": opt["c550_per_m"],
            "source": "Secchi relation zSD = 8.7/(c+Kd) (Preisendorfer 1986; Gamma from Tyler 1968, as commonly cited)"}
        job["provenance"]["derived.visibility_black_target_m"] = {
            "kind": "derived", "value": opt["visibility_black_target_m"],
            "source": "y = 4.8/c (Zaneveld & Pegau 2003; Davies-Colley 1988)"}
        job["config_hash"] = config.config_hash(job)
        jobs.append(job)
    return jobs


def describe(job: dict) -> str:
    o = job["optics"]
    return (f"{job['clip_name']}: depth {job['water']['seabed_depth_m']} m, T {job['water']['temperature_c']} C, "
            f"S {job['water']['salinity_psu']} PSU, rho {job['seawater_density_kg_m3']:.2f} kg/m3, "
            f"Kd {o['kd_par_per_m']:.2f}/m, c550 {o['c550_per_m']:.2f}/m, visibility {o['visibility_black_target_m']:.2f} m, "
            f"lamp/ambient {o.get('lamp_to_ambient', float('nan')):.2f}")
