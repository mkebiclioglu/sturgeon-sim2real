"""Water optics: derive per-RGB-channel coefficients for OceanSim's underwater image-formation model.

OceanSim (UW_render_2) renders  I_c = J_c * exp(-beta_D,c * r) + B_inf,c * (1 - exp(-beta_B,c * r)),
r = range along the camera ray. We set the coefficients from measured water-clarity data:

1. Kd(PAR) and Secchi depth z_SD are measured (MWRA) or estimated (see the water YAML).
2. Beam attenuation at ~550 nm from Secchi theory:   z_SD = Gamma / (c + Kd)   (Preisendorfer 1986; Gamma ~ 8.7,
   Tyler 1968 as commonly cited)  =>  c550 = Gamma / z_SD - Kd.
   If z_SD is unknown it is taken from Kd * z_SD = 1.44 (Holmes 1970, coastal water).
3. Spectral shape per camera channel: c(lambda) = a_w(lambda) + a_g(lambda) + c_p(550) * (lambda/550)^-1
   - pure-water absorption a_w from Pope & Fry 1997 (transcribed table below),
   - CDOM a_g(lambda) = a_g(440) exp(-0.014 (lambda - 440)),
   - particle attenuation ~ lambda^-gamma with gamma = 1 (Zaneveld & Pegau 2003, Eq. 20 discussion).
   Kd per channel uses the same absorption differences around Kd(PAR) (an approximation: Kd(PAR) ~ Kd(550)).
4. beta_D = beta_B = c per channel (single-attenuation fog model, Schechner & Karpel 2005). Akkaynak & Treibitz
   (2018) show beta_D differs from c in practice; this is a documented simplification.
5. Veiling light B_inf,c = k * (b/c)_c * T_c, with T_c the daylight colour at depth and b = c - a, particle
   absorption a_p ~ 0.1 c_p (assumed). k is configured, because absolute radiance depends on exposure.
6. ROV lamp light travels lamp -> object -> camera, so the renderer's lamp-only pass gets an extra exp(-c r)
   (lamp co-located with the camera) before the OceanSim equation is applied. Lamp backscatter is not modelled.

Horizontal visibility of a black target, y = 4.8 / c (Zaneveld & Pegau 2003; Davies-Colley 1988), is reported as a
derived check value and compared against the rendered images in the physical validation layer.
"""
from __future__ import annotations

import json
import math

import numpy as np

# Pope & Fry (1997) pure-water absorption, m^-1, 10 nm steps (transcribed; verify against the source table).
_AW_NM = np.arange(400, 710, 10)
_AW = np.array([0.00663, 0.00473, 0.00454, 0.00495, 0.00635, 0.00922, 0.00979, 0.0106, 0.0127, 0.0150, 0.0204,
                0.0325, 0.0409, 0.0434, 0.0474, 0.0565, 0.0619, 0.0695, 0.0896, 0.1351, 0.2224, 0.2644, 0.2755,
                0.2916, 0.3108, 0.340, 0.410, 0.439, 0.465, 0.516, 0.624])
# Effective wavelengths of the camera's R, G, B channels (estimated for a Bayer CMOS sensor such as the IMX322).
CHANNEL_NM = {"R": 610.0, "G": 540.0, "B": 465.0}
SECCHI_GAMMA = 8.7
HOLMES_KD_ZSD = 1.44
VIS_CONST = 4.8
CDOM_SLOPE = 0.014


def a_water(nm: float) -> float:
    return float(np.interp(nm, _AW_NM, _AW))


def a_cdom(nm: float, a440: float) -> float:
    return a440 * math.exp(-CDOM_SLOPE * (nm - 440.0))


def derive(water: dict, camera_depth_m: float, seabed_depth_m: float, lights: dict | None = None,
           veil_k: float = 0.45) -> dict:
    """Return OceanSim coefficients, lighting ratios and check values (all kind=derived unless noted).

    Images are produced in exposure-normalised units (the camera's auto-exposure scales the ambient daylight at the
    seabed to a fixed level), so only *relative* quantities are needed:
      - sun_tint: spectral shape of daylight after the water column, T_c = exp(-Kd_c z) / max_c T_c
      - B_inf_c = veil_k * omega_c * T_c   (veil_k: configured brightness of the water background relative to
        daylight-lit sand; not derivable without the volume scattering function)
      - lamp_to_ambient: on-axis irradiance of the ROV lights at 1 m divided by the PAR daylight irradiance at the
        seabed (estimated from Lumen specs and NASA POWER irradiance; see docs/PARAMETERS.md)
    """
    kd = float(water["kd_par_per_m"])
    zsd = water.get("secchi_m")
    zsd_source = "measured"
    if not zsd:
        zsd = HOLMES_KD_ZSD / kd
        zsd_source = "derived from Kd (Holmes 1970, Kd*zSD=1.44)"
    a440 = float(water.get("cdom_a440_per_m") or 0.0)
    c550 = SECCHI_GAMMA / zsd - kd
    if c550 <= kd:
        raise ValueError(f"inconsistent clarity inputs: c550={c550:.3f} <= Kd={kd:.3f}")
    aw550, ag550 = a_water(550), a_cdom(550, a440)
    cp550 = c550 - aw550 - ag550
    order = ("R", "G", "B")
    ch = {}
    for k in order:
        nm = CHANNEL_NM[k]
        aw, ag = a_water(nm), a_cdom(nm, a440)
        cp = cp550 * (nm / 550.0) ** -1.0
        c = aw + ag + cp
        a = aw + ag + 0.1 * cp
        ch[k] = {"wavelength_nm": nm, "c_per_m": c, "kd_per_m": max(0.02, kd + (aw - aw550) + (ag - ag550)),
                 "albedo": (c - a) / c}
    t = {k: math.exp(-ch[k]["kd_per_m"] * seabed_depth_m) for k in order}
    tmax = max(t.values())
    for k in order:
        ch[k]["sun_tint"] = t[k] / tmax
        ch[k]["B_inf"] = veil_k * ch[k]["albedo"] * ch[k]["sun_tint"]
    out = {"c550_per_m": c550, "kd_par_per_m": kd, "secchi_m": zsd, "secchi_source": zsd_source,
           "visibility_black_target_m": VIS_CONST / c550, "channels": ch, "veil_k": veil_k,
           "seabed_par_fraction_of_surface": math.exp(-kd * seabed_depth_m)}
    out["oceansim"] = {"atten_coeff": [ch[k]["c_per_m"] for k in order],
                       "backscatter_coeff": [ch[k]["c_per_m"] for k in order],
                       "backscatter_value": [ch[k]["B_inf"] for k in order], "scale": 1.0}
    irr = water.get("surface_irradiance") or {}
    if lights and irr.get("shortwave_kwh_m2_day"):
        # Peak clear-ish daytime shortwave ~ daily total spread over ~14 h with a half-sine shape (pi/2 peak factor).
        peak_sw = irr["shortwave_kwh_m2_day"] * 1000.0 / 14.0 * (math.pi / 2)
        par_seabed = 0.45 * peak_sw * math.exp(-kd * seabed_depth_m)          # W/m^2 PAR (PAR ~45% of SW)
        half = math.radians(lights["beam_angle_deg"] / 2.0)
        sr = 2 * math.pi * (1 - math.cos(half))
        lux_1m = lights["count"] * lights["lumens_each"] / sr * math.exp(-c550 * 1.0)
        par_lamp = lux_1m / 250.0                                              # ~250 lm per W PAR for white LEDs
        out["lamp_to_ambient"] = par_lamp / par_seabed
        out["irradiance_estimates"] = {"peak_surface_shortwave_w_m2": peak_sw, "seabed_par_w_m2": par_seabed,
                                       "lamp_par_1m_w_m2": par_lamp, "lamp_lux_1m": lux_1m}
    return out


def summarize(d: dict) -> dict:
    """JSON-safe copy of derive()."""
    return json.loads(json.dumps(d))


def render_underwater(rgb: np.ndarray, range_m: np.ndarray, coeffs: dict) -> np.ndarray:
    """NumPy reference implementation of OceanSim's UW_render_2 kernel (same equation), for tests and CPU use.

    rgb: HxWx3 uint8 clean render; range_m: HxW distance to camera (inf/0 for background -> treated as far)."""
    r = np.where(np.isfinite(range_m) & (range_m > 0), range_m, 1e3).astype(np.float32)[..., None]
    beta_d = np.asarray(coeffs["atten_coeff"], np.float32) * coeffs.get("scale", 1.0)
    beta_b = np.asarray(coeffs["backscatter_coeff"], np.float32) * coeffs.get("scale", 1.0)
    binf = np.asarray(coeffs["backscatter_value"], np.float32) * 255.0
    out = rgb[..., :3].astype(np.float32) * np.exp(-beta_d * r) + binf * (1.0 - np.exp(-beta_b * r))
    return np.clip(out, 0, 255).astype(np.uint8)
