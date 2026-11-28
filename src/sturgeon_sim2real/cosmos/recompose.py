"""Physics-consistent recomposition: put the measured water back on top of a Cosmos output.

Cosmos3 transfer (vLLM-Omni path, unweighted controls) renders the scene with far clearer water than the MWRA data
imply. Treating the Cosmos frame as the clear-water appearance J, we re-apply the same image-formation model the
simulator used, with ground-truth range from the simulator:

    I = J * exp(-c r) + B_inf * (1 - exp(-c r))        (per channel, linear radiance)

Pixels beyond the visibility gate (no depth in the control) get t = 0, i.e. pure water colour. Lamp light is not
treated separately here (single attenuation), so near-field lamp-lit objects come out slightly too bright.
"""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np


def _lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(lin):
    lin = np.clip(lin, 0, 1)
    return (np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def recompose(clip: Path, src_variant: str = "dse", out_variant: str = "dse_phys") -> Path:
    meta = json.loads((clip / "clip_meta.json").read_text())
    c = np.array(meta["optics"]["oceansim"]["atten_coeff"], np.float32)
    B = np.array(meta["optics"]["oceansim"]["backscatter_value"], np.float32)
    z = np.load(clip / "gt_cosmos_res.npz")["depth_m"].astype(np.float32)  # visibility-gated z-depth, 0 = none
    cw, ch = meta["cosmos_size"]
    K = meta["intrinsics"]
    s = meta["render_size"][1] / ch  # full-res pixels per Cosmos pixel
    u, v = np.meshgrid((np.arange(cw) + 0.5) * s + meta["cosmos_crop_x"], (np.arange(ch) + 0.5) * s)
    ray = np.sqrt(1 + ((u - K["cx"]) / K["fx"]) ** 2 + ((v - K["cy"]) / K["fy"]) ** 2).astype(np.float32)
    frames = []
    for i, f in enumerate(iio.imiter(clip / f"cosmos_enhanced_{src_variant}.mp4")):
        r = np.where(z[i] > 0, z[i] * ray, np.inf)[..., None]
        t = np.exp(-c * r)
        frames.append(_srgb(_lin(f[..., :3]) * t + B * (1 - t)))
    out = clip / f"cosmos_enhanced_{out_variant}.mp4"
    iio.imwrite(out, np.stack(frames), fps=meta["fps"], codec="libx264", output_params=["-crf", "14"],
                macro_block_size=1)
    (clip / f"cosmos_run_{out_variant}.json").write_text(json.dumps({
        "variant": {"name": out_variant, "derived_from": src_variant,
                    "method": "I = J exp(-c r) + B_inf (1 - exp(-c r)) on the Cosmos frame (linear), simulator range"},
        "coefficients": {"c_per_m": c.tolist(), "B_inf": B.tolist()}}, indent=1))
    return out
