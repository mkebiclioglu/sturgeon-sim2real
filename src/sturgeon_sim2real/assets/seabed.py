"""Procedural seabed: heightfield with ripples and low-frequency relief, composition-driven colours, and rocks.

Composition fractions (sand / gravel / mud / cobble_boulder) come from the water preset. They are configured
values informed by USGS seafloor maps; the maps do not publish area fractions (see docs/PARAMETERS.md).
"""
from __future__ import annotations

import numpy as np

COLORS = {  # linear RGB albedo, estimated from typical sediment photographs (not measured)
    "sand": np.array([0.55, 0.50, 0.40]),
    "gravel": np.array([0.40, 0.38, 0.34]),
    "mud": np.array([0.30, 0.27, 0.22]),
    "rock": np.array([0.33, 0.32, 0.30]),
}


def _noise(rng, n, scale_cells):
    """Smooth value noise on an n x n grid by bilinear upsampling of a coarse random grid."""
    k = max(2, int(n / scale_cells))
    g = rng.standard_normal((k + 1, k + 1))
    x = np.linspace(0, k, n)
    i = np.clip(x.astype(int), 0, k - 1)
    f = x - i
    a = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
    b = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def build(seabed_cfg: dict, size_m: float = 24.0, res_m: float = 0.06, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = int(size_m / res_m) + 1
    xs = np.linspace(-size_m / 2, size_m / 2, n)
    X, Y = np.meshgrid(xs, xs)
    lam, h = seabed_cfg["ripple_wavelength_m"], seabed_cfg["ripple_height_m"]
    rip_dir = rng.uniform(0, np.pi)
    warp = 0.4 * _noise(rng, n, 40)
    ripples = 0.5 * h * np.sin(2 * np.pi * (X * np.cos(rip_dir) + Y * np.sin(rip_dir)) / lam + warp * 3)
    relief = 0.25 * _noise(rng, n, 120) + 0.06 * _noise(rng, n, 30)
    comp = seabed_cfg["composition"]
    # Patch fields decide which sediment dominates locally; ripples only appear on sand.
    fields = {k: _noise(rng, n, 60) + 2.0 * comp.get(k, 0.0) for k in ("sand", "gravel", "mud")}
    stack = np.stack([fields["sand"], fields["gravel"], fields["mud"]])
    dom = np.argmax(stack, axis=0)
    Z = relief + np.where(dom == 0, ripples, 0.0) + np.where(dom == 1, 0.01 * rng.standard_normal((n, n)), 0.0)
    base = np.stack([COLORS["sand"], COLORS["gravel"], COLORS["mud"]])[dom]
    speckle = 1.0 + np.where(dom == 1, 0.35, 0.08)[..., None] * rng.standard_normal((n, n, 1))
    C = np.clip(base * speckle, 0, 1)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)]).astype(np.int32)
    rocks = []
    n_rocks = int(comp.get("cobble_boulder", 0.0) * 400)
    for _ in range(n_rocks):
        r = float(np.clip(rng.lognormal(np.log(0.10), 0.7), 0.04, 0.9))  # cobble 6-26 cm, some boulders
        px, py = rng.uniform(-size_m / 2 + 1, size_m / 2 - 1, 2)
        rocks.append({"pos": [float(px), float(py)], "radius": r, "flatten": float(rng.uniform(0.45, 0.8)),
                      "seed": int(rng.integers(1 << 30))})
    return {"V": V, "F": F, "C": C.reshape(-1, 3).astype(np.float32), "n": n, "res": res_m, "size": size_m,
            "Z": Z.astype(np.float32), "rocks": rocks}


def height_at(sb: dict, x: float, y: float) -> float:
    n, size = sb["n"], sb["size"]
    i = (y + size / 2) / size * (n - 1)
    j = (x + size / 2) / size * (n - 1)
    i0, j0 = int(np.clip(np.floor(i), 0, n - 2)), int(np.clip(np.floor(j), 0, n - 2))
    fi, fj = i - i0, j - j0
    Z = sb["Z"]
    return float(Z[i0, j0] * (1 - fi) * (1 - fj) + Z[i0, j0 + 1] * (1 - fi) * fj + Z[i0 + 1, j0] * fi * (1 - fj)
                 + Z[i0 + 1, j0 + 1] * fi * fj)


def rock_mesh(radius: float, flatten: float, seed: int, subdiv: int = 2):
    """Irregular rock: icosphere with low-frequency radial noise, flattened vertically."""
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = list(V / np.linalg.norm(V, axis=1, keepdims=True))
    for _ in range(subdiv):
        cache, F2 = {}, []
        def mid(a, b):
            key = tuple(sorted((a, b)))
            if key not in cache:
                m = (V[a] + V[b]) / 2
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    V = np.array(V)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((6, 3))
    bump = 1 + 0.18 * np.tanh(V @ dirs.T).sum(1) / 3
    V = V * bump[:, None] * radius
    V[:, 2] *= flatten
    return V.astype(np.float32), np.array(F, np.int32)
