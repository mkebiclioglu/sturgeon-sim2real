"""Procedural Atlantic sturgeon mesh built from published morphometrics (configs/species/atlantic_sturgeon.yaml).

Local frame: +x = snout direction, +y = fish's left, +z = dorsal. Origin at the body's approximate centre of
volume (s0 = 0.42 of total length behind the snout). `s` in [0, 1] is the normalised position from snout tip (0) to
the tip of the upper caudal lobe (1 = total length).

The geometry is a parametric approximation: proportions that have a cited source (head length, snout length, max
depth, caudal peduncle, pectoral fin) are respected; shapes without a source (cross-section, fin outlines, tail lobe
angles) are plausible choices documented here and in docs/PARAMETERS.md.
"""
from __future__ import annotations

import math

import numpy as np

S0 = 0.42


def _interp(s, pts):
    xs, ys = zip(*pts)
    return np.interp(s, xs, ys)


def _profiles(p: dict):
    """Depth and width (fraction of TL) along s, built from fractions of fork length."""
    fl = 1.0 / (1.0 + p["tl_minus_fl_fraction_of_fl"])  # FL as a fraction of TL
    head = p["head_length_frac_fl"] * fl
    snout = p["snout_length_frac_fl"] * fl
    dmax = p["max_depth_frac_fl"] * fl
    ped = 1.0 - p["caudal_peduncle_frac_fl"] * fl - (1.0 - fl)  # start of caudal peduncle (s)
    depth = [(0.0, 0.0), (0.02, 0.018), (snout, 0.045), (head, 0.75 * dmax), (0.36, dmax), (0.50, 0.93 * dmax),
             (0.62, 0.70 * dmax), (ped, 0.42 * dmax), (fl * 0.97, 0.28 * dmax), (1.0, 0.0)]
    # width/depth: flattened shovel snout (>1), near-round body (cfg), narrow peduncle
    wr = [(0.0, 1.9), (snout, 1.7), (head, 1.25), (0.36, p["max_width_over_depth"]), (0.62, 0.95), (ped, 0.75),
          (1.0, 0.55)]
    return depth, wr, fl, head, snout, ped


def build(species_body: dict, n_s: int = 140, n_theta: int = 40) -> dict:
    p = species_body
    TL = float(p["total_length_m"])
    depth_pts, wr_pts, fl, head, snout, ped = _profiles(p)
    s = np.linspace(0.0, 1.0, n_s)
    depth = _interp(s, depth_pts)
    width = depth * _interp(s, wr_pts)
    # Heterocercal tail: the body axis bends up through the upper caudal lobe behind the fork.
    zc = np.where(s > fl * 0.97, (s - fl * 0.97) * math.tan(math.radians(18.0)), 0.0)
    zc += np.where(s < snout, -0.010 * (1 - s / snout), 0.0)  # snout tip slightly below the dorsal line
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    # Pentagonal cross-section with a vertex at the dorsal midline (theta = 90 deg)
    pent = 1.0 + 0.07 * np.cos(5 * (th - np.pi / 2))
    flat_belly = np.where(np.sin(th) < 0, 0.85, 1.0)  # flatter ventral side (benthic feeder)
    verts, cols, ss, parts = [], [], [], []
    colr = p["coloration"]
    for i, si in enumerate(s):
        for j, t in enumerate(th):
            y = 0.5 * width[i] * np.cos(t) * pent[j]
            z = 0.5 * depth[i] * np.sin(t) * pent[j] * flat_belly[j] + zc[i]
            verts.append(((S0 - si), y, z))
            sv = np.sin(t)
            c = np.interp(sv, [-1, -0.35, 0.3, 1], [0, 0, 1, 2])
            base = [np.array(colr["belly"]), np.array(colr["flank"]), np.array(colr["dorsal"])]
            k = int(min(1, c))
            f = c - k
            cols.append(base[k] * (1 - f) + base[min(2, k + 1)] * f)
            ss.append(si)
            parts.append(0)
    V = np.array(verts) * TL
    faces = []
    for i in range(n_s - 1):
        for j in range(n_theta):
            a, b = i * n_theta + j, i * n_theta + (j + 1) % n_theta
            c_, d = a + n_theta, b + n_theta
            faces += [(a, c_, b), (b, c_, d)]
    mesh = {"V": [V], "F": [np.array(faces)], "C": [np.array(cols)], "S": [np.array(ss)], "P": [np.array(parts)]}

    def body_point(si, theta, outward=0.0):
        d = float(np.interp(si, s, depth)); w = float(np.interp(si, s, width)); z0 = float(np.interp(si, s, zc))
        pf = 1.0 + 0.07 * math.cos(5 * (theta - math.pi / 2))
        fb = 0.85 if math.sin(theta) < 0 else 1.0
        return np.array([(S0 - si) * TL, (0.5 * w * math.cos(theta) * pf + outward * math.cos(theta)) * TL,
                         (0.5 * d * math.sin(theta) * pf * fb + outward * math.sin(theta)) * TL + z0 * TL])

    def add_fin(pts, color, part, thickness=0.004):
        """Thin double-sided fin from a polygon (list of 3D points, first two on the body)."""
        P = np.array(pts)
        n = len(P)
        base = sum(len(v) for v in mesh["V"])
        normal = np.cross(P[1] - P[0], P[2] - P[0])
        normal = normal / (np.linalg.norm(normal) + 1e-9) * thickness * TL * 0.5
        Vf = np.vstack([P + normal, P - normal])
        F = []
        for k in range(1, n - 1):
            F += [(0, k, k + 1), (n, n + k + 1, n + k)]
        for k in range(n):
            k2 = (k + 1) % n
            F += [(k, n + k, k2), (k2, n + k, n + k2)]
        mesh["V"].append(Vf)
        mesh["F"].append(np.array(F) + base)
        mesh["C"].append(np.tile(color, (2 * n, 1)))
        mesh["S"].append(np.array([S0 - q[0] / TL for q in Vf]))
        mesh["P"].append(np.full(2 * n, part))

    fin_c = np.array(colr["flank"]) * 0.8
    edge_c = np.array(colr["belly"])
    pec = p["pectoral_fin_frac_fl"] * fl
    for side in (1, -1):  # pectoral fins: ventrolateral, swept back and out
        th0 = math.radians(-35 if side > 0 else -145)
        a, b = body_point(head + 0.01, th0), body_point(head + 0.06, th0)
        tip = a + np.array([-pec * 0.75, side * pec * 0.55, -pec * 0.25]) * TL
        add_fin([a, b, tip + np.array([-0.01, 0, 0]) * TL, tip], fin_c, 2)
        th1 = math.radians(-50 if side > 0 else -130)  # pelvic fins
        a, b = body_point(0.58, th1), body_point(0.62, th1)
        tip = a + np.array([-0.07, side * 0.04, -0.03]) * TL
        add_fin([a, b, tip], fin_c, 3)
    # dorsal fin (posterior, near the tail) and anal fin
    a, b = body_point(0.66, math.pi / 2), body_point(0.76, math.pi / 2)
    add_fin([a, b, b + np.array([-0.035, 0, 0.012]) * TL, a + np.array([-0.06, 0, 0.065]) * TL], fin_c, 4)
    a, b = body_point(0.70, -math.pi / 2), body_point(0.77, -math.pi / 2)
    add_fin([a, b, b + np.array([-0.03, 0, -0.01]) * TL, a + np.array([-0.05, 0, -0.055]) * TL], fin_c, 5)
    # lower caudal lobe (the upper lobe is the upturned body axis)
    fork = body_point(fl * 0.97, -math.pi / 2)
    a = body_point(fl * 0.93, -math.pi / 2)
    add_fin([a, fork, fork + np.array([-0.085, 0, -0.075]) * TL], fin_c, 6)
    upper_tip = np.array([(S0 - 1.0) * TL, 0.0, float(zc[-1]) * TL])
    up_a = body_point(fl * 0.95, math.pi / 2)
    add_fin([up_a, upper_tip, up_a + np.array([-0.04, 0, 0.03]) * TL], fin_c, 6)
    # barbels: four short threads in a transverse line between snout tip and mouth
    for yb in (-0.012, -0.004, 0.004, 0.012):
        root = body_point(snout * 0.55, -math.pi / 2) + np.array([0, yb, 0]) * TL
        add_fin([root, root + np.array([0.004, 0, 0]) * TL, root + np.array([-0.004, 0, -0.022]) * TL],
                edge_c, 7, thickness=0.002)
    # scutes: five rows of small pyramids (dorsal, 2 lateral, 2 ventrolateral)
    rows = p["scute_rows"]
    scute_c = np.array(colr["scute"])
    specs = [(math.pi / 2, rows["dorsal"], (head + 0.02, 0.64), 0.0075)]
    for side_th in (math.radians(18), math.radians(162)):
        specs.append((side_th, rows["lateral_per_side"], (head + 0.02, fl * 0.92), 0.0045))
    for side_th in (math.radians(-60), math.radians(-120)):
        specs.append((side_th, rows["ventral_per_side"], (head + 0.06, 0.58), 0.004))
    for theta, count, (sa, sb), hgt in specs:
        for si in np.linspace(sa, sb, count):
            base = sum(len(v) for v in mesh["V"])
            ds = 0.35 * (sb - sa) / count
            c0 = body_point(si, theta)
            corners = [body_point(si - ds, theta), body_point(si, theta + 0.18), body_point(si + ds, theta),
                       body_point(si, theta - 0.18)]
            apex = body_point(si, theta, outward=hgt)
            Vs = np.vstack(corners + [apex, c0])
            Fs = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
            mesh["V"].append(Vs)
            mesh["F"].append(np.array(Fs) + base)
            mesh["C"].append(np.tile(scute_c, (6, 1)))
            mesh["S"].append(np.full(6, si))
            mesh["P"].append(np.full(6, 8))
    V = np.vstack(mesh["V"]).astype(np.float32)
    F = np.vstack(mesh["F"]).astype(np.int32)
    C = np.clip(np.vstack(mesh["C"]), 0, 1).astype(np.float32)
    Sv = np.clip(np.concatenate(mesh["S"]), 0, 1).astype(np.float32)
    Pv = np.concatenate(mesh["P"]).astype(np.int8)
    # Keypoints (vertex indices into V) for 2D annotation and proportion checks
    def nearest(pt):
        return int(np.argmin(np.linalg.norm(V - pt, axis=1)))
    kps = {
        "snout_tip": nearest(np.array([S0 * TL, 0, -0.010 * TL])),
        "head_end_dorsal": nearest(body_point(head, math.pi / 2)),
        "dorsal_fin_origin": nearest(body_point(0.66, math.pi / 2)),
        "caudal_fork": nearest(fork),
        "upper_lobe_tip": nearest(upper_tip),
        "max_depth_dorsal": nearest(body_point(0.36, math.pi / 2)),
        "max_depth_ventral": nearest(body_point(0.36, -math.pi / 2)),
    }
    return {"V": V, "F": F, "C": C, "S": Sv, "P": Pv, "keypoints": kps, "total_length_m": TL,
            "fork_length_m": fl * TL, "fl_frac_tl": fl, "max_depth_m": float(depth.max() * TL)}


def tailbeat(species: dict) -> dict:
    """Swimming kinematics from config: speed, Strouhal-derived tailbeat frequency, amplitude, wavelength."""
    sw = species["swimming"]
    L = float(species["body"]["total_length_m"])
    U = sw["speed_body_lengths_per_s"] * L
    A_pp = sw["tail_peak_to_peak_amplitude_frac_l"] * L
    f = sw["strouhal_number"] * U / A_pp
    return {"speed_m_s": U, "tail_amp_pp_m": A_pp, "tailbeat_hz": f, "wavelength_m": sw["body_wavelength_frac_l"] * L,
            "body_length_m": L}


def deform(V: np.ndarray, S: np.ndarray, t: float, kin: dict, phase0: float = 0.0) -> np.ndarray:
    """Travelling-wave lateral undulation y += A(s) sin(2 pi (s L / lambda - f t)).

    Amplitude envelope A(s) = (A_pp/2) * (0.1 - 0.5 s + 1.4 s^2) (normalised to 1 at the tail; quadratic envelope
    typical of subcarangiform swimmers, e.g. Videler 1993). Not measured for Atlantic sturgeon."""
    L = kin["body_length_m"]
    env = (0.1 - 0.5 * S + 1.4 * S ** 2)
    A = 0.5 * kin["tail_amp_pp_m"] * env
    out = V.copy()
    out[:, 1] += A * np.sin(2 * np.pi * (S * L / kin["wavelength_m"] - kin["tailbeat_hz"] * t) + phase0)
    return out


def write_obj(path, V, F, C=None):
    with open(path, "w") as f:
        for i, v in enumerate(V):
            if C is not None:
                f.write("v %.5f %.5f %.5f %.4f %.4f %.4f\n" % (*v, *C[i]))
            else:
                f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for a, b, c in F + 1:
            f.write(f"f {a} {b} {c}\n")
