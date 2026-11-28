"""Config loading with provenance.

Parameter files store documented values as {value, kind, source}. `kind` is one of
measured | configured | estimated | derived | not_found. `resolve_experiment()` merges the experiment file with the
species, device and water files it references, unwraps values for the simulator, and keeps a flat provenance table
that is written next to every generated clip.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

KINDS = {"measured", "configured", "estimated", "derived", "not_found"}
ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def unwrap(node, prov: dict | None = None, prefix: str = ""):
    """Strip {value, kind, source} wrappers. Records provenance for every wrapped leaf in `prov`."""
    if isinstance(node, dict):
        if "kind" in node and ("value" in node or node.get("kind") in ("estimated", "not_found")):
            kind = node["kind"]
            if kind not in KINDS:
                raise ValueError(f"{prefix}: unknown kind {kind!r}")
            if prov is not None:
                prov[prefix] = {k: v for k, v in node.items() if k != "value"} | {"value": node.get("value")}
            return copy.deepcopy(node.get("value"))
        return {k: unwrap(v, prov, f"{prefix}.{k}" if prefix else k) for k, v in node.items()}
    if isinstance(node, list):
        return [unwrap(v, prov, f"{prefix}[{i}]") for i, v in enumerate(node)]
    return node


def resolve_experiment(path: str | Path) -> dict:
    """Load an experiment YAML and the parameter files it names. Returns a plain dict ready for the simulator."""
    path = Path(path)
    exp = load_yaml(path)
    base = path.parent
    prov: dict = {}
    out = {"experiment": exp.get("name", path.stem), "seed": int(exp.get("seed", 0))}
    for key in ("species", "device"):
        p = (base / exp[key]).resolve()
        out[key] = unwrap(load_yaml(p), prov, key)
        out[key]["_file"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    out["render"] = exp["render"]
    out["cosmos"] = exp.get("cosmos", {})
    out["controller"] = exp.get("controller", {})
    out["clips"] = []
    for clip in exp["clips"]:
        wp = (base / clip["water"]).resolve()
        cprov: dict = {}
        water = unwrap(load_yaml(wp), cprov, "water")
        c = {k: v for k, v in clip.items() if k != "water"}
        c["water"] = water
        c["water"]["_file"] = str(wp.relative_to(ROOT)) if wp.is_relative_to(ROOT) else str(wp)
        c["provenance"] = {**prov, **cprov}
        out["clips"].append(c)
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
