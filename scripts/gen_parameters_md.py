"""Regenerate docs/PARAMETERS.md from the provenance-tagged YAML files in configs/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sturgeon_sim2real import config  # noqa: E402

FILES = ["configs/species/atlantic_sturgeon.yaml", "configs/device/bluerov2_heavy.yaml",
         "configs/water/boston_harbor_august.yaml", "configs/water/mass_bay_october.yaml"]
HEAD = """# Parameter provenance

Every physical parameter is stored in `configs/` as `{value, kind, source}`. This file is generated from those YAML
files (`python scripts/gen_parameters_md.py`), so it cannot drift from what the simulator uses.

| kind | meaning |
|---|---|
| measured | reported from observations of real animals, water or hardware (cited) |
| configured | a choice for this simulation, inside a cited range where one exists |
| estimated | derived by us from cited values or general theory (method in the source column) |
| derived | computed at run time from other parameters (optics, density); see `clip_meta.json` |
| not_found | no source located; an explicit assumption, flagged in every validation report |
"""
TAIL = """## Derived at run time

| quantity | method |
|---|---|
| beam attenuation c(550) | Secchi relation z_SD = Gamma/(c + Kd), Gamma = 8.7 (Preisendorfer 1986; Tyler 1968 as commonly cited). Without a Secchi depth: Kd * z_SD = 1.44 (Holmes 1970) |
| per-channel c, Kd | pure-water absorption (Pope & Fry 1997, transcribed), CDOM a_g(440) exp(-0.014(lambda-440)), particle attenuation ~ lambda^-1 (Zaneveld & Pegau 2003) |
| black-target visibility | y = 4.8/c (Zaneveld & Pegau 2003; Davies-Colley 1988) |
| seawater density | TEOS-10 (`gsw`) from temperature, practical salinity and depth |
| ROV lamp vs daylight ratio | Lumen lights (4 x 1500 lm, 135 deg beam) attenuated by exp(-c x 1 m), ~250 lm per W PAR, vs NASA POWER surface shortwave x 0.45 (PAR fraction) x exp(-Kd z) |
| tailbeat frequency | f = St U / A with St = 0.3, A = 0.2 L (species file) |
"""


def main():
    out = [HEAD]
    for f in FILES:
        prov = {}
        config.unwrap(config.load_yaml(ROOT / f), prov, Path(f).stem)
        out += [f"## `{f}`", "", "| parameter | value | kind | source |", "|---|---|---|---|"]
        for k, v in prov.items():
            val = "" if v.get("value") is None else str(v["value"])
            val = val if len(val) <= 60 else val[:57] + "..."
            out.append(f"| {k.split('.', 1)[1]} | {val.replace('|', '/')} | {v['kind']} | "
                       f"{str(v.get('source', '')).replace('|', '/')} |")
        out.append("")
    out.append(TAIL)
    (ROOT / "docs" / "PARAMETERS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
