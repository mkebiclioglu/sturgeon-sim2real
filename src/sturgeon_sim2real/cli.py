"""s2r: synthetic Atlantic sturgeon observation pipeline.

  s2r plan      configs/experiments/poc_small.yaml          resolve parameters, print scene summary + cost estimate
  s2r simulate  configs/experiments/poc_small.yaml [-y]     Isaac Sim on RunPod -> outputs/<exp>/<clip>/
  s2r enhance   configs/experiments/poc_small.yaml [-y]     Cosmos3 transfer + measurement models on RunPod
  s2r recompose configs/experiments/poc_small.yaml          re-apply the measured water optics to Cosmos output (CPU)
  s2r measure   configs/experiments/poc_small.yaml [-y]     instrument models for videos without predictions (RTX pod)
  s2r validate  configs/experiments/poc_small.yaml          four-layer validation report (local)
  s2r run       configs/experiments/poc_small.yaml [-y]     simulate + enhance + recompose + measure + validate
  s2r blind-study configs/experiments/poc_small.yaml        static page for the blind human A/B test
  s2r pods                                                   list pods this project recorded; `--down` terminates them
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="s2r", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "simulate", "enhance", "recompose", "measure", "validate", "run", "blind-study",
                                        "pods"])
    ap.add_argument("experiment", nargs="?", default="configs/experiments/poc_small.yaml")
    ap.add_argument("-y", "--yes", action="store_true", help="provision without the confirmation prompt")
    ap.add_argument("--only", help="comma-separated clip names")
    ap.add_argument("--frames", type=int, help="override frame count (quick tests)")
    ap.add_argument("--skip-validation-models", action="store_true")
    ap.add_argument("--variants", help="with `enhance`: comma-separated Cosmos control variants to run")
    ap.add_argument("--out", help="with `simulate`: write clips here instead of outputs/<experiment>")
    ap.add_argument("--down", action="store_true", help="with `pods`: terminate every pod in this project's ledger")
    a = ap.parse_args(argv)
    only = a.only.split(",") if a.only else None

    from . import jobs, pipeline
    if a.command == "pods":
        from .runpod import client
        led = client._ledger()
        print(json.dumps(led, indent=1) if led else "No pods recorded by this project.")
        if a.down:
            client.terminate_all_recorded()
        return
    if a.command == "plan":
        js = jobs.build_jobs(a.experiment)
        for j in js:
            print(jobs.describe(j))
        f, n = js[0]["render"]["frames"], len(js)
        from .runpod import client
        for spec, est in ((pipeline.SIM_SPEC, pipeline.sim_estimate_minutes(n, f)),
                          (pipeline.COSMOS_SPEC, pipeline.enhance_estimate_minutes(n, f, js[0]["cosmos"]["steps"]))):
            offs = client.offers(spec)
            if offs:
                o = offs[0]
                print(f"{spec.name}: {o.gpu} ({o.cloud.lower()}) ${o.price_hr:.2f}/hr x ~{est:.0f} min = ~${est / 60 * o.price_hr:.2f}")
            else:
                print(f"{spec.name}: no GPU offer right now for {spec.gpus}")
        return
    if a.command in ("simulate", "run"):
        pipeline.simulate(a.experiment, yes=a.yes, frames_override=a.frames, only=only, dest=a.out)
    if a.command in ("enhance", "run"):
        pipeline.enhance(a.experiment, yes=a.yes, only=only, skip_validation=a.skip_validation_models,
                         only_variants=a.variants.split(",") if a.variants else None)
    if a.command in ("recompose", "run"):
        from .cosmos import recompose
        js = jobs.build_jobs(a.experiment)
        for clip in sorted(p for p in pipeline.out_dir(js[0]["experiment"]).iterdir() if (p / "cosmos_enhanced_dse.mp4").exists()):
            print(recompose.recompose(clip))
    if a.command in ("measure", "run"):
        pipeline.measure(a.experiment, yes=a.yes)
    if a.command in ("validate", "run"):
        from .validate import metrics
        js = jobs.build_jobs(a.experiment)
        rep = metrics.validate(pipeline.out_dir(js[0]["experiment"]), Path(a.experiment).resolve())
        summary = {c: {layer: {s: sum(1 for r in rows if r["status"] == s) for s in ("PASS", "FAIL", "PENDING")}
                       for layer, rows in L.items()} for c, L in rep["clips"].items()}
        print(json.dumps(summary, indent=1))
        print(f"report: {pipeline.out_dir(js[0]['experiment']) / 'validation_report.md'}")
    if a.command == "blind-study":
        from .validate import blind_study
        js = jobs.build_jobs(a.experiment)
        print(blind_study.build(pipeline.out_dir(js[0]["experiment"])))


if __name__ == "__main__":
    sys.exit(main())
