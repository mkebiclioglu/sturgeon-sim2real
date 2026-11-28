"""Pipeline stages. Each GPU stage provisions its own pod, runs, downloads results and always terminates the pod.

  simulate : Isaac Sim + OceanSim optics on an RTX GPU   -> outputs/<exp>/<clip>/ (frames, MP4s, telemetry, COCO)
  enhance  : Cosmos3 transfer (vLLM-Omni) + validation models on a >=80 GB GPU -> enhanced MP4 + model predictions
  validate : four-layer validation, local CPU          -> outputs/<exp>/validation_report.{json,md}
"""
from __future__ import annotations

import io
import json
import shutil
import tarfile
import time
from pathlib import Path

from . import jobs as jobs_mod
from .runpod import client
from .runpod.session import PodSession

ROOT = Path(__file__).resolve().parents[2]
POD_SCRIPTS = ROOT / "pod_scripts"

# Isaac Sim 5.1 needs an RT-core GPU (no A100/H100) and crashed on driver 595 in our tests; 570-580 works.
SIM_SPEC = client.PodSpec(
    name="s2r-sim", image="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
    gpus=["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA RTX 6000 Ada Generation",
          "NVIDIA L40S", "NVIDIA GeForce RTX 5090", "NVIDIA RTX A5000", "NVIDIA RTX A4500", "NVIDIA GeForce RTX 3090",
          "NVIDIA GeForce RTX 5080", "NVIDIA RTX 4000 Ada Generation", "NVIDIA L4"],
    disk_gb=80, cuda=["12.8", "12.9", "13.0"], min_ram_gb=24, min_vcpu=4)
SIM_ENV = {"NVIDIA_DRIVER_CAPABILITIES": "all"}


def src_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(ROOT / "src" / "sturgeon_sim2real", arcname="sturgeon_sim2real",
               filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return buf.getvalue()


def out_dir(exp_name: str) -> Path:
    return ROOT / "outputs" / exp_name


def sim_estimate_minutes(n_clips: int, frames: int) -> float:
    # setup ~3 min (pip wheels cached by uv on the host image layer: no), ~1.5 min app start + ~0.9 s/frame
    return 4.0 + n_clips * (1.5 + frames * 0.9 / 60) + 2.0


def run_sim_on(pod: PodSession, jobs: list[dict], dest: Path, frames_override: int | None = None):
    pod.put("src.tar.gz", src_tarball())
    pod.put_file("isaac_setup.sh", POD_SCRIPTS / "isaac_setup.sh")
    for j in jobs:
        if frames_override:
            j["render"]["frames"] = frames_override
        pod.put(f"jobs/{j['clip_name']}.json", json.dumps(j).encode())
    pod.run("setup", "set -e\nmkdir -p /work/src && tar xzf /work/src.tar.gz -C /work/src\nbash /work/isaac_setup.sh\n",
            timeout_min=25)
    for j in jobs:
        c = j["clip_name"]
        script = (f"export OMNI_KIT_ACCEPT_EULA=YES\nmkdir -p /work/out/{c}\n"
                  f"/work/isaac-venv/bin/python /work/src/sturgeon_sim2real/sim/isaac_run.py --job /work/jobs/{c}.json "
                  f"--out /work/out/{c} > /work/out/{c}/sim_full.log 2>&1\nrc=$?\n"
                  f"grep -E '^\\[sim|Traceback|Error:|Exception|File \"' /work/out/{c}/sim_full.log | tail -60\n"
                  f"[ $rc -eq 0 ] && test -f /work/out/{c}/clip_meta.json || exit 1\n"
                  f"cd /work/out && tar czf /work/{c}.tar.gz {c}\n")
        pod.run(f"sim_{c}", script, timeout_min=30)
        local = dest / f"{c}.tar.gz"
        pod.get(f"{c}.tar.gz", local)
        with tarfile.open(local) as tf:
            tf.extractall(dest, filter="data")
        local.unlink()
        print(f"  -> {dest / c}", flush=True)


def simulate(exp_path: str, yes: bool = False, frames_override: int | None = None, only: list[str] | None = None,
             dest: Path | None = None):
    js = jobs_mod.build_jobs(exp_path)
    if only:
        js = [j for j in js if j["clip_name"] in only]
    for j in js:
        print(" ", jobs_mod.describe(j))
    dest = Path(dest) if dest else out_dir(js[0]["experiment"])
    dest.mkdir(parents=True, exist_ok=True)
    frames = frames_override or js[0]["render"]["frames"]
    est = sim_estimate_minutes(len(js), frames)
    for attempt in (1, 2):  # some community hosts have a broken GPU or slow network: retry once on a new pod
        try:
            with PodSession(SIM_SPEC, est_minutes=est, yes=yes or attempt > 1, extra_env=SIM_ENV) as pod:
                t0 = time.time()
                run_sim_on(pod, js, dest, frames_override)
                print(f"simulation stage done in {(time.time() - t0) / 60:.1f} min", flush=True)
            return dest
        except RuntimeError as e:
            if attempt == 2 or "job setup " not in str(e):
                raise
            print(f"setup failed on this host ({e}); retrying on a new pod", flush=True)


# ====================================================================== enhance (Cosmos3 transfer)
# vllm/vllm-omni:cosmos3 is CUDA 13 -> host driver must support 13.x. Cosmos3-Nano transfer is only documented on
# >= 72 GB GPUs; H100 is ~2-3x faster than A100 for this, so it is cheaper per clip despite the hourly price.
COSMOS_SPEC = client.PodSpec(
    name="s2r-cosmos", image="vllm/vllm-omni:cosmos3",
    gpus=["NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB PCIe",
          "NVIDIA RTX PRO 6000 Blackwell Server Edition"],
    disk_gb=150, cuda=["13.0", "13.1", "13.2"], min_ram_gb=64, min_vcpu=8, clouds=("COMMUNITY", "SECURE"))
NEG_PROMPT_URL = ("https://raw.githubusercontent.com/NVIDIA/cosmos-framework/a3fb34690e157972a9d04244c11b16022c9d6479/"
                  ".agents/skills/cosmos3-inference-transfer/assets/negative_prompt.json")
CLIP_INPUTS = ("cosmos_control_depth.mp4", "cosmos_control_seg.mp4", "cosmos_control_edge.mp4",
               "cosmos_control_blur.mp4", "cosmos_input_vision.mp4", "gt_cosmos_res.npz")


def variants(job: dict) -> list[dict]:
    """Cosmos control variants to run, e.g. [{"name": "dse", "controls": ["depth", "seg", "edge"]}]."""
    cz = job["cosmos"]
    return cz.get("variants") or [{"name": "default", "controls": cz["controls"]}]


def cosmos_form(job: dict, prompt: dict, clip_dir_pod: str, controls: list[str] | None = None) -> dict:
    cz = job["cosmos"]
    hints = {}
    for c in controls or cz["controls"]:
        hints[c] = {"control_path": f"{clip_dir_pod}/cosmos_control_{c}.mp4"}
    extra = {"use_resolution_template": False, "use_duration_template": False, "guardrails": False, **hints,
             "resolution": cz["resolution"], "control_guidance": cz["control_guidance"],
             "num_video_frames_per_chunk": job["render"]["frames"], "num_conditional_frames": 1,
             "num_first_chunk_conditional_frames": 0, "share_vision_temporal_positions": True,
             "max_frames": job["render"]["frames"]}
    return {"prompt": json.dumps(prompt, separators=(",", ":")), "negative_prompt": "@NEG@",
            "size": f"{cz['width']}x{cz['height']}", "num_frames": str(job["render"]["frames"]),
            "fps": str(job["render"]["fps"]), "num_inference_steps": str(cz["steps"]),
            "guidance_scale": str(cz["guidance"]), "flow_shift": "10.0", "seed": str(cz["seed"]),
            "extra_params": json.dumps(extra, separators=(",", ":"))}


def enhance_estimate_minutes(n_clips: int, frames: int, steps: int) -> float:
    # image pull + 35 GB download + server init ~5 min; measured 222 s per 480p/121-frame/35-step 3-control clip on
    # one H100 (2026-11-28); validation models ~3 min per video.
    return 6 + n_clips * (4.0 * frames / 121 * steps / 35 + 3) + 5


def run_enhance_on(pod: PodSession, js: list[dict], dest: Path, skip_validation: bool = False,
                   only_variants: list[str] | None = None):
    from .cosmos import controls as ctl
    from .cosmos import prompt as prompt_mod
    pod.put("src.tar.gz", src_tarball())
    for f in ("cosmos_serve.sh", "cosmos_request.py"):
        pod.put_file(f, POD_SCRIPTS / f)
    todo = []  # (job, variant)
    for j in js:
        c = j["clip_name"]
        if not (dest / c / "cosmos_control_blur.mp4").exists():
            ctl.make_blur_control(dest / c / "cosmos_input_vision.mp4", dest / c / "cosmos_control_blur.mp4",
                                  j["render"]["fps"])
        for f in CLIP_INPUTS:
            pod.put_file(f"in/{c}/{f}", dest / c / f)
        p = prompt_mod.build(j)
        (dest / c / "cosmos_prompt.json").write_text(json.dumps(p, indent=1))
        for v in variants(j):
            if only_variants and v["name"] not in only_variants:
                continue
            form = cosmos_form(j, p, f"/work/in/{c}", v["controls"])
            pod.put(f"in/{c}/request_{v['name']}.json", json.dumps({"form": form}).encode())
            todo.append((j, v))
    pod.run("serve", f"set -e\nmkdir -p /work/logs /work/src && tar xzf /work/src.tar.gz -C /work/src\n"
                     f"curl -sfL {NEG_PROMPT_URL} -o /work/negative_prompt.json\n"
                     f"COSMOS_MODEL={js[0]['cosmos']['model']} bash /work/cosmos_serve.sh\n", timeout_min=45)
    for j, v in todo:
        c, vn = j["clip_name"], v["name"]
        script = (f"set -e\ncd /work/in/{c}\npython3 - <<'PY'\nimport json\nr=json.load(open('request_{vn}.json'))\n"
                  f"r['form']['negative_prompt']=json.dumps(json.load(open('/work/negative_prompt.json')),"
                  f"separators=(',',':'))\njson.dump(r,open('request_full_{vn}.json','w'))\nPY\n"
                  f"python3 /work/cosmos_request.py request_full_{vn}.json /work/in/{c}/cosmos_enhanced_{vn}.mp4\n")
        t0 = time.time()
        pod.run(f"gen_{c}_{vn}", script, timeout_min=60, poll_s=30, echo_every_s=180)
        pod.get(f"in/{c}/cosmos_enhanced_{vn}.mp4", dest / c / f"cosmos_enhanced_{vn}.mp4")
        (dest / c / f"cosmos_run_{vn}.json").write_text(json.dumps({
            "variant": v, "model": j["cosmos"]["model"], "image": COSMOS_SPEC.image, "gpu": pod.rec["gpu"],
            "generation_seconds": round(time.time() - t0), "form": {k: val for k, val in cosmos_form(
                j, {}, f"/work/in/{c}", v["controls"]).items() if k not in ("prompt", "negative_prompt")},
            "negative_prompt_url": NEG_PROMPT_URL}, indent=1))
    pod.get("logs/vllm.log", dest / "cosmos_vllm.log")
    if skip_validation:
        return
    # free the GPU, then run the independent measurement models on original and enhanced footage
    vs = ("set -e\nkill $(cat /work/vllm.pid) 2>/dev/null || true; sleep 5\n"
          "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1\n"
          "uv venv -q -p 3.12 /work/val-venv\n"
          "uv pip install -q -p /work/val-venv/bin/python torch torchvision transformers==5.24.1 accelerate "
          "pillow imageio imageio-ffmpeg numpy --torch-backend=cu130\n"
          "cd /work/src\n")
    runs = []
    for j in js:
        c = j["clip_name"]
        if not (dest / c / "preds_sim.npz").exists():
            runs.append((c, "cosmos_input_vision.mp4", "preds_sim.npz"))
    runs += [(j["clip_name"], f"cosmos_enhanced_{v['name']}.mp4", f"preds_enh_{v['name']}.npz") for j, v in todo]
    for c, src_name, out_name in runs:
        vs += (f"/work/val-venv/bin/python -m sturgeon_sim2real.validate.models_infer --video /work/in/{c}/{src_name}"
               f" --gt /work/in/{c}/gt_cosmos_res.npz --out /work/in/{c}/{out_name}\n")
    pod.run("validation_models", vs, timeout_min=40)
    for c, _, out_name in runs:
        pod.get(f"in/{c}/{out_name}", dest / c / out_name)


def enhance(exp_path: str, yes: bool = False, only: list[str] | None = None, skip_validation: bool = False,
            only_variants: list[str] | None = None):
    js = jobs_mod.build_jobs(exp_path)
    if only:
        js = [j for j in js if j["clip_name"] in only]
    dest = out_dir(js[0]["experiment"])
    missing = [j["clip_name"] for j in js if not (dest / j["clip_name"] / "cosmos_control_depth.mp4").exists()]
    if missing:
        raise SystemExit(f"run `simulate` first; missing simulator outputs for {missing}")
    nv = len([v for v in variants(js[0]) if not only_variants or v["name"] in only_variants])
    est = enhance_estimate_minutes(len(js) * nv, js[0]["render"]["frames"], js[0]["cosmos"]["steps"])
    with PodSession(COSMOS_SPEC, est_minutes=est, yes=yes, idle_minutes=15) as pod:
        run_enhance_on(pod, js, dest, skip_validation, only_variants)
    return dest


# ====================================================================== measure (instrument models only)
MEASURE_SPEC = client.PodSpec(
    name="s2r-measure", image="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
    gpus=["NVIDIA GeForce RTX 4090", "NVIDIA RTX A5000", "NVIDIA RTX A4500", "NVIDIA GeForce RTX 3090",
          "NVIDIA RTX A6000", "NVIDIA L4", "NVIDIA GeForce RTX 5090", "NVIDIA L40S"],
    disk_gb=40, cuda=["12.4", "12.6", "12.8", "12.9", "13.0", "13.1", "13.2"], min_ram_gb=24, min_vcpu=4)


def missing_measurements(dest: Path) -> list[tuple[str, str, str]]:
    todo = []
    for clip in sorted(p for p in dest.iterdir() if (p / "gt_cosmos_res.npz").exists()):
        if not (clip / "preds_sim.npz").exists():
            todo.append((clip.name, "cosmos_input_vision.mp4", "preds_sim.npz"))
        for v in sorted(clip.glob("cosmos_enhanced_*.mp4")):
            out = f"preds_enh_{v.stem[len('cosmos_enhanced_'):]}.npz"
            if not (clip / out).exists():
                todo.append((clip.name, v.name, out))
    return todo


def measure(exp_path: str, yes: bool = False):
    """Run SAM2 / Grounding DINO / Depth Anything / CLIP on every video that has no predictions yet."""
    js = jobs_mod.build_jobs(exp_path)
    dest = out_dir(js[0]["experiment"])
    todo = missing_measurements(dest)
    if not todo:
        print("all videos already measured")
        return dest
    with PodSession(MEASURE_SPEC, est_minutes=6 + 1.5 * len(todo), yes=yes) as pod:
        pod.put("src.tar.gz", src_tarball())
        for c, video, _ in todo:
            pod.put_file(f"in/{c}/{video}", dest / c / video)
            pod.put_file(f"in/{c}/gt_cosmos_res.npz", dest / c / "gt_cosmos_res.npz")
        vs = ("set -e\nmkdir -p /work/src && tar xzf /work/src.tar.gz -C /work/src\n"
              "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1\n"
              "uv venv -q -p 3.12 /work/val-venv\n"
              "uv pip install -q -p /work/val-venv/bin/python torch torchvision transformers==5.24.1 accelerate "
              "pillow imageio imageio-ffmpeg numpy --torch-backend=cu126\ncd /work/src\n")
        for c, video, out in todo:
            vs += (f"/work/val-venv/bin/python -m sturgeon_sim2real.validate.models_infer --video /work/in/{c}/{video}"
                   f" --gt /work/in/{c}/gt_cosmos_res.npz --out /work/in/{c}/{out}\n")
        pod.run("measure", vs, timeout_min=40)
        for c, _, out in todo:
            pod.get(f"in/{c}/{out}", dest / c / out)
    return dest
