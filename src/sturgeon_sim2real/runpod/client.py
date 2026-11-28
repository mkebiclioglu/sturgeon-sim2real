"""Minimal RunPod client (stdlib only): key handling, price lookup, cost estimate, deploy, terminate.

Safety rules this module enforces:
- The API key is read from RUNPOD_API_KEY or a key file (default ~/Desktop/runpod_api_key.txt). It is never
  printed, logged or written anywhere; pods receive no copy of it (RunPod injects a pod-scoped key itself).
- Every pod this tool creates is recorded in .runs/pods.json. `terminate_all_recorded()` only ever touches those
  exact IDs, so pods started elsewhere on the same account are never affected.
"""
from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GQL = "https://api.runpod.io/graphql"
UA = "sturgeon-sim2real/0.1"  # RunPod's proxy rejects urllib's default User-Agent
DISK_COST_PER_GB_HR = 0.10 / 730  # container disk while running, $/GB/month -> $/GB/hr
try:  # python.org builds ship without a CA bundle; certifi fixes that when installed
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()
LEDGER = Path(os.environ.get("S2R_STATE_DIR", ".runs")) / "pods.json"


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    path = Path(os.environ.get("RUNPOD_API_KEY_FILE", "~/Desktop/runpod_api_key.txt")).expanduser()
    if not path.exists():
        raise SystemExit(f"No RunPod key: set RUNPOD_API_KEY or RUNPOD_API_KEY_FILE (looked for {path})")
    return path.read_text().strip()


def gql(query: str, variables: dict | None = None, retries: int = 3) -> dict:
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(GQL, data=body, headers={
            "Content-Type": "application/json", "User-Agent": UA, "Authorization": f"Bearer {api_key()}"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=60, context=SSL_CTX))
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(5)
            continue
        if d.get("errors"):
            raise RuntimeError(d["errors"][0].get("message"))
        return d["data"]
    raise RuntimeError("unreachable")


def account() -> dict:
    return gql("{ myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]


def gpu_offer(gpu: str, count: int, secure: bool, cuda: list[str]) -> tuple[float | None, str | None]:
    q = ("query($id: String, $s: Boolean, $c: [String]) { gpuTypes(input: {id: $id}) {"
         f" lowestPrice(input: {{gpuCount: {int(count)}, secureCloud: $s, allowedCudaVersions: $c}})"
         " { uninterruptablePrice stockStatus } } }")
    types = gql(q, {"id": gpu, "s": secure, "c": cuda})["gpuTypes"]
    lp = (types[0]["lowestPrice"] if types else None) or {}
    return lp.get("uninterruptablePrice"), lp.get("stockStatus")


@dataclass
class PodSpec:
    """What a stage needs from RunPod. `gpus` is an ordered preference list (cheapest suitable first)."""
    name: str
    image: str
    gpus: list[str]
    disk_gb: int
    cuda: list[str]
    count: int = 1
    min_ram_gb: int = 32
    min_vcpu: int = 8
    ports: str = "8001/http"
    clouds: tuple[str, ...] = ("COMMUNITY", "SECURE")


@dataclass
class Offer:
    gpu: str
    cloud: str
    price_hr: float  # GPU + disk
    stock: str | None


def offers(spec: PodSpec) -> list[Offer]:
    out = []
    for gpu in spec.gpus:
        for cloud in spec.clouds:
            price, stock = gpu_offer(gpu, spec.count, cloud == "SECURE", spec.cuda)
            if price:
                out.append(Offer(gpu, cloud, price * 1.0 + spec.disk_gb * DISK_COST_PER_GB_HR, stock))
    return out


def _ledger() -> dict:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def _save_ledger(d: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(d, indent=1))
    LEDGER.chmod(0o600)


def deploy(spec: PodSpec, env: dict[str, str], start_cmd: str, attempts: int = 3) -> dict:
    """Create one on-demand pod using the first available offer. Records the pod ID before returning."""
    last_err = ""
    for _ in range(attempts):
        for o in offers(spec):
            inp = {"cloudType": o.cloud, "gpuCount": spec.count, "gpuTypeId": o.gpu, "name": spec.name,
                   "imageName": spec.image, "containerDiskInGb": spec.disk_gb, "volumeInGb": 0,
                   "minMemoryInGb": spec.min_ram_gb, "minVcpuCount": spec.min_vcpu,
                   "allowedCudaVersions": spec.cuda, "ports": spec.ports, "dockerArgs": start_cmd,
                   "env": [{"key": k, "value": v} for k, v in env.items()]}
            try:
                p = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input)"
                        " { id costPerHr machine { gpuDisplayName } } }", {"input": inp})["podFindAndDeployOnDemand"]
            except RuntimeError as e:
                last_err = f"{o.gpu} ({o.cloud.lower()}): {e}"
                print(f"  {last_err}", flush=True)
                continue
            rec = {"id": p["id"], "name": spec.name, "gpu": o.gpu, "cloud": o.cloud,
                   "cost_per_hr": float(p["costPerHr"]), "created": time.time()}
            led = _ledger()
            led[p["id"]] = rec
            _save_ledger(led)
            return rec
        time.sleep(20)
    raise RuntimeError(f"no GPU offer could be deployed for {spec.name} ({last_err})")


def terminate(pod_id: str) -> bool:
    for _ in range(6):
        try:
            gql(f'mutation {{ podTerminate(input: {{podId: "{pod_id}"}}) }}')
            break
        except Exception as e:  # keep trying: a lingering pod costs money
            if "not found" in str(e).lower():
                break
            print(f"  terminate {pod_id} failed ({e}); retrying", flush=True)
            time.sleep(10)
    else:
        return False
    led = _ledger()
    rec = led.pop(pod_id, None)
    _save_ledger(led)
    if rec:
        mins = (time.time() - rec["created"]) / 60
        cost = mins / 60 * rec["cost_per_hr"]
        hist = Path(LEDGER.parent / "cost_log.jsonl")
        with hist.open("a") as f:
            f.write(json.dumps({**rec, "minutes": round(mins, 1), "cost_usd": round(cost, 3),
                                "terminated": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        print(f"  pod {pod_id} terminated after {mins:.1f} min (~${cost:.2f})", flush=True)
    return True


def terminate_all_recorded() -> None:
    """Terminate every pod in this project's ledger (and only those)."""
    led = _ledger()
    if not led:
        print("No pods recorded by this project.")
        return
    live = {p["id"] for p in account()["pods"]}
    for pid in list(led):
        if pid not in live:
            print(f"  {pid} already gone")
            led.pop(pid)
            _save_ledger(led)
            continue
        terminate(pid)
