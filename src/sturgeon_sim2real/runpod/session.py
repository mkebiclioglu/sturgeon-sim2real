"""Laptop side of a pod: provision with a cost estimate, talk to pod_agent.py, always terminate.

    with PodSession(spec, est_minutes=30, max_minutes=60, yes=True) as pod:
        pod.put("job/config.json", data)
        pod.run("simulate", "bash script ...", timeout_min=40)
        pod.get("out/clip.tar", local_path)
    # the pod is terminated here, also on exceptions and Ctrl-C
"""
from __future__ import annotations

import base64
import json
import math
import secrets
import signal
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import client

AGENT = Path(__file__).with_name("pod_agent.py")


class PodSession:
    def __init__(self, spec: client.PodSpec, est_minutes: float, max_minutes: int | None = None,
                 idle_minutes: int = 12, yes: bool = False, extra_env: dict | None = None):
        self.spec, self.est, self.yes = spec, est_minutes, yes
        self.max_minutes = max_minutes or math.ceil(est_minutes * 1.6 + 10)
        self.idle = idle_minutes
        self.token = secrets.token_urlsafe(32)
        self.extra_env = extra_env or {}
        self.rec: dict | None = None

    # ------------------------------------------------------------------ lifecycle
    def estimate(self) -> client.Offer:
        offs = client.offers(self.spec)
        if not offs:
            raise SystemExit(f"No offer for {self.spec.gpus} on CUDA {self.spec.cuda} right now.")
        o = offs[0]
        acct = client.account()
        print(f"[{self.spec.name}] {o.gpu} ({o.cloud.lower()}, stock {o.stock}) ~${o.price_hr:.2f}/hr incl. disk\n"
              f"  estimate ~{self.est:.0f} min ~= ${self.est / 60 * o.price_hr:.2f}; hard cap {self.max_minutes} min"
              f" ~= ${self.max_minutes / 60 * o.price_hr:.2f}\n"
              f"  RunPod balance ${acct['clientBalance']:.2f}", flush=True)
        if self.max_minutes / 60 * o.price_hr > acct["clientBalance"]:
            raise SystemExit("Hard-cap cost exceeds the account balance; refusing to provision.")
        return o

    def __enter__(self):
        self.estimate()
        if not self.yes and input("Provision? [y/N] ").strip().lower() != "y":
            raise SystemExit("aborted")
        for sig in (signal.SIGTERM, signal.SIGHUP):  # behave like Ctrl-C so __exit__ terminates the pod
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        env = {"AGENT_TOKEN": self.token, "MAX_MINUTES": str(self.max_minutes), "IDLE_MINUTES": str(self.idle),
               "AGENT_B64": base64.b64encode(AGENT.read_bytes()).decode(), **self.extra_env}
        start = "bash -c 'mkdir -p /work; echo $AGENT_B64 | base64 -d > /agent.py; exec python3 /agent.py'"
        self.rec = client.deploy(self.spec, env, start)
        print(f"[{self.spec.name}] pod {self.rec['id']} on {self.rec['gpu']} ({self.rec['cloud'].lower()}) "
              f"${self.rec['cost_per_hr']:.2f}/hr", flush=True)
        self.wait_agent()
        return self

    def __exit__(self, *exc):
        if self.rec:
            client.terminate(self.rec["id"])
        return False

    # ------------------------------------------------------------------ HTTP
    @property
    def base(self) -> str:
        return f"https://{self.rec['id']}-8001.proxy.runpod.net"

    def _req(self, method, path, data=None, timeout=120, raw=False):
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "User-Agent": client.UA})
        with urllib.request.urlopen(req, timeout=timeout, context=client.SSL_CTX) as r:
            b = r.read()
        return b if raw else json.loads(b)

    def wait_agent(self, limit_min: float = 20):
        t0 = time.time()
        while time.time() - t0 < limit_min * 60:
            try:
                self._req("GET", "/status", timeout=20)
                print(f"[{self.spec.name}] agent up after {(time.time() - t0) / 60:.1f} min", flush=True)
                return
            except Exception:
                time.sleep(10)
        raise RuntimeError("pod agent never came up (image pull failed?)")

    def put(self, rel: str, data: bytes):
        q = urllib.parse.quote(rel)
        for attempt in range(4):
            try:
                return self._req("PUT", f"/file?path={q}", data=data, timeout=600)
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(5)

    def put_file(self, rel: str, local: Path):
        return self.put(rel, Path(local).read_bytes())

    def get(self, rel: str, local: Path):
        q = urllib.parse.quote(rel)
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                local.write_bytes(self._req("GET", f"/file?path={q}", timeout=1800, raw=True))
                return local
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(5)

    def run(self, name: str, script: str, timeout_min: float, poll_s: int = 20, echo_every_s: int = 60) -> dict:
        self._req("POST", f"/exec?name={name}", data=script.encode())
        t0, last, last_line = time.time(), 0.0, ""
        while True:
            time.sleep(poll_s)
            try:
                j = self._req("GET", f"/job?name={name}&tail=60", timeout=30)
            except (urllib.error.URLError, TimeoutError) as e:
                print(f"  poll error ({e}); retrying", flush=True)
                continue
            if j["state"] != "running":
                tail = "\n".join(j["log_tail"][-25:])
                print(f"[{self.spec.name}] job {name}: {j['state']} after {j['seconds']} s\n{tail}", flush=True)
                if j["state"] != "ok":
                    raise RuntimeError(f"job {name} failed (exit {j['code']})")
                return j
            if time.time() - last > echo_every_s:
                line = next((l for l in reversed(j["log_tail"]) if l.strip()), "")
                if line != last_line:
                    print(f"  [{(time.time() - t0) / 60:4.1f} min] {line[:180]}", flush=True)
                    last_line = line
                last = time.time()
            if time.time() - t0 > timeout_min * 60:
                raise RuntimeError(f"job {name} exceeded {timeout_min} min")

