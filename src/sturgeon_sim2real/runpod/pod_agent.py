"""Generic job agent that runs inside every pod this project starts (stdlib only, Python >= 3.8).

HTTP API on :8001, every request needs `Authorization: Bearer $AGENT_TOKEN` and counts as a heartbeat:
  GET  /status                     uptime, jobs, disk use
  PUT  /file?path=rel/path         upload bytes to /work/<path>
  GET  /file?path=rel/path         download /work/<path>
  POST /exec?name=job              body = bash script; runs detached in /work, log in /work/logs/<job>.log
  GET  /job?name=job&tail=80       state (running/ok/failed), exit code, log tail

Watchdog: the pod terminates itself (RunPod injects a pod-scoped RUNPOD_API_KEY and RUNPOD_POD_ID) when the
laptop has been silent for IDLE_MINUTES or when MAX_MINUTES have passed, so a crashed laptop or a lost network
connection can never leave a GPU running.
"""
import json
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN = os.environ["AGENT_TOKEN"]
MAX_S = float(os.environ.get("MAX_MINUTES", "60")) * 60
IDLE_S = float(os.environ.get("IDLE_MINUTES", "10")) * 60
WORK = Path(os.environ.get("WORK_DIR", "/work"))
T0 = time.time()
state = {"last_beat": T0, "terminating": False}
jobs = {}  # name -> {"proc": Popen, "start": t, "end": t, "code": int}


def log(msg):
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    with open(WORK / "logs" / "agent.log", "a") as f:
        f.write("[agent %7.0fs] %s\n" % (time.time() - T0, msg))


def self_terminate(reason):
    log("self-terminating: " + reason)
    state["terminating"] = True
    body = json.dumps({"query": 'mutation { podTerminate(input: {podId: "%s"}) }' % os.environ.get("RUNPOD_POD_ID")})
    for _ in range(40):
        try:
            req = urllib.request.Request("https://api.runpod.io/graphql", data=body.encode(), headers={
                "Authorization": "Bearer " + os.environ.get("RUNPOD_API_KEY", ""),
                "Content-Type": "application/json", "User-Agent": "s2r-pod-agent"})
            urllib.request.urlopen(req, timeout=30).read()
            return
        except Exception as e:
            log("terminate failed: %r" % e)
            time.sleep(30)


def watchdog():
    while not state["terminating"]:
        now = time.time()
        if now - T0 > MAX_S:
            self_terminate("hard limit %.0f min" % (MAX_S / 60))
        elif now - state["last_beat"] > IDLE_S:
            self_terminate("no heartbeat for %.0f min" % (IDLE_S / 60))
        time.sleep(15)


def safe_path(rel):
    p = (WORK / rel).resolve()
    if not str(p).startswith(str(WORK.resolve())):
        raise ValueError("path escapes work dir")
    return p


def job_info(name, tail=40):
    j = jobs.get(name)
    if not j:
        return {"name": name, "state": "unknown"}
    code = j["proc"].poll()
    if code is not None and j.get("end") is None:
        j["end"] = time.time()
    lines = []
    lp = WORK / "logs" / (name + ".log")
    if lp.exists():
        lines = lp.read_text(errors="replace").splitlines()[-tail:]
    st = "running" if code is None else ("ok" if code == 0 else "failed")
    return {"name": name, "state": st, "code": code, "seconds": round((j.get("end") or time.time()) - j["start"]),
            "log_tail": lines}


class H(BaseHTTPRequestHandler):
    def _auth(self):
        if self.headers.get("Authorization") != "Bearer " + TOKEN:
            self.send_response(401)
            self.end_headers()
            return False
        state["last_beat"] = time.time()
        return True

    def _q(self):
        u = urllib.parse.urlparse(self.path)
        return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length", "0"))
        out = bytearray()
        while len(out) < n:
            chunk = self.rfile.read(min(1 << 20, n - len(out)))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def do_GET(self):
        if not self._auth():
            return
        path, q = self._q()
        try:
            if path == "/status":
                du = subprocess.run(["df", "-BG", str(WORK)], capture_output=True, text=True).stdout.splitlines()
                return self._json({"uptime_s": round(time.time() - T0), "jobs": {n: job_info(n, 0)["state"] for n in jobs},
                                   "df": du[-1] if du else ""})
            if path == "/job":
                return self._json(job_info(q["name"], int(q.get("tail", 40))))
            if path == "/file":
                p = safe_path(q["path"])
                if not p.is_file():
                    return self._json({"error": "not found"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(p.stat().st_size))
                self.end_headers()
                with open(p, "rb") as f:
                    while True:
                        b = f.read(1 << 20)
                        if not b:
                            break
                        self.wfile.write(b)
                return
            self._json({"error": "unknown path"}, 404)
        except Exception as e:
            self._json({"error": repr(e)}, 500)

    def do_PUT(self):
        if not self._auth():
            return
        path, q = self._q()
        try:
            p = safe_path(q["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self._body())
            self._json({"ok": True, "bytes": p.stat().st_size})
        except Exception as e:
            self._json({"error": repr(e)}, 500)

    def do_POST(self):
        if not self._auth():
            return
        path, q = self._q()
        try:
            if path == "/exec":
                name = q["name"]
                if name in jobs and jobs[name]["proc"].poll() is None:
                    return self._json({"error": "job running"}, 409)
                script = safe_path("jobs/%s.sh" % name)
                script.parent.mkdir(parents=True, exist_ok=True)
                script.write_bytes(self._body())
                (WORK / "logs").mkdir(parents=True, exist_ok=True)
                lf = open(WORK / "logs" / (name + ".log"), "w")
                proc = subprocess.Popen(["bash", str(script)], cwd=str(WORK), stdout=lf, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                jobs[name] = {"proc": proc, "start": time.time(), "end": None}
                log("started job %s (pid %d)" % (name, proc.pid))
                return self._json({"ok": True})
            self._json({"error": "unknown path"}, 404)
        except Exception as e:
            self._json({"error": repr(e)}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    log("boot max=%.0fmin idle=%.0fmin" % (MAX_S / 60, IDLE_S / 60))
    threading.Thread(target=watchdog, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8001), H).serve_forever()
