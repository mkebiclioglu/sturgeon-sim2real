"""In-pod client: POST one transfer request to the local vLLM-Omni server (no proxy timeouts). stdlib only.

    python3 cosmos_request.py request.json out.mp4
request.json = {"form": {...form fields...}}  (built by sturgeon_sim2real.cosmos.stage on the laptop)
"""
import json, sys, time, urllib.parse, urllib.request
req = json.load(open(sys.argv[1]))
body = urllib.parse.urlencode(req["form"]).encode()
r = urllib.request.Request("http://127.0.0.1:8000/v1/videos/sync", data=body,
                           headers={"Accept": "video/mp4", "Content-Type": "application/x-www-form-urlencoded"})
t0 = time.time()
try:
    with urllib.request.urlopen(r, timeout=3700) as resp:
        data = resp.read()
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read()[:3000].decode(errors="replace")); sys.exit(1)
if data[4:8] != b"ftyp":
    print("not an mp4:", data[:500]); sys.exit(1)
open(sys.argv[2], "wb").write(data)
print(f"wrote {sys.argv[2]} {len(data)/1e6:.1f} MB in {time.time()-t0:.0f} s")
