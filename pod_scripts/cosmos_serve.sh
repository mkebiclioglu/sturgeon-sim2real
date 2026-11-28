#!/usr/bin/env bash
# Runs inside vllm/vllm-omni:cosmos3. Downloads the model and starts the vLLM-Omni server (guardrails off: the
# OpenMDW-1.1 license of Cosmos3 permits it, and the face-blur guardrail would alter frames).
set -euo pipefail
MODEL=${COSMOS_MODEL:-nvidia/Cosmos3-Nano}
python3 - <<PY
import time; t=time.time()
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL", ignore_patterns=["assets/*", "images/*", "*.md"], max_workers=16)
print("downloaded", p, f"{time.time()-t:.0f}s", flush=True)
PY
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
nohup vllm serve "$MODEL" --omni --model-class-name Cosmos3OmniDiffusersPipeline --allowed-local-media-path / \
  --host 127.0.0.1 --port 8000 --init-timeout 1800 --no-guardrails > /work/logs/vllm.log 2>&1 &
echo $! > /work/vllm.pid
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then echo "server ready after $((i*10)) s"; exit 0; fi
  if ! kill -0 "$(cat /work/vllm.pid)" 2>/dev/null; then echo "server died"; tail -50 /work/logs/vllm.log; exit 1; fi
  sleep 10
done
echo "server not ready"; tail -50 /work/logs/vllm.log; exit 1
