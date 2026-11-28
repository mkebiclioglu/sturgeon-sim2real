#!/usr/bin/env bash
# Installs Isaac Sim 5.1.0 (official pip wheels, Python 3.11) + OceanSim (pinned) on a stock Ubuntu 22.04 pod.
# Idempotent: a second call returns immediately.
set -euo pipefail
cd /work
echo "== CUDA preflight (some hosts expose a GPU that cannot initialise CUDA; fail fast instead of rendering on CPU)"
python3 -c "import ctypes,sys; r=ctypes.CDLL('libcuda.so.1').cuInit(0); print('cuInit', r); sys.exit(1 if r else 0)" || { echo "CUDA_BROKEN_HOST"; exit 3; }
if [ -f /work/.isaac_ready ]; then echo "isaac already set up"; exit 0; fi
export DEBIAN_FRONTEND=noninteractive
echo "== system packages"
apt-get update -qq
apt-get install -y -qq --no-install-recommends libglu1-mesa libxt6 libxrandr2 libxinerama1 libxcursor1 libxi6 \
  libsm6 libice6 libegl1 libgl1 libvulkan1 vulkan-tools libglib2.0-0 git ffmpeg >/dev/null
echo "== vulkan / egl ICDs (the NVIDIA container runtime injects the driver libs, not always the JSON manifests)"
mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
[ -f /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}' > /etc/vulkan/icd.d/nvidia_icd.json
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
ldconfig -p | grep -E "libGLX_nvidia|libEGL_nvidia|libnvidia-glcore" | head -5 || echo "WARNING: NVIDIA graphics libs not injected"
vulkaninfo --summary 2>&1 | grep -E "deviceName|driverVersion|apiVersion" | head -6 || true
echo "== python 3.11 venv + isaacsim 5.1.0"
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1
uv venv -q -p 3.11 --seed /work/isaac-venv
export UV_HTTP_TIMEOUT=600
timeout 1200 uv pip install -q -p /work/isaac-venv/bin/python "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com \
  --index-strategy unsafe-best-match
uv pip install -q -p /work/isaac-venv/bin/python pyyaml imageio imageio-ffmpeg opencv-python-headless==4.10.0.84
echo "== OceanSim (pinned commit)"
[ -d /work/OceanSim ] || git clone -q https://github.com/umfieldrobotics/OceanSim.git /work/OceanSim
git -C /work/OceanSim checkout -q "${OCEANSIM_COMMIT:-HEAD}"
git -C /work/OceanSim rev-parse HEAD > /work/oceansim_commit.txt
touch /work/.isaac_ready
echo "isaac setup done"
