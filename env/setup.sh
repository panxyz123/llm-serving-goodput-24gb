#!/usr/bin/env bash
# Create pinned, isolated environments for SGLang and vLLM.
# They pin different torch builds, so each framework gets its own venv.
#
# Usage: bash env/setup.sh [sglang|vllm|all]   (default: all)
#
# Venvs, the uv cache and the model cache live under ENV_ROOT, not in the
# repo: on DSMLP the home quota is too small for them, so they go on the
# pod-local disk and are rebuilt after a pod restart. Code and results stay
# in the repo. Override per machine, e.g. ENV_ROOT=/content/llm-serving on Colab.
set -euo pipefail

ENV_ROOT="${ENV_ROOT:-/tmp/llm-serving}"
export UV_CACHE_DIR="$ENV_ROOT/uv-cache"
# Cache and venvs share one filesystem, so uv can hardlink instead of copy.
export UV_LINK_MODE=hardlink
mkdir -p "$ENV_ROOT"

SGLANG_VERSION="0.5.23"
VLLM_VERSION="0.34.0"
PYTHON_VERSION="3.12"

TARGET="${1:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# --- preflight -------------------------------------------------------------
# SGLang wheels need glibc >= 2.34; fail early instead of mid-install.
GLIBC="$(ldd --version | head -n1 | grep -oE '[0-9]+\.[0-9]+$')"
echo "glibc: $GLIBC"
if [ "$(printf '%s\n2.34\n' "$GLIBC" | sort -V | head -n1)" != "2.34" ]; then
  echo "WARNING: glibc $GLIBC < 2.34; SGLang wheels may not install." >&2
fi

if ! command -v nvidia-smi >/dev/null; then
  echo "ERROR: nvidia-smi not found; no GPU visible." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# The pinned SGLang and vLLM releases ship CUDA 13 builds only (vLLM 0.34.0
# has no CUDA 12 wheel), and CUDA 13 needs driver >= 580. Older-driver pods
# would silently end up with a CPU torch, so stop here instead.
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)"
if [ "${DRIVER%%.*}" -lt 580 ]; then
  echo "ERROR: driver $DRIVER supports CUDA 12.x only; the pinned frameworks" \
       "need CUDA 13 (driver >= 580). Restart the pod to get another GPU." >&2
  exit 1
fi
df -h "$ENV_ROOT" | tail -n1

if ! command -v uv >/dev/null; then
  echo "Installing uv (user-local)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

make_env() {
  local name="$1" spec="$2"
  local venv="$ENV_ROOT/venv-$name"
  echo "=== $name: $spec -> $venv ==="
  uv venv --python "$PYTHON_VERSION" "$venv"
  # shellcheck disable=SC1091
  source "$venv/bin/activate"
  uv pip install --prerelease=allow "$spec" pyyaml requests aiohttp numpy datasets
  # The image's system CUDA can be too old (DSMLP ships 12.0; Blackwell sm_120
  # needs >= 12.8, DeepGEMM's JIT needs nvcc >= 12.9). Install an nvcc that
  # matches torch's CUDA into the venv; activate.sh points CUDA_HOME at it.
  local tcuda
  tcuda="$(python -c 'import torch; print(torch.version.cuda or "")')"
  case "$tcuda" in
    # nvvm and crt are separate wheels; other deps can pull newer ones
    # (seen: 13.5), whose PTX the 13.0 ptxas rejects. Pin all three together.
    13.*) uv pip install "nvidia-cuda-nvcc==${tcuda}.*" \
            "nvidia-nvvm==${tcuda}.*" "nvidia-cuda-crt==${tcuda}.*" ;;
    12.*) uv pip install "nvidia-cuda-nvcc-cu12==${tcuda}.*" ;;
    *)    echo "WARNING: torch CUDA '$tcuda' unrecognized; nvcc not installed" >&2 ;;
  esac
  if ! python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "ERROR: torch $(python -c 'import torch; print(torch.__version__)') cannot use the GPU" >&2
    exit 1
  fi
  python env/check_env.py --framework "$name"
  deactivate
}

case "$TARGET" in
  sglang) make_env sglang "sglang==$SGLANG_VERSION" ;;
  vllm)   make_env vllm   "vllm==$VLLM_VERSION" ;;
  all)    make_env sglang "sglang==$SGLANG_VERSION"
          make_env vllm   "vllm==$VLLM_VERSION" ;;
  *) echo "Usage: $0 [sglang|vllm|all]" >&2; exit 2 ;;
esac

echo "Done. Activate with: source env/activate.sh <sglang|vllm>"
