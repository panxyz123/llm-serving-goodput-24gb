#!/usr/bin/env bash
# Create pinned, isolated environments for SGLang and vLLM.
# They pin different torch builds, so each framework gets its own venv.
#
# Usage: bash env/setup.sh [sglang|vllm|all]   (default: all)
set -euo pipefail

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

if ! command -v uv >/dev/null; then
  echo "Installing uv (user-local)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

make_env() {
  local name="$1" spec="$2"
  local venv=".venv-$name"
  echo "=== $name: $spec -> $venv ==="
  uv venv --python "$PYTHON_VERSION" "$venv"
  # shellcheck disable=SC1091
  source "$venv/bin/activate"
  uv pip install --prerelease=allow "$spec" pyyaml requests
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
