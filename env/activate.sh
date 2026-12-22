# Activate one framework's venv and point the model cache at ENV_ROOT.
# Must be sourced, not executed:  source env/activate.sh sglang
ENV_ROOT="${ENV_ROOT:-/tmp/llm-serving}"
_fw="${1:-sglang}"
if [ ! -d "$ENV_ROOT/venv-$_fw" ]; then
  echo "No venv at $ENV_ROOT/venv-$_fw; run: bash env/setup.sh $_fw" >&2
  return 1 2>/dev/null || exit 1
fi
export HF_HOME="$ENV_ROOT/hf-cache"
# Prompt sets built by data/prepare_dataset.py.
export PROMPT_DATA_DIR="$ENV_ROOT/data"
# JIT build caches (FlashInfer, DeepGEMM) default to ~/.cache; keep them off
# the small home quota.
export XDG_CACHE_HOME="$ENV_ROOT/xdg-cache"
# shellcheck disable=SC1090
source "$ENV_ROOT/venv-$_fw/bin/activate"
# Use the venv's nvcc (installed by setup.sh) instead of the system CUDA.
_nvcc="$(find "$VIRTUAL_ENV" -path '*/bin/nvcc' -type f 2>/dev/null | head -n1)"
if [ -n "$_nvcc" ]; then
  export CUDA_HOME="$(dirname "$(dirname "$_nvcc")")"
  export PATH="$CUDA_HOME/bin:$PATH"
  echo "nvcc: $(nvcc --version | tail -n1)"
  # JIT kernels (FlashInfer) link with -lcudart -lcuda from $CUDA_HOME/lib64.
  # Pip wheels ship only libcudart.so.13 under lib/, and libcuda comes from
  # the host driver, so add the unversioned names the linker looks for.
  _cudart="$(find "$VIRTUAL_ENV" -name 'libcudart.so.1*' -type f 2>/dev/null | head -n1)"
  _libcuda="$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')"
  mkdir -p "$CUDA_HOME/lib64/stubs"
  [ -n "$_cudart" ] && ln -sf "$_cudart" "$CUDA_HOME/lib64/libcudart.so"
  [ -n "$_libcuda" ] && ln -sf "$_libcuda" "$CUDA_HOME/lib64/stubs/libcuda.so"
  [ -z "$_libcuda" ] && echo "WARNING: host libcuda.so.1 not found" >&2
  unset _cudart _libcuda
else
  echo "WARNING: no nvcc in venv; falling back to system CUDA" >&2
fi
unset _nvcc
echo "active: $_fw ($(python --version)), HF_HOME=$HF_HOME"
unset _fw
