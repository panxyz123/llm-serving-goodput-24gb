# Activate one framework's venv and point the model cache at ENV_ROOT.
# Must be sourced, not executed:  source env/activate.sh sglang
ENV_ROOT="${ENV_ROOT:-/tmp/llm-serving}"
_fw="${1:-sglang}"
if [ ! -d "$ENV_ROOT/venv-$_fw" ]; then
  echo "No venv at $ENV_ROOT/venv-$_fw; run: bash env/setup.sh $_fw" >&2
  return 1 2>/dev/null || exit 1
fi
export HF_HOME="$ENV_ROOT/hf-cache"
# shellcheck disable=SC1090
source "$ENV_ROOT/venv-$_fw/bin/activate"
echo "active: $_fw ($(python --version)), HF_HOME=$HF_HOME"
unset _fw
