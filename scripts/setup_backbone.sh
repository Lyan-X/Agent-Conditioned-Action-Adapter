#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
base_python="${PYTHON_BIN:-python3}"
env_dir="$root/.venv"
mkdir -p "$root/.tmp" "$root/outputs/environment"
export TMPDIR="$root/.tmp"
export PIP_DISABLE_PIP_VERSION_CHECK=1
if [[ ! -x "$env_dir/bin/python" ]]; then
  "$base_python" -m venv "$env_dir"
fi
"$env_dir/bin/python" -m pip install --no-cache-dir \
  'torch==2.7.1' 'torchvision==0.22.1' 'transformers==5.5.2' \
  'accelerate==1.10.1' 'pillow==11.3.0' 'numpy==1.26.4'
"$env_dir/bin/python" -m pip freeze > "$root/outputs/environment/pip-freeze.txt"
"$env_dir/bin/python" -c 'import torch,transformers; print("torch",torch.__version__,"cuda",torch.version.cuda,"transformers",transformers.__version__)'
