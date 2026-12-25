#!/bin/bash
# Recreate box 1's training environment on box 2: /opt/jitenv = uv CPython 3.13.18 + requirements/jitenv_box1.txt
# (box 1's exact pip freeze) + pyarrow (only for reading the ImageNet parquet shards). Idempotent.
cd "$(dirname "$0")/.." || exit 1
if /opt/jitenv/bin/python -c 'import torch, PIL, pyarrow, sys; assert torch.__version__ == "2.11.0+cu130" and PIL.__version__ == "13.0.0" and sys.version.startswith("3.13.18")' 2>/dev/null; then
    exit 0
fi
set -e
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
sudo -n mkdir -p /opt/jitenv && sudo -n chown "$(id -u):$(id -g)" /opt/jitenv
uv venv --allow-existing --python 3.13.18 /opt/jitenv
uv pip install --python /opt/jitenv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/jitenv_box1.txt pyarrow
/opt/jitenv/bin/python -c 'import torch; assert torch.cuda.is_available(); print("env ok", torch.__version__)'
