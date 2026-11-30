#!/usr/bin/env bash
# MS4 on a rented single-GPU Linux machine (NVIDIA driver with CUDA 12.x). Run from the repo root:
#
#   bash examples/ms4_rented_gpu.sh [PROCS]
#
# PROCS = worker processes sharing the GPU. Each fit needs ~6-8 GB, so use about one per
# 16 GB of GPU memory: 4 on an 80 GB H100/A100, 1-2 on a 24 GB card. Default 4.
#
# Steps: Python 3.12 env (via uv) -> KuaiRec download + checksum + caches -> 1-epoch smoke
# test of all four models (separate output dir) -> full run in the background (survives
# SSH disconnects). Safe to re-run: finished fits are skipped, interrupted ones rerun.
#
# Monitor:   .venv/bin/python experiments/ms4_run.py --status --procs PROCS
#            tail -f results/ms4/ms4_v1.log
# Retrieve:  tar czf ms4_v1.tgz results/ms4/ms4_v1   (then scp it home BEFORE releasing the machine)
set -euo pipefail
PROCS="${1:-4}"
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
grep -v '^torch' requirements/ms3-core.txt > /tmp/ms4-req.txt
uv pip install --python .venv/bin/python -e ".[dev]" -r /tmp/ms4-req.txt
PY=.venv/bin/python
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30), 'GB')"

# KuaiRec: download, verify MD5, build caches and the fp64 spectrum (~2 min CPU)
$PY experiments/ms3_prepare_data.py --download --prepare

# Smoke: every model, 1 epoch, one seed/level, all three strategies. Separate dir; never mixed with the real run.
$PY experiments/ms4_run.py --seeds 0 --levels 1 --epochs 1 --out results/ms4/smoke
$PY experiments/ms4_run.py --status --seeds 0 --levels 1 --out results/ms4/smoke

mkdir -p results/ms4
nohup $PY -u experiments/ms4_run.py --procs "$PROCS" >> results/ms4/ms4_v1.log 2>&1 &
echo "Launched full MS4 run (pid $!, $PROCS workers)."
echo "Check:  $PY experiments/ms4_run.py --status --procs $PROCS"
