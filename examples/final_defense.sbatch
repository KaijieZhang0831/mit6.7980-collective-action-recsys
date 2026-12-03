#!/bin/bash
# Final defense grid on MIT Engaging. One job = one shard = one GPU running 4 worker processes.
# Raced submission (see final_race_claim.sh): examples/final_submit.sh defense
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /home/%u/orcd/scratch/mit6.7980/slurm/%x-%j.out
set -euo pipefail
cd "$HOME/orcd/pool/mit6.7980/repo"
KEY="def-$SHARD"; source examples/final_race_claim.sh
source "$HOME/orcd/scratch/mit6.7980/venv/bin/activate"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# workers per GPU from its memory: ~12 GB each, 2 to 8
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
PROCS=$(( MEM / 12000 )); PROCS=$(( PROCS < 2 ? 2 : (PROCS > 8 ? 8 : PROCS) ))
echo "GPU memory ${MEM} MiB -> ${PROCS} workers"
python -u experiments/final_defense_run.py --shard "$SHARD" --nshards "${NSHARDS:-24}" --procs "$PROCS"
