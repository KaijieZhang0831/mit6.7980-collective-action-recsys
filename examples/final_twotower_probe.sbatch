#!/bin/bash
# Two-tower structure probe on MIT Engaging. One job = one shard = one GPU running several worker processes.
# Raced submission: each shard is submitted to several (partition, GPU type) pairs under carec-ttp-<shard>;
# the first copy to start claims the shard (examples/final_race_claim.sh).
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /home/%u/orcd/scratch/mit6.7980/slurm/%x-%j.out
set -euo pipefail
cd "$HOME/orcd/pool/mit6.7980/repo"
KEY="ttp-$SHARD"; source examples/final_race_claim.sh
source "$HOME/orcd/scratch/mit6.7980/venv/bin/activate"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
PROCS=$(( MEM / 12000 )); PROCS=$(( PROCS < 2 ? 2 : (PROCS > 6 ? 6 : PROCS) ))
echo "GPU memory ${MEM} MiB -> ${PROCS} workers"
python -u experiments/final_twotower_probe.py --shard "$SHARD" --nshards "${NSHARDS:-12}" --procs "$PROCS"
