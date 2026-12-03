#!/bin/bash
# TIGER on MIT Engaging. MODE=prep | quality | task (UNIT = (target, seed) group 0-8).
# Raced submission (see final_race_claim.sh): examples/final_submit.sh tiger
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /home/%u/orcd/scratch/mit6.7980/slurm/%x-%j.out
set -euo pipefail
cd "$HOME/orcd/pool/mit6.7980/repo"
KEY="tig-${MODE:-task}${TAG:-}-${UNIT:-0}"; source examples/final_race_claim.sh
source "$HOME/orcd/scratch/mit6.7980/venv/bin/activate"
export PYTHONPATH="$PWD/src" HF_HOME="$HOME/orcd/scratch/mit6.7980/hf_cache" OMP_NUM_THREADS=4
case "${MODE:-task}" in
  prep)    python -u experiments/final_tiger_run.py --prep ;;
  quality) python -u experiments/final_tiger_run.py --quality "${STEPS:-30000}" ;;
  task)    python -u experiments/final_tiger_run.py --task "$UNIT" ;;
esac
