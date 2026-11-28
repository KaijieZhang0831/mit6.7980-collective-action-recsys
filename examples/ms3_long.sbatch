#!/bin/bash
#SBATCH --job-name=carec-ms3-long
#SBATCH --partition=gpu,gpu_h200
#SBATCH --constraint=a100|h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=ms3-long-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u experiments/ms3_launch_long.py --out results/ms3/reproduction
