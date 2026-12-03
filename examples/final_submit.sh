#!/bin/bash
# Raced submission: every unit goes to several (partition, GPU type) pairs; the first to start wins.
#   examples/final_submit.sh defense [first_shard last_shard]
#   examples/final_submit.sh tiger task 0 8 | tiger prep | tiger quality
#   examples/final_submit.sh prefix [first_shard last_shard]
set -euo pipefail
cd "$HOME/orcd/pool/mit6.7980/repo"
# Limits for this account: mit_normal_gpu 2 GPUs / 32 CPUs / 64 queued jobs; mit_preemptable 4 GPUs / 256 jobs.
# mit_normal_gpu only has >=48 GB GPUs, so "any GPU" there races all its types at once; mit_preemptable
# also has small GPUs (L4, MIG slices), so it gets one entry per large type.
VARIANTS=("mit_normal_gpu gpu:1" "mit_preemptable gpu:a100:1" "mit_preemptable gpu:h100:1"
          "mit_preemptable gpu:h200:1" "mit_preemptable gpu:l40s:1")
sub() {  # name script exports
  for v in "${VARIANTS[@]}"; do
    set -- $v
    sbatch --parsable -J "carec-$NAME" -p "$1" --gres="$2" --export="ALL,$EXPORTS" "$SCRIPT" >/dev/null || true
  done
}
case "$1" in
  defense)
    for s in $(seq "${2:-0}" "${3:-23}"); do NAME="def-$s" SCRIPT=examples/final_defense.sbatch EXPORTS="SHARD=$s"; sub; done ;;
  prefix)
    for s in $(seq "${2:-0}" "${3:-5}"); do NAME="pre-$s" SCRIPT=examples/final_prefix.sbatch EXPORTS="SHARD=$s"; sub; done ;;
  tiger)
    mode="${2:-task}"
    if [ "$mode" = task ]; then
      for u in $(seq "${3:-0}" "${4:-8}"); do NAME="tig-task-$u" SCRIPT=examples/final_tiger.sbatch EXPORTS="MODE=task,UNIT=$u"; sub; done
    else
      NAME="tig-$mode-0" SCRIPT=examples/final_tiger.sbatch EXPORTS="MODE=$mode,UNIT=0,STEPS=${STEPS:-30000}"; sub
    fi ;;
esac
squeue -u "$USER" -h -o "%.10i %.20j %.9P %.2t %b" | grep carec- | sort -k2 | head -60
