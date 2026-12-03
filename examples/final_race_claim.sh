#!/bin/bash
# Source at the start of a raced job. One logical unit (KEY) is submitted several times
# (different partitions / GPU types) under the job name carec-<KEY>. The first copy to start claims
# the unit and cancels the copies still pending; a later copy exits if a running job holds the claim.
# A preempted-and-requeued holder keeps its job id, so it reclaims its own unit.
CLAIM="$HOME/orcd/pool/mit6.7980/claims/$KEY"
mkdir -p "$(dirname "$CLAIM")"
if ! mkdir "$CLAIM" 2>/dev/null; then
  holder=$(cat "$CLAIM/job" 2>/dev/null || true)
  if [ -n "$holder" ] && [ "$holder" != "$SLURM_JOB_ID" ] && squeue -h -j "$holder" -t R,CG 2>/dev/null | grep -q .; then
    echo "unit $KEY already running as job $holder; exiting"; exit 0
  fi
fi
echo "$SLURM_JOB_ID" > "$CLAIM/job"
for j in $(squeue -h -u "$USER" -n "carec-$KEY" -t PD -o %i); do
  [ "$j" != "$SLURM_JOB_ID" ] && scancel "$j" && echo "cancelled pending duplicate $j"
done
echo "unit $KEY claimed by $SLURM_JOB_ID on $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
