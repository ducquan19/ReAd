#!/bin/bash
# Steps 4-5: AdPO training. Submit through submit.sh (pilot / full).
# Variables: EPS, OUT, EXTRA, MICRO (see scripts/train_adpo.sh). OUT must stay the same to resume.
#
# 15 minutes before the time limit Slurm signals this script, which asks the trainer to save
# and stop; the job then requeues itself and continues. A crash does not requeue.
# Cluster limits: 2 GPUs and 12 CPUs per job. gpu04 is excluded: V100 has no bf16.
#SBATCH --job-name=adpo-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --exclude=gpu04
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
export EPS=${EPS:-2}; export OUT=${OUT:-$RUNS/adpo_eps$EPS}
[ ! -f "$OUT/DONE" ] || { echo "$OUT is already finished"; exit 0; }
activate "$ENV_TRAIN"; job_header
need "$PROXY" "$IMAGENET"
export MODEL="$PROXY" IMAGENET NGPU; NGPU=$(gpu_count)
mkdir -p "$OUT"; rm -f "$OUT/STOP"

trap 'echo "time limit is near: asking the trainer to save and stop"; touch "$OUT/STOP"' USR1
bash scripts/train_adpo.sh & pid=$!
# the signal interrupts `wait`, so wait again until the trainer has really exited
while kill -0 "$pid" 2>/dev/null; do wait "$pid" || true; done
rc=0; wait "$pid" || rc=$?
[ "$rc" -eq 0 ] || die "training failed with exit code $rc; after fixing it, submit the same command to resume"
if [ ! -f "$OUT/DONE" ]; then
  echo "requeueing to continue from $OUT/resume.pt"
  scontrol requeue "$SLURM_JOB_ID"
fi
