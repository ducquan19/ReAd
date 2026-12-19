#!/bin/bash
# Step 3: one GPU, real proxy checkpoint. Checks what the CPU tests cannot, measures memory and speed.
# gpu04 is excluded: V100 has no bf16.
#SBATCH --job-name=adpo-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=gpu04
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
activate "$ENV_TRAIN"; job_header
need "$PROXY" "$IMAGENET"
python -m scripts.smoke_real --model_path "$PROXY" --imagenet_train "$IMAGENET" --micro_batch "${MICRO:-8}"
