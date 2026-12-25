#!/bin/bash
# Download ImageNet-1k train into $IMAGENET at 224x224 (scripts/prepare_imagenet.py).
# CPU only, so it does not use one of the 2 GPU job slots. gpu04 has no internet access. About 43 GB in the end.
# Submit with:  bash scripts/slurm/submit.sh imagenet      Interrupted? Submit again.
#SBATCH --job-name=adpo-imagenet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --exclude=gpu04
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
activate "$ENV_TRAIN"
echo "== imagenet ${SLURM_JOB_ID} host=$(hostname) $(date)"
python -m scripts.prepare_imagenet --out "$IMAGENET" --workers "${SLURM_CPUS_PER_TASK:-8}" --quality "${QUALITY:-95}"
