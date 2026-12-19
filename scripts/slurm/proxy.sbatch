#!/bin/bash
# Step 2: train the proxy LVLM (TinyLLaVA: CLIP ViT-L/14 + OpenELM-450M).
# A finished stage is skipped, so after a time-out just submit again: at most one stage is lost.
# Cluster limits: 2 GPUs and 12 CPUs per job. gpu04 (V100) is excluded for speed: a stage must fit in 48 h.
#SBATCH --job-name=adpo-proxy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --exclude=gpu04
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
activate "$ENV_TRAIN"; job_header
need_proxy_data
export OUT="$PROXY_DIR" PORT=$((20000 + SLURM_JOB_ID % 20000))
# name this job's GPUs: deepspeed would otherwise take GPU 0,1,2,3 of the node
export GPUS="localhost:${CUDA_VISIBLE_DEVICES:?}" NGPU; NGPU=$(gpu_count)
cd "$TINYLLAVA"
bash "$REPO/scripts/build_tinyllava_vitl.sh"
