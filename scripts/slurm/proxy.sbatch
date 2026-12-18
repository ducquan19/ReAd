#!/bin/bash
# Step 2: train the proxy LVLM (TinyLLaVA: CLIP ViT-L/14 + OpenELM-450M).
# A finished stage is skipped, so after a time-out just submit again: at most one stage is lost.
#SBATCH --job-name=adpo-proxy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
activate "$ENV_TRAIN"; job_header
export PRETRAIN_JSON=${PRETRAIN_JSON:-$LLAVA_DATA/text_files/blip_laion_cc_sbu_558k.json}
export PRETRAIN_IMAGES=${PRETRAIN_IMAGES:-$LLAVA_DATA/llava_pretrain/images}
export FINETUNE_JSON=${FINETUNE_JSON:-$LLAVA_DATA/text_files/llava_v1_5_mix665k.json}
export FINETUNE_IMAGES=${FINETUNE_IMAGES:-$LLAVA_DATA}
need "$PRETRAIN_JSON" "$PRETRAIN_IMAGES" "$FINETUNE_JSON" "$FINETUNE_IMAGES"
export OUT="$PROXY_DIR" PORT=$((20000 + SLURM_JOB_ID % 20000))
# name this job's GPUs: deepspeed would otherwise take GPU 0,1,2,3 of the node
export GPUS="localhost:${CUDA_VISIBLE_DEVICES:?}" NGPU; NGPU=$(gpu_count)
cd "$TINYLLAVA"
bash "$REPO/scripts/build_tinyllava_vitl.sh"
