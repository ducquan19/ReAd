#!/bin/bash
# LLaVA-1.5-7B evaluation of one encoder: array of 4 tasks x {clean, eps 2, eps 4}.
# %1 = one task at a time: the cluster allows 2 running GPU jobs per user.
# Submit through submit.sh (calib / eval). Variables: CKPT (absolute path or 'openai'), LABEL.
#SBATCH --job-name=adpo-eval
#SBATCH --array=0-11%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/slurm/config.sh
: "${CKPT:?}" "${LABEL:?}"
TASK_LIST=(coco flickr30 vqav2 textvqa); EPS_LIST=(0 2 4)
export TASKS=${TASK_LIST[$((SLURM_ARRAY_TASK_ID / 3))]}
export EPS=${EPS_LIST[$((SLURM_ARRAY_TASK_ID % 3))]}
[ "$EPS" != 0 ] || export ATTACK=none
activate "$ENV_EVAL"; job_header
[ "$CKPT" = openai ] || need "$CKPT"
need_eval_data "$TASKS"
case "$TASKS" in coco|flickr30) command -v java >/dev/null || die "CIDEr needs java; add it to MODULES" ;; esac
export CKPT DATA OUTDIR="$RESULTS/$LABEL"
mkdir -p "$OUTDIR"
echo "== $LABEL  task=$TASKS  eps=$EPS  ckpt=$CKPT"
cd "$ROBUSTVLM"
bash "$REPO/scripts/eval_llava_robustvlm.sh"
