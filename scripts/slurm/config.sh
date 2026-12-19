# Sourced by every script in scripts/slurm/. EDIT THE PATHS BELOW ONCE for your server.
# Every value can also be overridden from the shell, e.g.  IMAGENET=/x bash scripts/slurm/submit.sh pilot
#
# Server rule: code, data, environments and caches live under /media/<user> or
# /media02/<user>, never under /home.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -z "${WORK:-}" ]; then
  case "$REPO" in
    /media02/*) WORK="/media02/$USER" ;;
    *)          WORK="/media/$USER" ;;
  esac
fi

# ---- data (check these) -------------------------------------------------------------
: "${DATA:=$WORK/data}"                       # COCO, Flickr30k, VQAv2, TextVQA: layout in eval_llava_robustvlm.sh
: "${IMAGENET:=$DATA/imagenet/train}"
: "${LLAVA_DATA:=$DATA/llava}"                # LLaVA-1.5 pretrain + finetune data (TinyLLaVA README)
: "${MODULES:=}"                              # environment modules to load, e.g. "cuda/12.1 java/17"
: "${TOKENIZER:=hf-internal-testing/llama-tokenizer}"   # ungated; tokenizer.model identical to meta-llama/Llama-2-7b-hf

# ---- code, environments, outputs ----------------------------------------------------
: "${TINYLLAVA:=$WORK/TinyLLaVA_Factory}"
: "${ROBUSTVLM:=$WORK/RobustVLM}"
: "${ENV_TRAIN:=$WORK/envs/adpo}"
: "${ENV_EVAL:=$WORK/envs/robustvlm}"
: "${PROXY_DIR:=$WORK/checkpoints}"
: "${PROXY:=$PROXY_DIR/tinyllava-openelm450m-clipL14-finetune}"
: "${FARE_DIR:=$WORK/checkpoints/fare}"
: "${RUNS:=$REPO/runs}"
: "${RESULTS:=$REPO/results}"
export WORK DATA IMAGENET LLAVA_DATA MODULES TOKENIZER TINYLLAVA ROBUSTVLM ENV_TRAIN ENV_EVAL \
       PROXY_DIR PROXY FARE_DIR RUNS RESULTS

# open_clip and others write to ~/.cache directly, so HOME has to move to /media as well
export HOME="$WORK"
export XDG_CACHE_HOME="$WORK/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$WORK/envs/python" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled

die() { echo "error: $*" >&2; exit 1; }
need() {  # lists everything that is missing, then stops
  local p bad=0
  for p in "$@"; do [ -e "$p" ] || { echo "missing: $p" >&2; bad=1; }; done
  [ "$bad" = 0 ] || die "paths are set in scripts/slurm/config.sh"
}

need_eval_data() {  # need_eval_data <task>...   every file eval_llava_robustvlm.sh passes for the task
  local t f=()
  for t in "$@"; do case "$t" in
    coco) f+=("$DATA"/coco/{train2014,val2014} "$DATA"/coco/annotations/{karpathy_coco,captions_val2014}.json) ;;
    flickr30) f+=("$DATA"/flickr30k/{flickr30k-images,karpathy_flickr30k.json,dataset_flickr30k_coco_style.json}) ;;
    vqav2) f+=("$DATA"/coco/{train2014,val2014} \
             "$DATA"/VQAv2/v2_OpenEnded_mscoco_{train,val}2014_questions.json "$DATA"/VQAv2/v2_mscoco_{train,val}2014_annotations.json) ;;
    textvqa) f+=("$DATA"/textvqa/{train_images,{train,val}_{questions,annotations}_vqa_format.json}) ;;
  esac; done
  need "${f[@]}"
}
pretrain_done() { [ -f "$PROXY_DIR/tinyllava-openelm450m-clipL14-pretrain/connector/pytorch_model.bin" ]; }
need_proxy_data() {
  : "${PRETRAIN_JSON:=$LLAVA_DATA/text_files/blip_laion_cc_sbu_558k.json}" "${PRETRAIN_IMAGES:=$LLAVA_DATA/llava_pretrain/images}"
  : "${FINETUNE_JSON:=$LLAVA_DATA/text_files/llava_v1_5_mix665k.json}" "${FINETUNE_IMAGES:=$LLAVA_DATA}"
  export PRETRAIN_JSON PRETRAIN_IMAGES FINETUNE_JSON FINETUNE_IMAGES
  # the pretrain set may be deleted once build_tinyllava_vitl.sh has finished that stage
  pretrain_done || need "$PRETRAIN_JSON" "$PRETRAIN_IMAGES"
  need "$FINETUNE_JSON" "$FINETUNE_IMAGES"/{coco/train2017,gqa/images,ocr_vqa/images,textvqa/train_images,vg/VG_100K,vg/VG_100K_2}
}

activate() {  # activate <venv>
  if [ -n "$MODULES" ]; then
    type module >/dev/null 2>&1 || die "MODULES is set but the module command is not available"
    # shellcheck disable=SC2086
    module load $MODULES
  fi
  need "$1/bin/activate"
  set +u; source "$1/bin/activate"; set -u
}

job_header() {  # offline: compute nodes may have no internet, fetch_assets.sh filled the caches
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "== ${SLURM_JOB_NAME:-local} ${SLURM_JOB_ID:-} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) $(date)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || die "no GPU visible"
}

gpu_count() {  # GPUs given to this job (not all GPUs of the node)
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES"
  else
    nvidia-smi -L | wc -l
  fi
}
