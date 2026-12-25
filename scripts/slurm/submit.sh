#!/bin/bash
# Submit one step of the reproduction, from anywhere:
#   bash scripts/slurm/submit.sh check             0. list missing data and models, submits nothing
#   bash scripts/slurm/submit.sh calib             1. evaluate CLIP and the released FARE^2
#   bash scripts/slurm/submit.sh proxy             2. train TinyLLaVA ViT-L/14
#   bash scripts/slurm/submit.sh imagenet          download ImageNet train (CPU job), needed from step 3
#   bash scripts/slurm/submit.sh smoke             3. GPU check with the real proxy
#   bash scripts/slurm/submit.sh pilot [dft|sft|aio]...  4. 50k images, eps 2, one run per variant
#                                                    (default dft; aio = AIO only, no PIO), then eval
#   bash scripts/slurm/submit.sh full [dft|sft]      5. full AdPO (eps 2, as in the ICLR paper), then eval
#   bash scripts/slurm/submit.sh eval LABEL CKPT   evaluate any open_clip ViT-L-14 checkpoint
# Extra sbatch options go in SBATCH_OPTS, e.g. SBATCH_OPTS="--gres=gpu:1 --cpus-per-task=6"
# (applied to the main job only). Partition/account: SBATCH_PARTITION, SBATCH_ACCOUNT.
# DRY=1 prints the commands without submitting.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO"; mkdir -p logs/slurm

sub() {  # sub VAR=value... -- sbatch args  -> prints the job id
  local vars=(); while [ "$1" != -- ]; do vars+=("$1"); shift; done; shift
  if [ "${DRY:-0}" = 1 ]; then echo "env ${vars[*]} sbatch $*" >&2; echo 0
  else env "${vars[@]}" sbatch --parsable "$@"; fi
}
evaluate() {  # evaluate LABEL CKPT [sbatch args]
  local l=$1 c=$2; shift 2
  echo "eval $l: job $(sub LABEL="$l" CKPT="$c" -- "$@" -J "eval-$l" scripts/slurm/eval.sbatch)"
}
train() {  # train LABEL EPS EXTRA
  pre need "$PROXY" "$IMAGENET"; pre need_eval_data "${ALL_TASKS[@]}"
  local out="$RUNS/$1" id
  # shellcheck disable=SC2086
  id=$(sub OUT="$out" EPS="$2" EXTRA="$3" -- ${SBATCH_OPTS:-} -J "$1" scripts/slurm/train.sbatch)
  echo "train $1: job $id -> $out"
  evaluate "$1" "$out/final/openclip_visual.pt" --dependency="afterok:$id" --kill-on-invalid-dep=yes
}

ALL_TASKS=(coco flickr30 vqav2 textvqa)
pre() { [ "${DRY:-0}" = 1 ] || "$@"; }   # paths are checked before a job is submitted

case "${1:-}" in
  check)
    ok=0
    ( need_eval_data "${ALL_TASKS[@]}"; need "$FARE_DIR/fare_eps_2.pt" "$ENV_EVAL/bin/python" ) && echo "calib: ready" || ok=1
    ( need_proxy_data; need "$ENV_TRAIN/bin/python" ) && echo "proxy: ready" || ok=1
    ( need "$IMAGENET" "$PROXY" ) && echo "smoke, pilot, full: ready" || ok=1
    exit $ok ;;
  calib)
    pre need "$FARE_DIR/fare_eps_2.pt"; pre need_eval_data "${ALL_TASKS[@]}"
    evaluate CLIP openai; evaluate FARE2 "$FARE_DIR/fare_eps_2.pt" ;;
  proxy) pre need_proxy_data; echo "proxy: job $(sub A=1 -- ${SBATCH_OPTS:-} scripts/slurm/proxy.sbatch)" ;;
  imagenet)
    [ ! -d "$IMAGENET" ] || die "$IMAGENET is already there"
    pre bash -c 'source scripts/slurm/config.sh; activate "$ENV_TRAIN"; python -m scripts.prepare_imagenet --check'
    echo "imagenet: job $(sub A=1 -- scripts/slurm/imagenet.sbatch)" ;;
  smoke) pre need "$PROXY" "$IMAGENET"; echo "smoke: job $(sub A=1 -- ${SBATCH_OPTS:-} scripts/slurm/smoke.sbatch)" ;;
  pilot) shift; kinds=("${@:-dft}")
         for k in "${kinds[@]}"; do case "$k" in dft|sft|aio) ;; *) die "pilot variant is dft, sft or aio, not $k" ;; esac; done
         for k in "${kinds[@]}"; do
           case "$k" in aio) x="--la_kind dft --pref_loss none" ;; *) x="--la_kind $k" ;; esac
           train "pilot_eps2_$k" 2 "--max_images 50000 --save_every 1000 $x"
         done ;;
  full)
    k=${2:-dft}; case "$k" in dft|sft) ;; *) die "usage: submit.sh full [dft|sft]" ;; esac
    train "AdPO2_$k" 2 "--la_kind $k" ;;
  eval)  [ $# -eq 3 ] || die "usage: submit.sh eval LABEL CKPT"
         c=$3; [ "$c" = openai ] || c=$(realpath "$c"); evaluate "$2" "$c" ;;
  *) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
echo "watch: squeue -u \$USER ; logs: logs/slurm/ ; scores: python scripts/collect_results.py"
