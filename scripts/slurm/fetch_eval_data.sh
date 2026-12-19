#!/bin/bash
# Download the evaluation data (COCO 2014, Flickr30k, VQAv2, TextVQA) into $DATA, on the login node:
#   nohup bash scripts/slurm/fetch_eval_data.sh > fetch_eval_data.log 2>&1 &
#   tail -f fetch_eval_data.log
# About 33 GB in the end, up to 41 GB while running (each zip is deleted after unpacking).
# Interrupted? Run it again: finished parts are skipped and partial downloads continue.
#
# Flickr30k images are for non-commercial research only; please read the terms at
# https://shannon.cs.illinois.edu/DenotationGraph/ (the zip comes from a public mirror).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
ANN=https://huggingface.co/datasets/openflamingo/eval_benchmark/resolve/5f6bb2a167e06a142c6ac6a62c3bd38b85edbc25
FLICKR=https://huggingface.co/datasets/nlphuji/flickr30k/resolve/2b239befc81b6e3f035ce6bd52f5f4d60f5625f7
MIN_FREE_GB=${MIN_FREE_GB:-45}

mkdir -p "$DATA/.download"
exec 9>"$DATA/.download/lock"
flock -n 9 || die "another fetch_eval_data.sh is already running"
free=$(df -Pk "$DATA" | awk 'NR==2 {print int($4 / 1048576)}')
[ "$free" -ge "$MIN_FREE_GB" ] || die "only $free GB free on the disk of $DATA, need $MIN_FREE_GB"

get() {  # get <url> <file> <bytes>   resumes; the size check catches truncated files and error pages
  local url=$1 out=$2 size=$3 part="$2.part" try have
  [ "$(stat -c %s "$out" 2>/dev/null || echo 0)" != "$size" ] || return 0
  mkdir -p "$(dirname "$out")"
  for try in $(seq 20); do
    have=$(stat -c %s "$part" 2>/dev/null || echo 0)
    [ "$have" -le "$size" ] || { rm -f "$part"; have=0; }
    if [ "$have" = "$size" ]; then mv "$part" "$out"; return 0; fi
    [ "$try" = 1 ] || { echo "   retry $try, $((have / 1048576)) of $((size / 1048576)) MB so far"; sleep "${RETRY_WAIT:-10}"; }
    curl -fsSL --connect-timeout 30 --speed-limit 1000 --speed-time 60 -C - -o "$part" "$url" || true
  done
  die "could not download $url"
}

annotation() {  # annotation <path in repo> <path in $DATA> <bytes>
  get "$ANN/$1" "$DATA/$2" "$3"; echo "ok  $2"
}

images() {  # images <url> <bytes> <folder in zip> <parent in $DATA> <number of jpg>
  local url=$1 size=$2 folder=$3 parent="$DATA/$4" count=$5 zip="$DATA/.download/$3.zip" tmp n
  if [ -d "$parent/$folder" ]; then echo "ok  $4/$folder (already there)"; return 0; fi
  echo "..  $4/$folder: downloading $((size / 1048576)) MB"
  get "$url" "$zip" "$size"
  echo "..  $4/$folder: unpacking"
  tmp="$DATA/.download/unpack_$folder"; rm -rf "$tmp"; mkdir -p "$tmp" "$parent"
  # unzip verifies the checksum of every file; nice because the login node is shared
  nice -n 19 unzip -q "$zip" "$folder/*" -d "$tmp" || { rm -f "$zip"; die "$zip was damaged and has been deleted; run again"; }
  n=$(find "$tmp/$folder" -name '*.jpg' | wc -l)
  [ "$n" = "$count" ] || die "$folder has $n images instead of $count"
  mv "$tmp/$folder" "$parent/$folder"   # only complete folders get the final name
  rm -rf "$tmp" "$zip"
  echo "ok  $4/$folder: $n images"
}

annotation mscoco_karpathy/karpathy_coco.json                coco/annotations/karpathy_coco.json 144186139
annotation mscoco_karpathy/annotations/captions_val2014.json coco/annotations/captions_val2014.json 48914394
annotation flickr30k/dataset_flickr30k.json                  flickr30k/karpathy_flickr30k.json 111042325
annotation flickr30k/dataset_flickr30k_coco_style.json       flickr30k/dataset_flickr30k_coco_style.json 42486345
annotation vqav2/v2_OpenEnded_mscoco_train2014_questions.json VQAv2/v2_OpenEnded_mscoco_train2014_questions.json 65920613
annotation vqav2/v2_OpenEnded_mscoco_val2014_questions.json  VQAv2/v2_OpenEnded_mscoco_val2014_questions.json 31822894
annotation vqav2/v2_mscoco_train2014_annotations.json        VQAv2/v2_mscoco_train2014_annotations.json 355516515
annotation vqav2/v2_mscoco_val2014_annotations.json          VQAv2/v2_mscoco_val2014_annotations.json 171762489
annotation textvqa/train_questions_vqa_format.json           textvqa/train_questions_vqa_format.json 3683872
annotation textvqa/train_annotations_vqa_format.json         textvqa/train_annotations_vqa_format.json 28902471
annotation textvqa/val_questions_vqa_format.json             textvqa/val_questions_vqa_format.json 534746
annotation textvqa/val_annotations_vqa_format.json           textvqa/val_annotations_vqa_format.json 4172912

images "$FLICKR/flickr30k-images.zip" 4390240817 flickr30k-images flickr30k 31783
images http://images.cocodataset.org/zips/val2014.zip 6645013297 val2014 coco 40504
images https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip 7072297970 train_images textvqa 25119
images http://images.cocodataset.org/zips/train2014.zip 13510573713 train2014 coco 82783

python3 "$REPO/scripts/check_eval_data.py" "$DATA"
need_eval_data coco flickr30 vqav2 textvqa
echo "evaluation data is ready: $DATA"
