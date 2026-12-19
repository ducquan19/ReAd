#!/bin/bash
# Download the LLaVA-1.5 data for the proxy step into $LLAVA_DATA, on the login node:
#   nohup bash scripts/slurm/fetch_llava_data.sh > fetch_llava_data.log 2>&1 &
#   tail -f fetch_llava_data.log
# Downloads 53 GB and keeps about 48 GB; at most 58 GB in use while running (zips are deleted after unpacking).
# Interrupted? Run it again: finished parts are skipped and partial downloads continue.
#
# Three image sets are not downloaded because the same files are already here:
#   COCO train2017 and TextVQA come from fetch_eval_data.sh, GQA is part of Visual Genome
#   (COCO 2017 vs 2014 and GQA vs VG: every image in use has the same CRC-32 and size).
# They become hard links, which use no extra space and survive deletion of the originals.
# fetch_eval_data.sh may still be running: the links are made last, and a rerun makes only the links.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
source "$REPO/scripts/slurm/download.sh"
PRETRAIN=https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain/resolve/70f9d1e5e1a697fe35830875cfc7de1dd590d727
INSTRUCT=https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/9d451dc7629cfe0469f6ae4432b765cd603d5fcb
OCRVQA=https://huggingface.co/datasets/weizhiwang/llava_v15_instruction_images/resolve/3497ab84b6059214a443a41e80ce98d46f2d67cf
VG=https://cs.stanford.edu/people/rak248/VG_100K_2

start_download "$LLAVA_DATA/.download" "${MIN_FREE_GB:-65}"
tool() { nice -n 19 python3 "$REPO/scripts/llava_data.py" "$@"; }   # nice because the login node is shared

json() {  # json <url> <name> <bytes> <list>   also writes the list of images the file uses
  get "$1" "$LLAVA_DATA/text_files/$2" "$3"
  [ -s "$TMP/$4" ] || tool list "$LLAVA_DATA/text_files/$2" "$TMP/$4"
  echo "ok  text_files/$2"
}

images() {  # images <url> <bytes> <folder in zip> <folder in $LLAVA_DATA> <list> <prefix in list>...
  local url=$1 size=$2 inzip=$3 folder=$4 list=$5 zip rc=0; shift 5
  zip="$TMP/${folder//\//_}.zip"
  if [ -d "$LLAVA_DATA/$folder" ]; then rm -f "$zip"; echo "ok  $folder (already there)"; return 0; fi
  echo "..  $folder: downloading $((size / 1048576)) MB"
  get "$url" "$zip" "$size"
  echo "..  $folder: unpacking"
  tool unpack "$zip" "$inzip" "$LLAVA_DATA/$folder" "$TMP/$list" "$@" || rc=$?
  [ "$rc" != 3 ] || { rm -f "$zip"; die "$zip was damaged and has been deleted; run again"; }
  [ "$rc" = 0 ] || exit "$rc"
  rm -f "$zip"
}

json "$INSTRUCT/llava_v1_5_mix665k.json" llava_v1_5_mix665k.json 1029887963 finetune.txt
if pretrain_done; then
  echo "ok  pretrain stage already finished, its data is not needed"
else
  json "$PRETRAIN/blip_laion_cc_sbu_558k.json" blip_laion_cc_sbu_558k.json 180506011 pretrain.txt
  images "$PRETRAIN/images.zip" 27356108382 "" llava_pretrain/images pretrain.txt ""
fi
images "$OCRVQA/ocr_vqa_images_llava_v15.zip" 8971611056 images/ ocr_vqa/images finetune.txt ocr_vqa/images/
# the images GQA needs are unpacked together with those of Visual Genome
images "$VG/images.zip" 9731705982 VG_100K/ vg/VG_100K finetune.txt vg/VG_100K/ gqa/images/
images "$VG/images2.zip" 5471658058 VG_100K_2/ vg/VG_100K_2 finetune.txt vg/VG_100K_2/ gqa/images/
tool link "$LLAVA_DATA" "$TMP/finetune.txt" gqa/images/ "$LLAVA_DATA/vg/VG_100K" "$LLAVA_DATA/vg/VG_100K_2"

for d in coco/train2014 coco/val2014 textvqa/train_images; do
  [ -d "$DATA/$d" ] || die "$d is not there yet: let fetch_eval_data.sh finish, then run this again (only links are left)"
done
tool link "$LLAVA_DATA" "$TMP/finetune.txt" coco/train2017/ "$DATA/coco/train2014" "$DATA/coco/val2014"
tool link "$LLAVA_DATA" "$TMP/finetune.txt" textvqa/train_images/ "$DATA/textvqa/train_images"

tool check "$LLAVA_DATA" "$TMP/finetune.txt"
pretrain_done || tool check "$LLAVA_DATA/llava_pretrain/images" "$TMP/pretrain.txt"
need_proxy_data
echo "proxy data is ready: $LLAVA_DATA"
