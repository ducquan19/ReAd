#!/bin/bash
# Evaluate an AdPO encoder on LLaVA-1.5-7B with FARE's RobustVLM code, i.e. the protocol
# AdPO reports in Sec. 4.1 / Appendix A (100-step APGD with ground-truth captions,
# early stop below a score threshold, 500 random samples).
# Run from inside a RobustVLM checkout (https://github.com/chs20/RobustVLM).
#   CKPT=/path/to/runs/adpo_eps2/step_20000/openclip_visual.pt EPS=2 bash eval_llava_robustvlm.sh
# Dataset paths: edit to your layout (same flags as RobustVLM/bash/llava_eval.sh).
set -e
CKPT=${CKPT:?path to openclip_visual.pt (or 'openai' for the clean baseline)}
EPS=${EPS:-2}
ATTACK=${ATTACK:-ensemble}   # RobustVLM's APGD-ensemble; 'apgd' = single APGD run, 'none' = clean score
TASKS=${TASKS:-coco flickr30 vqav2 textvqa}
OUTDIR=${OUTDIR:-./results}
D=${DATA:-/data}
EVAL=(); for t in $TASKS; do EVAL+=("--eval_$t"); done
# RobustVLM asserts eps >= 1 even without an attack; the value is not used then
[ "$ATTACK" != none ] || EPS=2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# = python -m vlm_eval.run_evaluation, with CIDEr scored without SPICE (see robustvlm_run.py)
python "$HERE/robustvlm_run.py" \
  "${EVAL[@]}" \
  --attack $ATTACK --eps $EPS --steps 100 --mask_out none \
  --vision_encoder_pretrained $CKPT \
  --precision float16 --num_samples 500 --shots 0 --batch_size 1 \
  --results_file llava --model llava --temperature 0.0 --num_beams 1 \
  --out_base_path $OUTDIR --model_path liuhaotian/llava-v1.5-7b \
  --coco_train_image_dir_path $D/coco/train2014 --coco_val_image_dir_path $D/coco/val2014 \
  --coco_karpathy_json_path $D/coco/annotations/karpathy_coco.json \
  --coco_annotations_json_path $D/coco/annotations/captions_val2014.json \
  --flickr_image_dir_path $D/flickr30k/flickr30k-images \
  --flickr_karpathy_json_path $D/flickr30k/karpathy_flickr30k.json \
  --flickr_annotations_json_path $D/flickr30k/dataset_flickr30k_coco_style.json \
  --vqav2_train_image_dir_path $D/coco/train2014 \
  --vqav2_train_questions_json_path $D/VQAv2/v2_OpenEnded_mscoco_train2014_questions.json \
  --vqav2_train_annotations_json_path $D/VQAv2/v2_mscoco_train2014_annotations.json \
  --vqav2_test_image_dir_path $D/coco/val2014 \
  --vqav2_test_questions_json_path $D/VQAv2/v2_OpenEnded_mscoco_val2014_questions.json \
  --vqav2_test_annotations_json_path $D/VQAv2/v2_mscoco_val2014_annotations.json \
  --textvqa_image_dir_path $D/textvqa/train_images \
  --textvqa_train_questions_json_path $D/textvqa/train_questions_vqa_format.json \
  --textvqa_train_annotations_json_path $D/textvqa/train_annotations_vqa_format.json \
  --textvqa_test_questions_json_path $D/textvqa/val_questions_vqa_format.json \
  --textvqa_test_annotations_json_path $D/textvqa/val_annotations_vqa_format.json
# Targeted attacks (Table 2): RobustVLM/bash/llava_eval_targeted.sh with the same CKPT.
# Zero-shot classification: python -m CLIP_eval.clip_robustbench --clip_model_name ViT-L-14 --pretrained $CKPT ...
