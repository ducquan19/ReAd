#!/bin/bash
# Train AdPO (eps = 2/255) with the ICLR paper's settings; LA_KIND=sft gives the arXiv v1 L_A.
# Requires TinyLLaVA Factory on PYTHONPATH (pip install -e TinyLLaVA_Factory).
#   MODEL=./checkpoints/tinyllava-openelm450m-clipL14-finetune \
#   IMAGENET=/data/imagenet/train NGPU=8 EPS=2 bash scripts/train_adpo.sh
# Pilot run on a subset: add  EXTRA="--max_images 50000 --save_every 200"
set -e
MODEL=${MODEL:?set MODEL to the TinyLLaVA ViT-L/14 checkpoint}
IMAGENET=${IMAGENET:?set IMAGENET to the ImageNet train folder}
NGPU=${NGPU:-8}
EPS=${EPS:-2}
MICRO=${MICRO:-8}           # 128 = MICRO * NGPU * accum
LA_KIND=${LA_KIND:-dft}
OUT=${OUT:-./runs/adpo_eps${EPS}}

torchrun --standalone --nproc_per_node $NGPU -m adpo.train \
  --model_path $MODEL --imagenet_train $IMAGENET --out_dir $OUT \
  --eps $EPS --pgd_steps 10 --pgd_stepsize 1 --attack_feature proj_cls \
  --beta 0.1 --lam 1.0 --pref_loss dpo --la_kind $LA_KIND --la_reduction sum \
  --prompt_mode random --max_new_tokens 64 \
  --lr 1e-5 --wd 1e-4 --batch_size 128 --micro_batch $MICRO --epochs 2 --warmup_frac 0.07 \
  --bf16 1 --grad_ckpt 1 $EXTRA

# Each checkpoint folder contains openclip_visual.pt for RobustVLM; final/ is the last step.
# Interrupted? Run the same command again: it continues from $OUT/resume.pt.
