#!/bin/bash
# Step 0: build the proxy LVLM that AdPO trains with:
#   TinyLLaVA = CLIP ViT-L/14 (224px, openai) + OpenELM-450M-Instruct + 2-layer MLP connector.
# The public TinyLLaVA-OpenELM-450M checkpoints use CLIP ViT-B/16, which cannot be
# transferred into LLaVA-1.5 / OpenFlamingo, so this model has to be trained.
#
# Recipe = TinyLLaVA Factory's OpenELM recipe (scripts/train/openelm/*), with only the
# vision tower changed. Run from inside a TinyLLaVA_Factory checkout:
#   git clone https://github.com/TinyLLaVA/TinyLLaVA_Factory && cd TinyLLaVA_Factory && pip install -e .
#   bash /path/to/adpo_repro/scripts/build_tinyllava_vitl.sh
# Data: LLaVA-1.5 pretrain (blip_laion_cc_sbu_558k) and finetune (llava_v1_5_mix665k) sets,
# prepared as described in the TinyLLaVA Factory README.
# NOTE: OpenELM uses the Llama-2 tokenizer. meta-llama/Llama-2-7b-hf is gated, so the default is
# an ungated repo whose tokenizer.model is byte-identical.
set -e

PRETRAIN_JSON=${PRETRAIN_JSON:-/data/llava/text_files/blip_laion_cc_sbu_558k.json}
PRETRAIN_IMAGES=${PRETRAIN_IMAGES:-/data/llava/llava_pretrain/images}
FINETUNE_JSON=${FINETUNE_JSON:-/data/llava/text_files/llava_v1_5_mix665k.json}
FINETUNE_IMAGES=${FINETUNE_IMAGES:-/data/llava}
OUT=${OUT:-./checkpoints}
GPUS=${GPUS:-localhost:0,1,2,3}
PORT=${PORT:-29503}
TOKENIZER=${TOKENIZER:-hf-internal-testing/llama-tokenizer}
NGPU=${NGPU:-4}                      # must match GPUS; keeps the global batch at 4-GPU size

LLM=apple/OpenELM-450M-Instruct
VT=openai/clip-vit-large-patch14     # 224 px, the encoder AdPO/FARE fine-tune
CN=mlp2x_gelu
MAXLEN=2048
PRE_DIR=$OUT/tinyllava-openelm450m-clipL14-pretrain
FT_DIR=$OUT/tinyllava-openelm450m-clipL14-finetune

# gradient accumulation that gives the same global batch as 4 GPUs x 2 (pretrain 512, finetune 128)
(( 8 % NGPU == 0 )) || { echo "NGPU must be 1, 2, 4 or 8"; exit 1; }
ACCUM=$((8 / NGPU))

if [ -f $PRE_DIR/connector/pytorch_model.bin ]; then
  echo "pretrain already done: $PRE_DIR"
else
deepspeed --include $GPUS --master_port $PORT tinyllava/train/train.py \
  --deepspeed ./scripts/zero3.json \
  --data_path $PRETRAIN_JSON --image_folder $PRETRAIN_IMAGES \
  --is_multimodal True --conv_version pretrain \
  --model_name_or_path $LLM --vision_tower $VT --vision_tower2 "" \
  --connector_type $CN --mm_vision_select_layer -2 --image_aspect_ratio square \
  --fp16 True --tokenizer_name_or_path $TOKENIZER \
  --training_recipe common --tune_type_llm frozen --tune_type_vision_tower frozen \
  --tune_vision_tower_from_layer 0 --tune_type_connector full \
  --output_dir $PRE_DIR --num_train_epochs 1 \
  --per_device_train_batch_size 64 --gradient_accumulation_steps $ACCUM \
  --evaluation_strategy no --save_strategy steps --save_steps 24000 --save_total_limit 1 \
  --learning_rate 1e-3 --weight_decay 0. --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --logging_steps 10 --tf32 False --model_max_length $MAXLEN --gradient_checkpointing True \
  --dataloader_num_workers 8 --lazy_preprocess True --report_to tensorboard \
  --tokenizer_use_fast False --run_name tinyllava-openelm450m-clipL14-pretrain
fi

deepspeed --include $GPUS --master_port $PORT tinyllava/train/train.py \
  --deepspeed ./scripts/zero3.json \
  --data_path $FINETUNE_JSON --image_folder $FINETUNE_IMAGES \
  --is_multimodal True --conv_version llama \
  --model_name_or_path $LLM --vision_tower $VT --vision_tower2 "" \
  --connector_type $CN --mm_vision_select_layer -2 --image_aspect_ratio square \
  --fp16 True --tokenizer_name_or_path $TOKENIZER \
  --training_recipe common --tune_type_llm full --tune_type_vision_tower frozen \
  --tune_vision_tower_from_layer 0 --tune_type_connector full \
  --group_by_modality_length True --pretrained_model_path $PRE_DIR \
  --output_dir $FT_DIR --num_train_epochs 1 \
  --per_device_train_batch_size 16 --gradient_accumulation_steps $ACCUM \
  --evaluation_strategy no --save_strategy steps --save_steps 50000 --save_total_limit 1 \
  --learning_rate 2e-5 --weight_decay 0. --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --logging_steps 10 --tf32 False --model_max_length $MAXLEN --gradient_checkpointing True \
  --dataloader_num_workers 8 --lazy_preprocess True --report_to tensorboard \
  --tokenizer_use_fast False --run_name tinyllava-openelm450m-clipL14-finetune

echo "Proxy LVLM ready at $FT_DIR (pass it as --model_path to adpo.train)"
