#!/bin/bash
# Once, on the login node after setup_env.sh: download models (datasets are not downloaded).
# The default TOKENIZER is gated: accept its licence on huggingface.co, then log in with
#   source scripts/slurm/config.sh && $ENV_TRAIN/bin/huggingface-cli login
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
hf() { "$ENV_TRAIN/bin/huggingface-cli" download "$@" --exclude "*.msgpack" "*.h5" "*.ot" "rust_model*" >/dev/null && echo "ok  $1"; }
hf openai/clip-vit-large-patch14
hf openai/clip-vit-large-patch14-336
hf apple/OpenELM-450M-Instruct
hf liuhaotian/llava-v1.5-7b
"$ENV_TRAIN/bin/huggingface-cli" download "$TOKENIZER" --include "token*" "special*" "config.json" >/dev/null && echo "ok  $TOKENIZER"
"$ENV_EVAL/bin/python" -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')" && echo "ok  open_clip ViT-L-14"

# FARE checkpoints released by the authors (links from the RobustVLM README)
mkdir -p "$FARE_DIR"
get() { [ -s "$FARE_DIR/$1" ] || { curl -fL "$2" -o "$FARE_DIR/$1.part" && mv "$FARE_DIR/$1.part" "$FARE_DIR/$1"; }; echo "ok  $1"; }
get fare_eps_2.pt https://nc.mlcloud.uni-tuebingen.de/index.php/s/d83Lqm8Jpowxp4m/download/fare_eps_2.pt
get fare_eps_4.pt https://nc.mlcloud.uni-tuebingen.de/index.php/s/jnQ2qmp9tst8kyQ/download/fare_eps_4.pt
