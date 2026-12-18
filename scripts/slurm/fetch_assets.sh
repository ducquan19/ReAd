#!/bin/bash
# Once, on the login node after setup_env.sh: download models (datasets are not downloaded).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
hf() { "$ENV_TRAIN/bin/huggingface-cli" download "$@" --exclude "*.msgpack" "*.h5" "*.ot" "rust_model*" >/dev/null; echo "ok  $1"; }
hf openai/clip-vit-large-patch14
hf openai/clip-vit-large-patch14-336
hf apple/OpenELM-450M-Instruct
hf liuhaotian/llava-v1.5-7b
# one command per line, not "cmd && echo": set -e ignores a failure on the left of &&
"$ENV_TRAIN/bin/huggingface-cli" download "$TOKENIZER" --include "token*" "special*" "config.json" >/dev/null
echo "ok  $TOKENIZER"
"$ENV_EVAL/bin/python" -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')"
echo "ok  open_clip ViT-L-14"

# FARE checkpoints released by the authors. The download links in the RobustVLM README point to a
# university server that some networks cannot reach, so use the authors' Hugging Face repos.
mkdir -p "$FARE_DIR"
fare() {  # fare <2|4>
  local out="$FARE_DIR/fare_eps_$1.pt" full
  if [ ! -s "$out" ]; then
    full=$("$ENV_TRAIN/bin/huggingface-cli" download "chs20/fare$1-clip" open_clip_pytorch_model.bin | tail -1)
    "$ENV_EVAL/bin/python" "$REPO/scripts/extract_fare.py" "$full" "$out"
  fi
  echo "ok  $out"
}
fare 2
fare 4
echo "all assets are ready"
