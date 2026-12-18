#!/bin/bash
# Once, on the login node (needs internet):  bash scripts/slurm/setup_env.sh [train|eval|all]
# Creates two environments, because TinyLLaVA and RobustVLM need different transformers.
# TORCH_INDEX must not be newer than the driver's "CUDA Version" in nvidia-smi.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
WHAT=${1:-all}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}   # or .../whl/cu118
mkdir -p "$WORK/envs" "$XDG_CACHE_HOME"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}   # large wheels on slow links; if a download fails, just run again

# uv brings its own Python, so the server's Python version does not matter
if ! command -v uv >/dev/null 2>&1; then
  export UV_INSTALL_DIR="$WORK/envs/bin" UV_NO_MODIFY_PATH=1
  [ -x "$UV_INSTALL_DIR/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$UV_INSTALL_DIR:$PATH"
fi

clone() {  # clone <url> <dir> <commit>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$2" fetch origin
  [ "$(git -C "$2" rev-parse HEAD)" = "$(git -C "$2" rev-parse "$3^{commit}")" ] || git -C "$2" checkout -q "$3"
}

if [ "$WHAT" = train ] || [ "$WHAT" = all ]; then
  clone https://github.com/TinyLLaVA/TinyLLaVA_Factory "$TINYLLAVA" 6c57c267383837d5fdbf1f8b943f2c00b680cefc
  [ -d "$ENV_TRAIN" ] || uv venv --python 3.10 "$ENV_TRAIN"
  export VIRTUAL_ENV="$ENV_TRAIN"
  uv pip install torch==2.2.2 torchvision==0.17.2 --index-url "$TORCH_INDEX"
  uv pip install -r "$REPO/requirements.txt"
  uv pip install --no-deps -e "$TINYLLAVA"
  (cd "$REPO" && "$ENV_TRAIN/bin/python" - <<'PY'
import torch, transformers
assert torch.__version__.startswith("2.2.2"), torch.__version__
assert transformers.__version__ == "4.40.1", transformers.__version__
import tinyllava.train.train, tinyllava.model.load_model, adpo.train  # noqa: every import must work
print("train env ok: torch", torch.__version__, "cuda", torch.version.cuda)
PY
  "$ENV_TRAIN/bin/python" -m pytest -q tests)
fi

if [ "$WHAT" = eval ] || [ "$WHAT" = all ]; then
  clone https://github.com/chs20/RobustVLM "$ROBUSTVLM" 63e0ef7ed901065763cc2834776b8e5dd2bfdd72
  [ -d "$ENV_EVAL" ] || uv venv --python 3.10 "$ENV_EVAL"
  export VIRTUAL_ENV="$ENV_EVAL"
  uv pip install "setuptools<70" wheel
  # git dependencies as zip files of the same commits: cloning all of transformers often times out
  # pycocotools 2.0.7 instead of 2.0.6: has a wheel, so no C compiler is needed
  sed -E 's#git\+https://github.com/([^@ ]+)@([0-9a-f]{40})#https://github.com/\1/archive/\2.zip#; s#\.git/archive/#/archive/#; s/^pycocotools==2\.0\.6$/pycocotools==2.0.7/' \
    "$ROBUSTVLM/requirements.txt" > "$WORK/envs/robustvlm-requirements.txt"
  uv pip install -r "$WORK/envs/robustvlm-requirements.txt"
  (cd "$ROBUSTVLM" && "$ENV_EVAL/bin/python" -m vlm_eval.run_evaluation --help >/dev/null)
  echo "eval env ok"
  command -v java >/dev/null 2>&1 || echo "WARNING: no java here. CIDEr (COCO, Flickr30k) needs it on the compute nodes; see 'module avail java'."
fi
