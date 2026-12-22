#!/bin/bash
# Recover the scores of caption eval jobs that failed at SPICE (see scripts/rescore_captions.py).
# Light (a few seconds per job), so it runs on the login node:  bash scripts/slurm/rescore.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
activate "$ENV_EVAL"
nice -n 19 python "$REPO/scripts/rescore_captions.py" "$DATA" "$REPO"/logs/slurm/eval-*.out
