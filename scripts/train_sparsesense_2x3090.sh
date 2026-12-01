#!/usr/bin/env bash
# Dual RTX 3090 launcher for SparseSense (Stage 1 / Stage 2 / Mini Debug)
set -euo pipefail

STAGE=${1:-mini}

case "${STAGE}" in
  mini)
    bash ./tools/dist_train.sh projects/configs/sparsesense_mini_debug_2x3090.py 2 --deterministic
    ;;
  stage1)
    bash ./tools/dist_train.sh projects/configs/sparsesense_r50_pointpillars_stage1_2x3090.py 2 --deterministic
    ;;
  stage2)
    bash ./tools/dist_train.sh projects/configs/sparsesense_r50_pointpillars_stage2_2x3090.py 2 --deterministic
    ;;
  *)
    echo "Usage: bash scripts/train_sparsesense_2x3090.sh [mini|stage1|stage2]"
    exit 1
    ;;
esac
