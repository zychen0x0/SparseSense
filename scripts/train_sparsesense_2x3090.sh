#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-projects/configs/sparsesense_r50_pointpillars_stage1_2x3090.py}
GPUS=${GPUS:-2}
PORT=${PORT:-29510}
EXTRA_ARGS=${@:2}

echo "[Safety Check] Inspecting GPU memory & active processes before launch..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
if nvidia-smi | grep -qi "laneloom"; then
    echo "[ABORT] Detected active LaneLoom process on GPU! Refusing to start training." >&2
    exit 1
fi

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
torchrun --nproc_per_node=${GPUS} --master_port=${PORT} \
    tools/train.py "${CONFIG}" --launcher pytorch ${EXTRA_ARGS}
