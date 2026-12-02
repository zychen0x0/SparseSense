#!/usr/bin/env bash
# Selective Argoverse 2 Sensor Dataset Downloader (`s5cmd`) for AutoDL SSD
# Automatically EXCLUDES unused `test/` split and `stereo_front_*` cameras (~360GB saved -> ~480GB total!).
#
# Usage:
#   bash scripts/download_av2_slim.sh --mode mini --out-dir /root/autodl-tmp/data/av2
#   bash scripts/download_av2_slim.sh --mode full --out-dir /root/autodl-tmp/data/av2

set -euo pipefail

MODE="mini"
OUT_DIR="/root/autodl-tmp/data/av2"
WORKERS=32

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --workers) WORKERS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo || true
fi

if ! command -v s5cmd >/dev/null 2>&1; then
    echo "Installing s5cmd v2.2.2..."
    curl -fSL -o /tmp/s5cmd.tar.gz https://github.com/peak/s5cmd/releases/download/v2.2.2/s5cmd_2.2.2_Linux-64bit.tar.gz
    tar -xzf /tmp/s5cmd.tar.gz -C /usr/local/bin s5cmd
    chmod +x /usr/local/bin/s5cmd
fi

download_split() {
    local split="$1"
    local max_n="$2"
    mkdir -p "${OUT_DIR}/${split}"
    echo "Listing scenes in s3://argoverse/datasets/av2/sensor/${split}/ ..."
    local scenes
    if [[ "${max_n}" -gt 0 ]]; then
        scenes=$(s5cmd --no-sign-request ls "s3://argoverse/datasets/av2/sensor/${split}/" | awk '/DIR/{print $2}' | head -n "${max_n}")
    else
        scenes=$(s5cmd --no-sign-request ls "s3://argoverse/datasets/av2/sensor/${split}/" | awk '/DIR/{print $2}')
    fi

    local count=0
    local total
    total=$(echo "${scenes}" | wc -l)
    for sc in ${scenes}; do
        count=$((count + 1))
        sc_id=$(basename "${sc}")
        echo "[${split} ${count}/${total}] Syncing ${sc_id} (7 ring cameras + 64-beam LiDAR + 3D map)..."
        mkdir -p "${OUT_DIR}/${split}/${sc_id}"
        s5cmd --no-sign-request --numworkers "${WORKERS}" sync \
            --exclude "*stereo_front_*" \
            "s3://argoverse/datasets/av2/sensor/${split}/${sc_id}/*" \
            "${OUT_DIR}/${split}/${sc_id}/"
    done
}

if [[ "${MODE}" == "mini" ]]; then
    download_split "train" 20
    download_split "val" 8
elif [[ "${MODE}" == "full" ]]; then
    download_split "train" 0
    download_split "val" 0
else
    echo "Unsupported --mode ${MODE} (use 'mini' or 'full')"
    exit 1
fi

echo "Done! Disk usage under ${OUT_DIR}:"
du -sh "${OUT_DIR}"/*
