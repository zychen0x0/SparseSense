#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-stage1}"  # "stage1" (AV2-mini + Stage 1 -> shutdown) or "all" (AV2-mini + Stage 1 + Stage 2 -> shutdown) or "stage2"
cd /root/autodl-tmp/SparseSense
mkdir -p work_dirs ckpt
MASTER_LOG="/root/autodl-tmp/SparseSense/work_dirs/pipeline_master.log"

log_msg() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

auto_poweroff() {
    local rc=$?
    log_msg "=== Pipeline exiting (code=$rc). Triggering AutoDL container shutdown in 25s so ZERO idle GPU fee is charged ==="
    if [ -f /tmp/NO_AUTO_SHUTDOWN ]; then
        log_msg "[SKIP SHUTDOWN] /tmp/NO_AUTO_SHUTDOWN flag detected."
        return
    fi
    sync
    sleep 25
    /usr/bin/shutdown || /sbin/shutdown -h now || shutdown || true
}
trap auto_poweroff EXIT

log_msg "=== SparseSense RTX PRO 6000 Auto-Pipeline (MODE=$MODE) Started on $(hostname) ==="
nvidia-smi | tee -a "$MASTER_LOG"

# 1. Verify all 850 AV2 scenes (133,618 lidar sweeps + 935,289 camera jpgs) are intact
STATUS=$(/root/miniconda3/bin/python - <<'PY'
import os, shutil
used_gib = shutil.disk_usage('/root/autodl-tmp').used / (1024**3)
tot_l, tot_c, n_val, n_tr = 0, 0, 0, 0
for sp in ['val', 'train']:
    root = f'/root/autodl-tmp/data/av2/{sp}'
    if not os.path.isdir(root):
        continue
    scs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if sp == 'val':
        n_val = len(scs)
    else:
        n_tr = len(scs)
    for s in scs:
        ld = os.path.join(root, s, 'sensors/lidar')
        cd = os.path.join(root, s, 'sensors/cameras')
        if os.path.isdir(ld):
            tot_l += sum(1 for x in os.listdir(ld) if x.endswith('.feather'))
        if os.path.isdir(cd):
            for r in os.listdir(cd):
                if r.startswith('ring_'):
                    rp = os.path.join(cd, r)
                    if os.path.isdir(rp):
                        tot_c += sum(1 for x in os.listdir(rp) if x.endswith('.jpg'))
ready = (n_val == 150 and n_tr == 700 and tot_l >= 133618 and tot_c >= 935289)
print(f"{1 if ready else 0}|val={n_val}/150,train={n_tr}/700,lidar={tot_l}/133618,cams={tot_c}/935289,used={used_gib:.1f}GiB")
PY
)
IS_READY="${STATUS%%|*}"
DETAIL="${STATUS#*|}"
log_msg "[Dataset Check] $DETAIL"
if [ "$IS_READY" != "1" ]; then
    log_msg "[ERROR] Dataset check incomplete: $DETAIL"
    exit 1
fi

# 2. Prepare nuImages R50+FPN Pretrain (strict 90s cap so slow CDN never wastes GPU billing; clean ResNet-50 fallback)
if [ ! -f ckpt/nuimages_htc_r50_fpn.pth ]; then
    log_msg ">>> Step 0: Attempting fast download of nuImages HTC ResNet-50 + FPN (90s cap)..."
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true
    timeout 90 /root/miniconda3/bin/python tools/prepare_nuimages_pretrain.py \
        --out ckpt/nuimages_htc_r50_fpn.pth 2>&1 | tee -a "$MASTER_LOG" || {
        rm -f ckpt/nuimages_htc_r50_fpn.pth.raw_download ckpt/nuimages_htc_r50_fpn.pth.tmp
        log_msg "[WARN] nuImages CDN slow/unreachable; falling back cleanly to local ckpt/resnet50-19c8e357.pth."
    }
fi

if [ "$MODE" = "stage1" ] || [ "$MODE" = "all" ]; then
    # 3. Phase 1: AV2-mini (2 Epochs) Smoke & Metric Verification (skip if already passed)
    if [ ! -f work_dirs/sparsesense_av2_3d_mini_pro6000/epoch_2.pth ]; then
        log_msg ">>> Phase 1: Launching AV2-mini (2 Epochs, BS=16) GPU Smoke & Metric Verification..."
        PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
            projects/configs/sparsesense_av2_3d_mini_pro6000.py 2>&1 | tee -a work_dirs/av2_mini_pro6000.log
        MINI_RC=${PIPESTATUS[0]}
        if [ "$MINI_RC" -ne 0 ]; then
            log_msg "[ERROR] AV2-mini exited with code $MINI_RC! Halting and shutting down."
            exit "$MINI_RC"
        fi
        log_msg ">>> Phase 1 PASSED (AV2-mini exit=0)!"
    else
        log_msg ">>> Phase 1 already passed (epoch_2.pth exists), skipping AV2-mini."
    fi

    # 4. Phase 2: Full Stage 1 (700 train / 150 val, 6 Epochs, BS=16, auto-resume safe)
    if [ ! -f work_dirs/sparsesense_av2_3d_stage1_pro6000/epoch_6.pth ]; then
        RESUME_ARG=""
        if [ -f work_dirs/sparsesense_av2_3d_stage1_pro6000/last_checkpoint ]; then
            RESUME_ARG="--resume auto"
            log_msg ">>> Resuming Stage 1 from existing last_checkpoint..."
        else
            log_msg ">>> Launching Full Stage 1 (6 Epochs, BS=16)..."
        fi
        PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
            projects/configs/sparsesense_av2_3d_stage1_pro6000.py $RESUME_ARG 2>&1 | tee -a work_dirs/stage1_pro6000.log
        S1_RC=${PIPESTATUS[0]}
        if [ "$S1_RC" -ne 0 ]; then
            log_msg "[ERROR] Stage 1 exited with code $S1_RC."
            exit "$S1_RC"
        fi
    fi
    log_msg ">>> Phase 2 COMPLETED SUCCESSFULLY (Stage 1 6 Epochs)!"
fi

if [ "$MODE" = "stage2" ] || [ "$MODE" = "all" ]; then
    # 5. Phase 3: Full Stage 2 (3-Head Joint Training with 13D Grade-Aware Motion Prediction, 4 Epochs)
    if [ ! -f work_dirs/sparsesense_av2_3d_stage2_pro6000/epoch_4.pth ]; then
        RESUME_S2=""
        if [ -f work_dirs/sparsesense_av2_3d_stage2_pro6000/last_checkpoint ]; then
            RESUME_S2="--resume auto"
            log_msg ">>> Resuming Stage 2 from existing last_checkpoint..."
        else
            log_msg ">>> Launching Full Stage 2 (4 Epochs, BS=16, loading best Stage 1 weights)..."
        fi
        PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
            projects/configs/sparsesense_av2_3d_stage2_pro6000.py $RESUME_S2 2>&1 | tee -a work_dirs/stage2_pro6000.log
        S2_RC=${PIPESTATUS[0]}
        if [ "$S2_RC" -ne 0 ]; then
            log_msg "[ERROR] Stage 2 exited with code $S2_RC."
            exit "$S2_RC"
        fi
    fi
    log_msg ">>> Phase 3 COMPLETED SUCCESSFULLY (Stage 2 4 Epochs)!"
fi

log_msg "=== Requested training mode ($MODE) completed cleanly! ==="
exit 0
