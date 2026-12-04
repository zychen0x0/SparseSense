#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-all}"  # "all" (AV2-mini + Stage 1 + Stage 2 + 1080p Demo -> shutdown), "stage1", or "stage2"
HOTFIX_DIR="/opt/sparsesense_hotfix"
mkdir -p /root/autodl-tmp
BOOT_LOG="/tmp/sparsesense_pipeline_boot.log"
MASTER_LOG="/tmp/sparsesense_pipeline_boot.log"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log_msg() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$msg"
    echo "$msg" >> "$BOOT_LOG"
    if [ "$MASTER_LOG" != "$BOOT_LOG" ] && [ -d "$(dirname "$MASTER_LOG")" ]; then
        echo "$msg" >> "$MASTER_LOG"
    fi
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
nvidia-smi | tee -a "$BOOT_LOG"

# 1. Wait for background data-disk clone (if running) & verify all 850 AV2 scenes + annotations
PREV_BYTES=0
STALL_COUNT=0
MAX_WAIT_CHECKS=160  # up to 120 minutes at 45s/check

for ((chk=1; chk<=MAX_WAIT_CHECKS; chk++)); do
    STATUS=$(/root/miniconda3/bin/python - <<'PY'
import os, shutil
used_bytes = shutil.disk_usage('/root/autodl-tmp').used
used_gib = used_bytes / (1024**3)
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

req_files = [
    '/root/autodl-tmp/SparseSense/data/infos/av2/av2_infos_train.pkl',
    '/root/autodl-tmp/SparseSense/data/infos/av2/av2_infos_val.pkl',
    '/root/autodl-tmp/SparseSense/data/infos/av2/av2_infos_mini_train.pkl',
    '/root/autodl-tmp/SparseSense/data/infos/av2/av2_infos_mini_val.pkl',
    '/root/autodl-tmp/SparseSense/data/infos/av2/kmeans/kmeans_av2_det_900.npy',
    '/root/autodl-tmp/SparseSense/data/infos/av2/kmeans/kmeans_av2_map3d_100.npy',
    '/root/autodl-tmp/SparseSense/data/infos/av2/kmeans/kmeans_av2_motion_6.npy',
]
files_ok = all(os.path.isfile(p) and os.path.getsize(p) > 1024 for p in req_files)
ready = (n_val == 150 and n_tr == 700 and tot_l >= 133618 and tot_c >= 935289 and files_ok)
print(f"{1 if ready else 0}|{used_bytes}|val={n_val}/150,train={n_tr}/700,lidar={tot_l}/133618,cams={tot_c}/935289,pkls={int(files_ok)},used={used_gib:.1f}GiB")
PY
    )
    IS_READY="${STATUS%%|*}"
    REST="${STATUS#*|}"
    CUR_BYTES="${REST%%|*}"
    DETAIL="${REST#*|}"

    if [ "$IS_READY" = "1" ]; then
        log_msg "[Dataset READY] $DETAIL"
        # Brief 15s settle pause after clone finishes writing final files
        if [ "$chk" -gt 1 ]; then
            sleep 15
        fi
        break
    fi

    if [ "$CUR_BYTES" -gt "$PREV_BYTES" ]; then
        STALL_COUNT=0
        PREV_BYTES="$CUR_BYTES"
    else
        STALL_COUNT=$((STALL_COUNT + 1))
    fi

    log_msg "[Waiting for Data Disk Clone #$chk] $DETAIL (stall=$STALL_COUNT/10)"
    if [ "$STALL_COUNT" -ge 10 ]; then
        log_msg "[ERROR] Data disk copy appears stalled for >7.5 minutes ($DETAIL). Exiting to prevent idle billing."
        exit 1
    fi
    sleep 45
done

if [ "$IS_READY" != "1" ]; then
    log_msg "[ERROR] Dataset did not become ready within timeout ($DETAIL)."
    exit 1
fi

# Switch master log into persistent work_dirs now that data disk clone is complete
cd /root/autodl-tmp/SparseSense
mkdir -p work_dirs ckpt
MASTER_LOG="/root/autodl-tmp/SparseSense/work_dirs/pipeline_master.log"
cat "$BOOT_LOG" >> "$MASTER_LOG"

# 1.5 Sync pre-staged hotfix git bundle & pre-downloaded nuImages backbone if present
if [ -f "$HOTFIX_DIR/ss_launch.bundle" ]; then
    log_msg ">>> Applying latest verified code bundle from $HOTFIX_DIR/ss_launch.bundle..."
    git fetch "$HOTFIX_DIR/ss_launch.bundle" feat/sparsesense-mmengine 2>&1 | tee -a "$MASTER_LOG"
    git checkout -B feat/sparsesense-mmengine FETCH_HEAD 2>&1 | tee -a "$MASTER_LOG"
    git reset --hard FETCH_HEAD 2>&1 | tee -a "$MASTER_LOG"
    log_msg ">>> Code synced to commit: $(git rev-parse --short HEAD)"
fi

if [ -f "$HOTFIX_DIR/nuimages_htc_r50_fpn.pth" ] && [ ! -f ckpt/nuimages_htc_r50_fpn.pth ]; then
    cp -f "$HOTFIX_DIR/nuimages_htc_r50_fpn.pth" ckpt/nuimages_htc_r50_fpn.pth
    log_msg ">>> Copied pre-staged ckpt/nuimages_htc_r50_fpn.pth from $HOTFIX_DIR."
fi

# 2. Prepare nuImages R50+FPN Pretrain if still absent (strict 90s cap; clean ResNet-50 fallback)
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
    # 3. Phase 1: AV2-mini (2 Epochs) Smoke & Metric Verification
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
        S2_LOAD_OPT=""
        if ! ls work_dirs/sparsesense_av2_3d_stage1_pro6000/best_av2_mAP_3D*.pth >/dev/null 2>&1; then
            S2_LOAD_OPT="--cfg-options load_from=work_dirs/sparsesense_av2_3d_stage1_pro6000/epoch_6.pth"
        fi
        RESUME_S2=""
        if [ -f work_dirs/sparsesense_av2_3d_stage2_pro6000/last_checkpoint ]; then
            RESUME_S2="--resume auto"
            log_msg ">>> Resuming Stage 2 from existing last_checkpoint..."
        else
            log_msg ">>> Launching Full Stage 2 (4 Epochs, BS=16, loading best Stage 1 weights)..."
        fi
        PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
            projects/configs/sparsesense_av2_3d_stage2_pro6000.py $RESUME_S2 $S2_LOAD_OPT 2>&1 | tee -a work_dirs/stage2_pro6000.log
        S2_RC=${PIPESTATUS[0]}
        if [ "$S2_RC" -ne 0 ]; then
            log_msg "[ERROR] Stage 2 exited with code $S2_RC."
            exit "$S2_RC"
        fi
    fi
    log_msg ">>> Phase 3 COMPLETED SUCCESSFULLY (Stage 2 4 Epochs)!"

    # 6. Phase 4: Render 1080p True-3D Model-Prediction Demo Videos (~5 min) before auto-shutdown!
    log_msg ">>> Phase 4: Rendering 1080p True-3D Model-Prediction Demo Videos (DEMO-01/02/03)..."
    S2_CKPT="work_dirs/sparsesense_av2_3d_stage2_pro6000/epoch_4.pth"
    if ls work_dirs/sparsesense_av2_3d_stage2_pro6000/best_av2_mAP_3D*.pth >/dev/null 2>&1; then
        S2_CKPT=$(ls -1 work_dirs/sparsesense_av2_3d_stage2_pro6000/best_av2_mAP_3D*.pth | tail -n 1)
    fi
    PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python \
        tools/visualization/render_pred_3d_demo_1080p.py \
        projects/configs/sparsesense_av2_3d_stage2_pro6000.py \
        "$S2_CKPT" \
        --out-dir work_dirs/demo_videos_1080p \
        --num-scenes 3 2>&1 | tee -a work_dirs/demo_render_1080p.log || {
        log_msg "[WARN] Demo video rendering returned non-zero; Stage 1 & Stage 2 checkpoints are safely saved."
    }
fi

log_msg "=== Requested training mode ($MODE) completed cleanly! ==="
exit 0
