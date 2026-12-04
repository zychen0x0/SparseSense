#!/usr/bin/env bash
set -uo pipefail

cd /root/autodl-tmp/SparseSense
mkdir -p work_dirs ckpt
MASTER_LOG="/root/autodl-tmp/SparseSense/work_dirs/pipeline_master.log"

log_msg() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

log_msg "=== SparseSense RTX PRO 6000 Auto-Pipeline Started on $(hostname) ==="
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

# 2. Prepare nuImages 2D Detection + Semantic Segmentation Pretrained ResNet-50 + FPN Weights
log_msg ">>> Step 0: Preparing nuImages HTC ResNet-50 + FPN pretrained checkpoint..."
PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/prepare_nuimages_pretrain.py \
    --out ckpt/nuimages_htc_r50_fpn.pth 2>&1 | tee -a "$MASTER_LOG" || \
    log_msg "[WARN] nuImages pretrain download skipped; falling back to local ResNet-50 checkpoint."

# 3. Run Phase 1: AV2-mini (2 Epochs, BS=16, BF16 + TF32 + torch.compile) Smoke & Metric Verification
log_msg ">>> Phase 1: Launching AV2-mini (2 Epochs) GPU Smoke & Metric Verification..."
PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
    projects/configs/sparsesense_av2_3d_mini_pro6000.py 2>&1 | tee work_dirs/av2_mini_pro6000.log
MINI_RC=${PIPESTATUS[0]}

if [ "$MINI_RC" -ne 0 ]; then
    log_msg "[ERROR] AV2-mini exited with code $MINI_RC! Halting before full Stage 1."
    exit "$MINI_RC"
fi
log_msg ">>> Phase 1 PASSED (AV2-mini exit=0)! Seamlessly launching Phase 2: Full Stage 1 (6 Epochs)..."

# 4. Run Phase 2: Full Stage 1 (700 train / 150 val, 6 Epochs, BS=16, BF16 + TF32 + torch.compile)
PYTHONPATH=/root/autodl-tmp/SparseSense /root/miniconda3/bin/python tools/train.py \
    projects/configs/sparsesense_av2_3d_stage1_pro6000.py 2>&1 | tee work_dirs/stage1_pro6000.log
S1_RC=${PIPESTATUS[0]}

if [ "$S1_RC" -eq 0 ]; then
    log_msg ">>> Phase 2 COMPLETED SUCCESSFULLY (Stage 1 6 Epochs exit=0)!"
    log_msg ">>> Auto-shutting down AutoDL container in 30 seconds to stop GPU billing..."
    sync
    sleep 30
    /usr/bin/shutdown || /sbin/shutdown -h now || shutdown || true
else
    log_msg "[ERROR] Stage 1 exited with code $S1_RC."
    exit "$S1_RC"
fi
