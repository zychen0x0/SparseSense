# SparseSense Stage 2 Full-Stack True-3D Config on Argoverse 2 for RTX PRO 6000 (98GB)
# Tasks: 3D Detection & Tracking + True-3D Online Mapping (`coords_dim=3`) + 3D-Grade-Aware Motion Prediction
# Planning Head / Ego Query / DPO: Disabled (`use_planning=False`)

_base_ = ["./sparsesense_av2_3d_stage1_pro6000.py"]

num_epochs = 4
fut_ts = 12
fut_mode = 6
anno_root = "data/infos/av2/"

task_config = dict(
    with_det=True,
    with_map=True,
    with_motion=True,
    use_planning=False,
)

model = dict(
    head=dict(
        task_config=task_config,
        motion_head=dict(
            type="SparseMotionHead",
            fut_ts=fut_ts,
            fut_mode=fut_mode,
            use_planning=False,
            use_agent_map_interaction=True,
            motion_anchor=anno_root + "kmeans/kmeans_av2_motion_6.npy",
            embed_dims=256,
            decouple_attn=True,
            num_det=50,
            num_map=15,
            instance_queue=dict(
                type="InstanceQueue",
                embed_dims=256,
                queue_length=4,
                tracking_threshold=0.2,
                feature_map_scale=(480 // 4, 640 // 4),
                use_planning=False,
            ),
            operation_order=(
                ["temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm", "refine"] * 3
            ),
            temp_graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1,
            ),
            graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1,
            ),
            cross_graph_model=dict(
                type="AgentMapSpatialCrossAttention",
                embed_dims=256,
                num_heads=8,
                dropout=0.1,
                batch_first=True,
                num_map_sample=20,
                map_coords_dim=3,
            ),
            norm_layer=dict(type="LN", normalized_shape=256),
            ffn=dict(
                type="AsymmetricFFN",
                in_channels=256,
                pre_norm=dict(type="LN"),
                embed_dims=256,
                feedforward_channels=1024,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type="ReLU", inplace=True),
            ),
            refine_layer=dict(
                type="MotionPlanningRefinementModule",
                embed_dims=256,
                fut_ts=fut_ts,
                fut_mode=fut_mode,
                use_planning=False,
            ),
            motion_sampler=dict(type="MotionTarget"),
            motion_loss_cls=dict(
                type="mmdet.FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.2,
            ),
            motion_loss_reg=dict(type="mmdet.L1Loss", loss_weight=0.2),
            motion_decoder=dict(type="SparseBox3DMotionDecoder"),
        ),
    )
)

val_evaluator = dict(
    type="AV2SparseSenseMetric",
    ann_file=anno_root + "av2_infos_val.pkl",
    with_det=True,
    with_track=True,
    with_map=True,
    with_motion=True,
)
test_evaluator = val_evaluator

param_scheduler = [
    dict(type="LinearLR", start_factor=1.0 / 3.0, by_epoch=False, begin=0, end=300),
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=num_epochs,
        by_epoch=True,
        eta_min=3e-6,
    ),
]
import glob as _glob
import os as _os

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=num_epochs, val_interval=1)
_s1_dir = "work_dirs/sparsesense_av2_3d_stage1_pro6000"
_best_cands = sorted(_glob.glob(_os.path.join(_s1_dir, "best_av2_mAP_3D*.pth")))
load_from = _best_cands[-1] if _best_cands else _os.path.join(_s1_dir, "epoch_6.pth")
