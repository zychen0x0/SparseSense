# SparseSense Stage 2 (Det + Track + Map + Motion, Planning-Free) for Dual RTX 3090 (2x24GB)
_base_ = ["./sparsesense_r50_pointpillars_stage1_2x3090.py"]

version = "trainval"
length = {"trainval": 28130, "mini": 323}
num_gpus = 2
batch_size = 2
cumulative_iters = 4
num_iters_per_epoch = int(length[version] // (num_gpus * batch_size))
num_epochs = 16
checkpoint_epoch_interval = 4

embed_dims = 256
num_groups = 8
drop_out = 0.1
fut_ts = 12
fut_mode = 6
queue_length = 4
decouple_attn_motion = True

checkpoint_config = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval
)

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
            motion_anchor=f"data/kmeans/kmeans_motion_{fut_mode}.npy",
            embed_dims=embed_dims,
            decouple_attn=decouple_attn_motion,
            use_planning=False,
            use_agent_map_interaction=True,
            instance_queue=dict(
                type="InstanceQueue",
                embed_dims=embed_dims,
                queue_length=queue_length,
                tracking_threshold=0.2,
                use_planning=False,
            ),
            operation_order=(
                [
                    "temp_gnn",
                    "gnn",
                    "norm",
                    "cross_gnn",
                    "norm",
                    "ffn",
                    "norm",
                ]
                * 3
                + ["refine"]
            ),
            temp_graph_model=dict(
                type="MultiheadAttention",
                embed_dims=embed_dims if not decouple_attn_motion else embed_dims * 2,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=embed_dims if not decouple_attn_motion else embed_dims * 2,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            cross_graph_model=dict(
                type="AgentMapSpatialCrossAttention",
                embed_dims=embed_dims,
                num_heads=num_groups,
                dropout=drop_out,
                batch_first=True,
                num_map_sample=20,
            ),
            norm_layer=dict(type="LN", normalized_shape=embed_dims),
            ffn=dict(
                type="AsymmetricFFN",
                in_channels=embed_dims,
                pre_norm=dict(type="LN"),
                embed_dims=embed_dims,
                feedforward_channels=embed_dims * 2,
                num_fcs=2,
                ffn_drop=drop_out,
                act_cfg=dict(type="ReLU", inplace=True),
            ),
            refine_layer=dict(
                type="MotionPlanningRefinementModule",
                embed_dims=embed_dims,
                fut_ts=fut_ts,
                fut_mode=fut_mode,
                use_planning=False,
            ),
            motion_sampler=dict(type="MotionTarget"),
            motion_loss_cls=dict(
                type="FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.2,
            ),
            motion_loss_reg=dict(type="L1Loss", loss_weight=0.2),
            motion_decoder=dict(type="SparseBox3DMotionDecoder"),
            num_det=50,
            num_map=32,
        ),
    )
)

optimizer = dict(
    type="AdamW",
    lr=1.5e-4,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys={
            "img_backbone": dict(lr_mult=0.1),
            "pts_backbone": dict(lr_mult=0.5),
        }
    ),
)

runner = dict(
    type="IterBasedRunner",
    max_iters=num_iters_per_epoch * num_epochs,
)

eval_mode = dict(
    with_det=True,
    with_tracking=True,
    with_map=True,
    with_motion=True,
    with_planning=False,
    tracking_threshold=0.2,
    motion_threshhold=0.2,
)
evaluation = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval,
    eval_mode=eval_mode,
)

load_from = "work_dirs/sparsesense_r50_pointpillars_stage1_2x3090/latest.pth"
