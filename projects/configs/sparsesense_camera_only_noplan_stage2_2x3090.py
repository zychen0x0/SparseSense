# Camera-Only Planning-Free Baseline (EXP-00 / ABL-0) on MMEngine for Dual RTX 3090
_base_ = ["./sparsesense_r50_pointpillars_stage2_2x3090.py"]

embed_dims = 256
num_groups = 8

model = dict(
    use_lidar=False,
    pts_backbone=None,
    head=dict(
        det_head=dict(
            deformable_model=dict(
                fusion_mode="img_only",
                use_ground_prior=False,
                modality_drop_prob=0.0,
            ),
        ),
        map_head=dict(
            deformable_model=dict(
                fusion_mode="img_only",
                use_ground_prior=False,
                modality_drop_prob=0.0,
            ),
            loss_reg=dict(
                dir_loss_weight=0.0,
                curv_loss_weight=0.0,
            ),
        ),
        motion_head=dict(
            use_agent_map_interaction=False,
            num_map=10,
            cross_graph_model=dict(
                _delete_=True,
                type="MultiheadFlashAttention",
                embed_dims=embed_dims,
                num_heads=num_groups,
                batch_first=True,
                dropout=0.1,
            ),
        ),
    ),
)

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False,
)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True
)

cam_test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ResizeCropFlipImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="NuScenesSparse4DAdaptor"),
    dict(
        type="PackSparseSenseInputs",
        keys=["img", "timestamp", "projection_mat", "image_wh"],
        meta_keys=["T_global", "T_global_inv", "timestamp", "token", "sample_idx"],
    ),
]

train_dataloader = dict(dataset=dict(modality=input_modality))
val_dataloader = dict(
    dataset=dict(
        modality=input_modality,
        pipeline=cam_test_pipeline,
        eval_config=dict(modality=input_modality),
    )
)
test_dataloader = val_dataloader
val_evaluator = dict(
    dataset_cfg=dict(
        modality=input_modality,
        pipeline=cam_test_pipeline,
        eval_config=dict(modality=input_modality),
    )
)
test_evaluator = val_evaluator
load_from = None
