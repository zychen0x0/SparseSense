# SparseSense-CamOnly (`EXP-00` / `DET-0`) 7-Camera Pure-Vision True-3D Baseline on Argoverse 2 (RTX PRO 6000)
# Strictly shares the EXACT SAME nuImages HTC ResNet-50 + FPN initialization, BS=16, AdamW lr=4.2e-4,
# clean undistort->resize->normalize pipeline, and long-tail loss schedule as SparseSense Stage 1 (`EXP-02`),
# disabling LiDAR (`use_lidar=False`), PV foreground ray prior (`pv_prior_enhancer=None`), and Z-Buffer `pv_seg`
# for 100% apples-to-apples thesis baseline & ablation comparison!

_base_ = ["./sparsesense_av2_3d_stage1_pro6000.py"]

model = dict(
    use_lidar=False,
    pts_backbone=None,
    head=dict(
        pv_seg_head=None,
        det_head=dict(
            pv_prior_enhancer=None,
            deformable_model=dict(
                fusion_mode="img_only",
                modality_drop_prob=0.0,
            ),
        ),
        map_head=dict(
            deformable_model=dict(
                fusion_mode="img_only",
                use_ground_prior=False,
                modality_drop_prob=0.0,
            ),
        ),
    ),
)

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=False, undistort=True),
    dict(type="ResizeCropFlipImage"),
    dict(
        type="NormalizeMultiviewImage",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
    dict(type="NuScenesSparse4DAdaptor"),
    dict(
        type="PackSparseSenseInputs",
        keys=["img", "timestamp", "projection_mat", "image_wh", "focal"],
        meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token", "sample_idx"],
    ),
]

val_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        modality=dict(use_camera=True, use_lidar=False),
    ),
)
test_dataloader = val_dataloader
