# SparseSense Stage 1 Config on Argoverse 2 Sensor True-3D (`coords_dim=3`) for RTX PRO 6000 (98GB)
# Tasks: 7-Camera + 5-Sweep 64-Beam LiDAR 3D Detection & Tracking + True-3D Online Vectorized Mapping (`mAP_3D`)
#        + Training-Only Perspective-View 2D Map Supervision (`pv_seg`) + 2D Foreground Prior Query (`pv_prior`)
# Planning Head / Ego Query / DPO: Disabled (`use_planning=False`)

default_scope = "mmdet3d"
custom_imports = dict(imports=["projects.mmdet3d_plugin"], allow_failed_imports=False)

# ================== Global Hyperparameters ==================
class_names = [
    "regular_vehicle",
    "large_vehicle",
    "bus",
    "truck",
    "vehicular_trailer",
    "pedestrian",
    "bicyclist",
    "motorcyclist",
    "construction_cone",
    "bollard",
]
map_class_names = ["ped_crossing", "divider", "boundary"]
num_classes = len(class_names)
num_map_classes = len(map_class_names)

num_cams = 7
coords_dim = 3
num_sample = 20
roi_size = (30, 60, 12)  # [-15m, +15m] X, [-30m, +30m] Y, [-6m, +6m] Z
point_cloud_range = [-56.0, -60.0, -6.0, 56.0, 60.0, 6.0]  # Full 360° 55m det + 60m map coverage (448x480 pillars)
ground_height = -0.34  # Empirical median road elevation in AV2 ego-base frame across 67,046 frames

embed_dims = 256
num_groups = 8
num_decoder = 6
num_single_frame_decoder = 1
num_single_frame_decoder_map = 1
use_deformable_func = True
strides = [4, 8, 16, 32]
num_levels = len(strides)
num_depth_layers = 3
drop_out = 0.1

import os as _os

input_shape = (640, 480)  # (W, H) unified across portrait `ring_front_center` & 6 surround cameras
batch_size_per_gpu = 16   # Single 98GB RTX PRO 6000 (~68 GiB VRAM at BS=16, matching 8x2 Global BS=16!)
num_epochs = 6            # Standard AV2 5Hz/10Hz perception & mapping schedule (MapTRv2 / MapQR / MV2DFusion)

data_root = "/root/autodl-tmp/data/av2/"
anno_root = "data/infos/av2/"

_nuim_ckpt = "ckpt/nuimages_htc_r50_fpn.pth"
_imnet_ckpt = "ckpt/resnet50-19c8e357.pth"
if not _os.path.isfile(_nuim_ckpt) and _os.path.isfile("/root/autodl-tmp/SparseSense/" + _nuim_ckpt):
    _nuim_ckpt = "/root/autodl-tmp/SparseSense/" + _nuim_ckpt
if not _os.path.isfile(_imnet_ckpt) and _os.path.isfile("/root/autodl-tmp/SparseSense/" + _imnet_ckpt):
    _imnet_ckpt = "/root/autodl-tmp/SparseSense/" + _imnet_ckpt
_has_nuim = _os.path.isfile(_nuim_ckpt)

# Gentle log-power long-tail positive box regression boost across AV2 10 classes
# [reg_veh, large_veh, bus, truck, trailer, ped, bicyclist, motorcyclist, cone, bollard]
cls_reg_boost = [1.00, 1.25, 1.30, 1.15, 1.50, 1.05, 1.35, 1.45, 1.10, 1.05]
# Rotational symmetry yaw mask for cylindrical classes (8: construction_cone, 9: bollard)
cls_wise_reg_weights = {
    8: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    9: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
}

task_config = dict(
    with_det=True,
    with_map=True,
    with_motion=False,
    use_planning=False,
)

# ================== Model Definition ==================
model = dict(
    type="SparseSense",
    data_preprocessor=dict(type="SparseSenseDataPreprocessor"),
    use_grid_mask=True,
    use_deformable_func=use_deformable_func,
    use_lidar=True,
    img_backbone=dict(
        type="mmdet.ResNet",
        depth=50,
        num_stages=4,
        frozen_stages=-1,
        norm_eval=False,
        style="pytorch",
        with_cp=False,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type="BN", requires_grad=True),
        init_cfg=(
            dict(type="Pretrained", checkpoint=_nuim_ckpt, prefix="img_backbone.")
            if _has_nuim
            else (dict(type="Pretrained", checkpoint=_imnet_ckpt) if _os.path.isfile(_imnet_ckpt) else None)
        ),
    ),
    img_neck=dict(
        type="mmdet.FPN",
        num_outs=num_levels,
        start_level=0,
        out_channels=embed_dims,
        add_extra_convs="on_output",
        relu_before_extra_convs=True,
        in_channels=[256, 512, 1024, 2048],
        init_cfg=dict(type="Pretrained", checkpoint=_nuim_ckpt, prefix="img_neck.") if _has_nuim else None,
    ),
    depth_branch=dict(
        type="DenseDepthNet",
        embed_dims=embed_dims,
        num_depth_layers=num_depth_layers,
        loss_weight=0.2,
    ),
    pts_backbone=dict(
        type="LidarPillarEncoder",
        in_channels=5,
        feat_channels=(64, 64),
        voxel_size=[0.25, 0.25, 12.0],
        point_cloud_range=point_cloud_range,
        stage_channels=(64, 128, 256),
        stage_blocks=(2, 2, 2),
        stage_strides=(2, 2, 2),
        embed_dims=embed_dims,
        with_cp=False,
        use_ground_prior=True,
        ground_height=ground_height,
    ),
    head=dict(
        type="SparseSenseHead",
        task_config=task_config,
        pv_seg_head=dict(
            type="PerspectiveViewMapAuxHead",
            in_channels=embed_dims,
            feat_channels=128,
            num_classes=num_map_classes,
            line_thickness=2,
            loss_weight=1.0,
        ),
        det_head=dict(
            type="Sparse4DHead",
            cls_threshold_to_reg=0.05,
            decouple_attn=True,
            compile_decoder_mlp=True,
            cls_pos_boost=cls_reg_boost,
            pv_prior_enhancer=dict(
                type="PVInstancePriorEnhancer",
                embed_dims=embed_dims,
                num_heads=num_groups,
                topk_tokens=128,
                loss_weight=0.5,
            ),
            instance_bank=dict(
                type="InstanceBank",
                num_anchor=900,
                embed_dims=embed_dims,
                anchor=anno_root + "kmeans/kmeans_av2_det_900.npy",
                anchor_handler=dict(type="SparseBox3DKeyPointsGenerator"),
                num_temp_instances=600,
                default_time_interval=0.2,
                confidence_decay=0.6,
                feat_grad=False,
            ),
            anchor_encoder=dict(
                type="SparseBox3DEncoder",
                vel_dims=3,
                embed_dims=[128, 32, 32, 64],
                mode="cat",
                output_fc=False,
                in_loops=1,
                out_loops=4,
            ),
            num_single_frame_decoder=num_single_frame_decoder,
            operation_order=(
                ["deformable", "ffn", "norm", "refine"] * num_single_frame_decoder
                + ["temp_gnn", "gnn", "norm", "deformable", "ffn", "norm", "refine"]
                * (num_decoder - num_single_frame_decoder)
            ),
            temp_graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=embed_dims * 2,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=embed_dims * 2,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            norm_layer=dict(type="LN", normalized_shape=embed_dims),
            ffn=dict(
                type="AsymmetricFFN",
                in_channels=embed_dims * 2,
                pre_norm=dict(type="LN"),
                embed_dims=embed_dims,
                feedforward_channels=embed_dims * 4,
                num_fcs=2,
                ffn_drop=drop_out,
                act_cfg=dict(type="ReLU", inplace=True),
            ),
            deformable_model=dict(
                type="CrossModalSparseAggregation",
                embed_dims=embed_dims,
                num_groups=num_groups,
                num_levels=num_levels,
                num_pts_levels=3,
                num_cams=num_cams,
                point_cloud_range=point_cloud_range,
                fusion_mode="gated",
                use_ground_prior=False,
                ground_height=ground_height,
                modality_drop_prob=0.05,
                attn_drop=0.15,
                use_deformable_func=use_deformable_func,
                use_camera_embed=True,
                residual_mode="cat",
                kps_generator=dict(
                    type="SparseBox3DKeyPointsGenerator",
                    num_learnable_pts=6,
                    fix_scale=[
                        [0, 0, 0],
                        [0.45, 0, 0],
                        [-0.45, 0, 0],
                        [0, 0.45, 0],
                        [0, -0.45, 0],
                        [0, 0, 0.45],
                        [0, 0, -0.45],
                    ],
                ),
            ),
            refine_layer=dict(
                type="SparseBox3DRefinementModule",
                embed_dims=embed_dims,
                num_cls=num_classes,
                refine_yaw=True,
                with_quality_estimation=True,
            ),
            sampler=dict(
                type="SparseBox3DTarget",
                num_dn_groups=5,
                num_temp_dn_groups=3,
                dn_noise_scale=[2.0] * 3 + [0.5] * 7,
                max_dn_gt=32,
                add_neg_dn=True,
                cls_weight=2.0,
                box_weight=0.25,
                reg_weights=[2.0] * 3 + [0.5] * 3 + [0.0] * 4,
                cls_wise_reg_weights=cls_wise_reg_weights,
            ),
            loss_cls=dict(
                type="mmdet.FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=2.0,
            ),
            loss_reg=dict(
                type="SparseBox3DLoss",
                loss_box=dict(type="mmdet.L1Loss", loss_weight=0.25),
                loss_centerness=dict(type="mmdet.CrossEntropyLoss", use_sigmoid=True),
                loss_yawness=dict(type="mmdet.GaussianFocalLoss"),
                cls_allow_reverse=[8, 9],
                cls_reg_boost=cls_reg_boost,
            ),
            decoder=dict(type="SparseBox3DDecoder"),
            reg_weights=[2.0] * 3 + [1.0] * 7,
        ),
        map_head=dict(
            type="Sparse4DHead",
            cls_threshold_to_reg=0.05,
            decouple_attn=False,
            compile_decoder_mlp=True,
            instance_bank=dict(
                type="InstanceBank",
                num_anchor=100,
                embed_dims=embed_dims,
                anchor=anno_root + "kmeans/kmeans_av2_map3d_100.npy",
                anchor_handler=dict(
                    type="SparsePoint3DKeyPointsGenerator",
                    num_sample=num_sample,
                    coords_dim=coords_dim,
                ),
                num_temp_instances=35,
                default_time_interval=0.2,
                confidence_decay=0.6,
                feat_grad=True,
            ),
            anchor_encoder=dict(
                type="SparsePoint3DEncoder",
                embed_dims=embed_dims,
                num_sample=num_sample,
                coords_dim=coords_dim,
            ),
            num_single_frame_decoder=num_single_frame_decoder_map,
            operation_order=(
                ["gnn", "norm", "deformable", "ffn", "norm", "refine"] * num_single_frame_decoder_map
                + ["temp_gnn", "gnn", "norm", "deformable", "ffn", "norm", "refine"]
                * (num_decoder - num_single_frame_decoder_map)
            ),
            temp_graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=embed_dims,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            graph_model=dict(
                type="MultiheadFlashAttention",
                embed_dims=embed_dims,
                num_heads=num_groups,
                batch_first=True,
                dropout=drop_out,
            ),
            norm_layer=dict(type="LN", normalized_shape=embed_dims),
            ffn=dict(
                type="AsymmetricFFN",
                in_channels=embed_dims * 2,
                pre_norm=dict(type="LN"),
                embed_dims=embed_dims,
                feedforward_channels=embed_dims * 4,
                num_fcs=2,
                ffn_drop=drop_out,
                act_cfg=dict(type="ReLU", inplace=True),
            ),
            deformable_model=dict(
                type="CrossModalSparseAggregation",
                embed_dims=embed_dims,
                num_groups=num_groups,
                num_levels=num_levels,
                num_pts_levels=3,
                num_cams=num_cams,
                point_cloud_range=point_cloud_range,
                fusion_mode="gated",
                use_ground_prior=True,
                ground_height=ground_height,
                modality_drop_prob=0.05,
                attn_drop=0.15,
                use_deformable_func=use_deformable_func,
                use_camera_embed=True,
                residual_mode="cat",
                kps_generator=dict(
                    type="SparsePoint3DKeyPointsGenerator",
                    embed_dims=embed_dims,
                    num_sample=num_sample,
                    coords_dim=coords_dim,
                    num_learnable_pts=3,
                    fix_height=(0.0, 0.35, -0.35),
                    ground_height=ground_height,
                ),
            ),
            refine_layer=dict(
                type="SparsePoint3DRefinementModule",
                embed_dims=embed_dims,
                num_sample=num_sample,
                coords_dim=coords_dim,
                num_cls=num_map_classes,
            ),
            sampler=dict(
                type="SparsePoint3DTarget",
                assigner=dict(
                    type="HungarianLinesAssigner",
                    cost=dict(
                        type="MapQueriesCost",
                        cls_cost=dict(type="mmdet.FocalLossCost", weight=1.0),
                        reg_cost=dict(
                            type="LinesL1Cost",
                            weight=10.0,
                            beta=0.01,
                            permute=True,
                            coords_dim=coords_dim,
                        ),
                    ),
                ),
                num_cls=num_map_classes,
                num_sample=num_sample,
                roi_size=roi_size,
                coords_dim=coords_dim,
            ),
            loss_cls=dict(
                type="mmdet.FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0,
            ),
            loss_reg=dict(
                type="SparseLineLoss",
                loss_line=dict(
                    type="LinesL1Loss",
                    loss_weight=10.0,
                    beta=0.01,
                    coords_dim=coords_dim,
                ),
                num_sample=num_sample,
                roi_size=roi_size,
                coords_dim=coords_dim,
                dir_loss_weight=0.25,
                curv_loss_weight=0.08,
                corner_curv_tau=0.15,
            ),
            decoder=dict(type="SparsePoint3DDecoder", coords_dim=coords_dim),
            reg_weights=[1.0, 1.0, 1.5] * num_sample,
            gt_cls_key="gt_map_labels",
            gt_reg_key="gt_map_pts",
            gt_id_key="map_instance_id",
            with_instance_id=False,
            task_prefix="map",
        ),
    ),
)

# ================== Data Pipelines ==================
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)
data_aug_conf = dict(
    final_dim=(input_shape[1], input_shape[0]),  # (fH=480, fW=640)
    resize_lim=(0.94, 1.06),
    rot_lim=(-3.0, 3.0),
    rand_flip=True,
    rot3d_range=(-0.3925, 0.3925),
)

train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=False, undistort=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(
        type="LoadPointsFromMultiSweeps",
        sweeps_num=4,
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
        remove_close=True,
        close_radius=1.4,
    ),
    dict(type="ResizeCropFlipImage"),
    dict(
        type="MultiScaleDepthMapGenerator",
        downsample=strides[:num_depth_layers],
    ),
    dict(type="BBoxRotation"),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(
        type="CircleObjectRangeFilter",
        class_dist_thred=[55.0] * 5 + [42.0] * 3 + [35.0] * 2,
    ),
    dict(type="InstanceNameFilter", classes=class_names),
    dict(type="PointsRangeFilter", point_cloud_range=point_cloud_range),
    dict(
        type="VectorizeMap",
        roi_size=roi_size,
        simplify=False,
        normalize=False,
        sample_num=num_sample,
        coords_dim=coords_dim,
        permute=True,
    ),
    dict(type="NuScenesSparse4DAdaptor"),
    dict(
        type="PackSparseSenseInputs",
        keys=[
            "img",
            "points",
            "timestamp",
            "projection_mat",
            "image_wh",
            "gt_depth",
            "focal",
            "gt_bboxes_3d",
            "gt_labels_3d",
            "gt_map_labels",
            "gt_map_pts",
            "gt_agent_fut_trajs",
            "gt_agent_fut_masks",
        ],
        meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "sample_idx"],
    ),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=False, undistort=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(
        type="LoadPointsFromMultiSweeps",
        sweeps_num=4,
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
        remove_close=True,
        close_radius=1.4,
        test_mode=True,
    ),
    dict(type="ResizeCropFlipImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PointsRangeFilter", point_cloud_range=point_cloud_range),
    dict(type="NuScenesSparse4DAdaptor"),
    dict(
        type="PackSparseSenseInputs",
        keys=[
            "img",
            "points",
            "timestamp",
            "projection_mat",
            "image_wh",
            "focal",
        ],
        meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token", "sample_idx"],
    ),
]

train_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=12,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    batch_sampler=dict(type="GroupInBatchSampler"),
    collate_fn=dict(type="sparsesense_collate"),
    dataset=dict(
        type="AV23DDataset",
        data_root=data_root,
        ann_file=anno_root + "av2_infos_train.pkl",
        pipeline=train_pipeline,
        classes=class_names,
        map_classes=map_class_names,
        modality=dict(use_camera=True, use_lidar=True),
        data_aug_conf=data_aug_conf,
        sequences_split_num=2,
        with_seq_flag=True,
        keep_consistent_seq_aug=True,
        test_mode=False,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(
        type="SequenceDistributedSampler",
        shuffle=False,
        round_up=True,
    ),
    collate_fn=dict(type="sparsesense_collate"),
    dataset=dict(
        type="AV23DDataset",
        data_root=data_root,
        ann_file=anno_root + "av2_infos_val.pkl",
        pipeline=test_pipeline,
        classes=class_names,
        map_classes=map_class_names,
        modality=dict(use_camera=True, use_lidar=True),
        data_aug_conf=data_aug_conf,
        sequences_split_num=1,
        with_seq_flag=True,
        test_mode=True,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="AV2SparseSenseMetric",
    ann_file=anno_root + "av2_infos_val.pkl",
    with_det=True,
    with_track=True,
    with_map=True,
    with_motion=False,
)
test_evaluator = val_evaluator

# ================== Optimizer & BF16 AMP on RTX PRO 6000 Blackwell ==================
optim_wrapper = dict(
    type="AmpOptimWrapper",
    dtype="bfloat16",
    optimizer=dict(type="AdamW", lr=4.2e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=0.25)}),
    clip_grad=dict(max_norm=25.0, norm_type=2),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=1.0 / 3.0, by_epoch=False, begin=0, end=350),
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=num_epochs,
        by_epoch=True,
        eta_min=4e-6,
    ),
]

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=num_epochs, val_interval=2)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=3, save_best="av2/mAP_3D", rule="greater"),
)
auto_scale_lr = dict(enable=True, base_batch_size=16)
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="nccl"),
)
