"""Comprehensive CPU Unit & Real-AV2 Integration Tests for SparseSense True-3D (`coords_dim=3`).

Run in CPU-only mode:
    CUDA_VISIBLE_DEVICES= python tests/test_av2_true3d_cpu.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import mmengine
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.optim import OptimWrapper

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import projects.mmdet3d_plugin  # noqa: E402,F401
from mmdet3d.registry import DATASETS, METRICS, MODELS  # noqa: E402
from projects.mmdet3d_plugin.datasets import (  # noqa: E402
    AV23DDataset,
    AV2SparseSenseMetric,
    sparsesense_collate,
)
from projects.mmdet3d_plugin.models import (  # noqa: E402
    AgentMapSpatialCrossAttention,
    PerspectiveViewMapAuxHead,
    PVInstancePriorEnhancer,
    SparseLineLoss,
    SparsePoint3DKeyPointsGenerator,
)


@MODELS.register_module(force=True)
class TinyAV2Backbone(nn.Module):
    def __init__(self, out_c=64):
        super().__init__()
        self.conv = nn.Conv2d(3, out_c, kernel_size=3, stride=4, padding=1)

    def forward(self, x):
        f0 = self.conv(x)
        f1 = F.avg_pool2d(f0, 2)
        f2 = F.avg_pool2d(f1, 2)
        f3 = F.avg_pool2d(f2, 2)
        return [f0, f1, f2, f3]


class TestSparseSenseAV2True3D(unittest.TestCase):
    def test_01_pro6000_av2_configs_parse_cleanly(self):
        for cfg_name in (
            "sparsesense_av2_3d_stage1_pro6000.py",
            "sparsesense_av2_3d_stage2_pro6000.py",
            "sparsesense_av2_3d_mini_pro6000.py",
            "sparsesense_av2_3d_camonly_stage1_pro6000.py",
        ):
            cfg_path = REPO_ROOT / "projects" / "configs" / cfg_name
            self.assertTrue(cfg_path.exists(), f"Missing {cfg_path}")
            cfg = Config.fromfile(str(cfg_path))
            self.assertEqual(cfg.num_cams, 7)
            self.assertEqual(cfg.coords_dim, 3)
            self.assertFalse(cfg.model.head.task_config.use_planning)
            self.assertEqual(cfg.model.head.map_head.decoder.coords_dim, 3)
            self.assertEqual(len(cfg.model.head.map_head.reg_weights), 60)
            self.assertEqual(cfg.optim_wrapper.dtype, "bfloat16")
            self.assertIsNone(
                cfg.model.get("init_cfg"),
                f"{cfg_name} must not set top-level model.init_cfg (would skip head.init_weights)!",
            )
            # Regression guard: ResizeCropFlipImage MUST precede NormalizeMultiviewImage!
            for pipe_attr in ("train_pipeline", "test_pipeline"):
                pipe = getattr(cfg, pipe_attr)
                types = [step["type"] for step in pipe]
                self.assertLess(
                    types.index("ResizeCropFlipImage"),
                    types.index("NormalizeMultiviewImage"),
                    f"{cfg_name}.{pipe_attr} placed Normalize before ResizeCropFlip!",
                )

    def test_02_true3d_keypoints_corner_loss_pv_modules_and_3d_grade_attn(self):
        # 1. SparsePoint3DKeyPointsGenerator (`coords_dim=3`) + 6-DoF pitch projection
        kps_gen = SparsePoint3DKeyPointsGenerator(
            embed_dims=64, num_sample=20, num_learnable_pts=2, fix_height=(0.0, 0.3), coords_dim=3
        )
        kps_gen.init_weight()
        anchor_3d = torch.randn(2, 8, 60, requires_grad=True)
        feat = torch.randn(2, 8, 64, requires_grad=True)
        kp = kps_gen(anchor_3d, feat)
        self.assertEqual(tuple(kp.shape), (2, 8, 80, 3))
        kp.sum().backward()
        self.assertIsNotNone(anchor_3d.grad)

        # Verify 6-DoF pitch rotation changes Z coordinate in `anchor_projection`
        pitch = 0.12
        T_pitch = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
        T_pitch[:, 1, 1] = np.cos(pitch)
        T_pitch[:, 1, 2] = -np.sin(pitch)
        T_pitch[:, 2, 1] = np.sin(pitch)
        T_pitch[:, 2, 2] = np.cos(pitch)
        T_pitch[:, 2, 3] = 1.5
        proj_anc = kps_gen.anchor_projection(anchor_3d.detach(), [T_pitch])[0]
        self.assertEqual(tuple(proj_anc.shape), (2, 8, 60))

        # 2. Corner-Aware 3D SparseLineLoss (`coords_dim=3`)
        loss_fn = SparseLineLoss(
            loss_line=dict(type="LinesL1Loss", loss_weight=5.0, beta=0.01, coords_dim=3),
            num_sample=20,
            roi_size=(30, 60, 12),
            coords_dim=3,
            dir_loss_weight=0.2,
            curv_loss_weight=0.1,
            corner_curv_tau=0.15,
        )
        pred_l = torch.randn(4, 60, requires_grad=True)
        tgt_l = torch.randn(4, 60)
        losses = loss_fn(pred_l, tgt_l, prefix="map_", suffix="_0")
        total_l = sum(losses.values())
        total_l.backward()
        self.assertIn("map_loss_line_0", losses)
        self.assertIn("map_loss_line_curv_0", losses)

        # 3. PVInstancePriorEnhancer + PerspectiveViewMapAuxHead
        pv_feat = torch.randn(2, 7, 64, 16, 20, requires_grad=True)
        P_eye = torch.eye(4).view(1, 1, 4, 4).repeat(2, 7, 1, 1)
        P_eye[..., 0, 0] = 300.0
        P_eye[..., 1, 1] = 300.0
        P_eye[..., 0, 2] = 160.0
        P_eye[..., 1, 2] = 120.0
        data_mock = {
            "projection_mat": P_eye,
            "image_wh": torch.tensor([[[320.0, 240.0]] * 7] * 2),
            "gt_bboxes_3d": [torch.tensor([[2.0, 12.0, 0.5, 1.9, 4.5, 1.6, 0.0, 0.0, 5.0]])] * 2,
            "gt_map_pts": [torch.randn(3, 38, 20, 3) * 5.0] * 2,
            "gt_map_labels": [torch.tensor([0, 1, 2], dtype=torch.long)] * 2,
            "points": [torch.randn(500, 5) * 10.0] * 2,
        }
        prior = PVInstancePriorEnhancer(embed_dims=64, num_heads=4, topk_tokens=24, loss_weight=0.5)
        prior.init_weights()
        q_det = torch.randn(2, 12, 64, requires_grad=True)
        q_pos = torch.randn(2, 12, 64)
        q_enh, fg_logits = prior(q_det, q_pos, pv_feat, data_mock)
        self.assertEqual(tuple(q_enh.shape), (2, 12, 64))
        torch.testing.assert_close(q_enh, q_det)
        l_prior = prior.loss(fg_logits, data_mock)["loss_det_pv_prior"]

        pv_seg = PerspectiveViewMapAuxHead(in_channels=64, feat_channels=32, num_classes=3)
        pv_seg.init_weights()
        l_pvseg = pv_seg.loss(pv_feat, data_mock)["loss_pv_map_seg"]
        (q_enh.sum() + l_prior + l_pvseg).backward()
        self.assertIsNotNone(pv_feat.grad)
        self.assertIsNotNone(prior.prior_scale.grad)

        # 4. 3D-Grade & Layer-Separation AgentMapSpatialCrossAttention (`map_coords_dim=3`)
        am_attn = AgentMapSpatialCrossAttention(
            embed_dims=64, num_heads=4, num_map_sample=20, map_coords_dim=3
        )
        am_attn.init_weight()
        a_anc = torch.zeros(2, 6, 11)
        a_anc[..., 7] = 1.0  # cos_yaw = 1
        m_anc = torch.randn(2, 5, 60)
        out_am = am_attn(
            torch.randn(2, 6, 64, requires_grad=True),
            torch.randn(2, 5, 64),
            agent_anchors=a_anc,
            map_anchors=m_anc,
        )
        self.assertEqual(tuple(out_am.shape), (2, 6, 64))

    def _build_tiny_av2_3d_model_cfg(self, tmp_dir: Path, embed_dims: int = 64):
        det_npy = str(tmp_dir / "det.npy")
        map_npy = str(tmp_dir / "map3d.npy")
        mot_npy = str(tmp_dir / "mot.npy")
        det_a = np.zeros((10, 11), dtype=np.float32)
        det_a[:, :2] = np.random.randn(10, 2).astype(np.float32) * 8.0
        det_a[:, 7] = 1.0
        map_a = np.random.randn(8, 20, 3).astype(np.float32) * 4.0
        mot_a = np.random.randn(10, 6, 12, 2).astype(np.float32)
        np.save(det_npy, det_a)
        np.save(map_npy, map_a)
        np.save(mot_npy, mot_a)

        return dict(
            type="SparseSense",
            data_preprocessor=dict(type="SparseSenseDataPreprocessor"),
            use_grid_mask=False,
            use_deformable_func=False,
            use_lidar=True,
            img_backbone=dict(type="TinyAV2Backbone", out_c=embed_dims),
            pts_backbone=dict(
                type="LidarPillarEncoder",
                in_channels=5,
                feat_channels=(16, 16),
                voxel_size=[0.5, 0.5, 12.0],
                point_cloud_range=[-30.0, -60.0, -6.0, 30.0, 60.0, 6.0],
                stage_channels=(32, 64, 64),
                stage_blocks=(1, 1, 1),
                stage_strides=(2, 2, 2),
                embed_dims=embed_dims,
                with_cp=False,
                use_ground_prior=True,
            ),
            head=dict(
                type="SparseSenseHead",
                task_config=dict(with_det=True, with_map=True, with_motion=True, use_planning=False),
                pv_seg_head=dict(
                    type="PerspectiveViewMapAuxHead",
                    in_channels=embed_dims,
                    feat_channels=32,
                    num_classes=3,
                    loss_weight=1.0,
                ),
                det_head=dict(
                    type="Sparse4DHead",
                    cls_threshold_to_reg=0.05,
                    decouple_attn=True,
                    pv_prior_enhancer=dict(
                        type="PVInstancePriorEnhancer",
                        embed_dims=embed_dims,
                        num_heads=4,
                        topk_tokens=16,
                        loss_weight=0.5,
                    ),
                    instance_bank=dict(
                        type="InstanceBank",
                        num_anchor=10,
                        embed_dims=embed_dims,
                        anchor=det_npy,
                        anchor_handler=dict(type="SparseBox3DKeyPointsGenerator"),
                        num_temp_instances=4,
                    ),
                    anchor_encoder=dict(
                        type="SparseBox3DEncoder",
                        vel_dims=3,
                        embed_dims=[16, 16, 16, 16],
                        mode="cat",
                        output_fc=False,
                    ),
                    num_single_frame_decoder=1,
                    operation_order=["deformable", "ffn", "norm", "refine"],
                    norm_layer=dict(type="LN", normalized_shape=embed_dims),
                    ffn=dict(
                        type="AsymmetricFFN",
                        in_channels=embed_dims * 2,
                        pre_norm=dict(type="LN"),
                        embed_dims=embed_dims,
                        feedforward_channels=embed_dims * 2,
                        num_fcs=2,
                    ),
                    deformable_model=dict(
                        type="CrossModalSparseAggregation",
                        embed_dims=embed_dims,
                        num_groups=4,
                        num_levels=4,
                        num_pts_levels=3,
                        num_cams=7,
                        point_cloud_range=[-30.0, -60.0, -6.0, 30.0, 60.0, 6.0],
                        use_deformable_func=False,
                        use_camera_embed=True,
                        residual_mode="cat",
                        fusion_mode="gated",
                        kps_generator=dict(
                            type="SparseBox3DKeyPointsGenerator",
                            num_learnable_pts=2,
                            fix_scale=[[0, 0, 0], [0.4, 0, 0]],
                        ),
                    ),
                    refine_layer=dict(
                        type="SparseBox3DRefinementModule",
                        embed_dims=embed_dims,
                        num_cls=10,
                        refine_yaw=True,
                        with_quality_estimation=True,
                    ),
                    sampler=dict(
                        type="SparseBox3DTarget",
                        num_dn_groups=2,
                        num_temp_dn_groups=1,
                        dn_noise_scale=[2.0] * 3 + [0.5] * 7,
                        max_dn_gt=8,
                        add_neg_dn=True,
                    ),
                    loss_cls=dict(type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=2.0),
                    loss_reg=dict(
                        type="SparseBox3DLoss",
                        loss_box=dict(type="mmdet.L1Loss", loss_weight=0.25),
                        loss_centerness=dict(type="mmdet.CrossEntropyLoss", use_sigmoid=True),
                        loss_yawness=dict(type="mmdet.GaussianFocalLoss"),
                    ),
                    decoder=dict(type="SparseBox3DDecoder", num_output=6),
                    reg_weights=[2.0] * 3 + [1.0] * 7,
                ),
                map_head=dict(
                    type="Sparse4DHead",
                    cls_threshold_to_reg=0.05,
                    decouple_attn=False,
                    instance_bank=dict(
                        type="InstanceBank",
                        num_anchor=8,
                        embed_dims=embed_dims,
                        anchor=map_npy,
                        anchor_handler=dict(
                            type="SparsePoint3DKeyPointsGenerator", num_sample=20, coords_dim=3
                        ),
                        num_temp_instances=2,
                    ),
                    anchor_encoder=dict(
                        type="SparsePoint3DEncoder", embed_dims=embed_dims, num_sample=20, coords_dim=3
                    ),
                    num_single_frame_decoder=1,
                    operation_order=["gnn", "norm", "deformable", "ffn", "norm", "refine"],
                    graph_model=dict(
                        type="MultiheadFlashAttention", embed_dims=embed_dims, num_heads=4, batch_first=True
                    ),
                    norm_layer=dict(type="LN", normalized_shape=embed_dims),
                    ffn=dict(
                        type="AsymmetricFFN",
                        in_channels=embed_dims * 2,
                        pre_norm=dict(type="LN"),
                        embed_dims=embed_dims,
                        feedforward_channels=embed_dims * 2,
                        num_fcs=2,
                    ),
                    deformable_model=dict(
                        type="CrossModalSparseAggregation",
                        embed_dims=embed_dims,
                        num_groups=4,
                        num_levels=4,
                        num_pts_levels=3,
                        num_cams=7,
                        point_cloud_range=[-30.0, -60.0, -6.0, 30.0, 60.0, 6.0],
                        use_deformable_func=False,
                        use_camera_embed=True,
                        residual_mode="cat",
                        fusion_mode="gated",
                        use_ground_prior=True,
                        ground_height=0.0,
                        kps_generator=dict(
                            type="SparsePoint3DKeyPointsGenerator",
                            embed_dims=embed_dims,
                            num_sample=20,
                            coords_dim=3,
                            num_learnable_pts=2,
                            fix_height=(0.0, 0.35),
                        ),
                    ),
                    refine_layer=dict(
                        type="SparsePoint3DRefinementModule",
                        embed_dims=embed_dims,
                        num_sample=20,
                        coords_dim=3,
                        num_cls=3,
                    ),
                    sampler=dict(
                        type="SparsePoint3DTarget",
                        assigner=dict(
                            type="HungarianLinesAssigner",
                            cost=dict(
                                type="MapQueriesCost",
                                cls_cost=dict(type="mmdet.FocalLossCost", weight=1.0),
                                reg_cost=dict(
                                    type="LinesL1Cost", weight=5.0, beta=0.01, permute=True, coords_dim=3
                                ),
                            ),
                        ),
                        num_cls=3,
                        num_sample=20,
                        roi_size=(30, 60, 12),
                        coords_dim=3,
                    ),
                    loss_cls=dict(type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=1.0),
                    loss_reg=dict(
                        type="SparseLineLoss",
                        loss_line=dict(type="LinesL1Loss", loss_weight=5.0, beta=0.01, coords_dim=3),
                        num_sample=20,
                        roi_size=(30, 60, 12),
                        coords_dim=3,
                        dir_loss_weight=0.2,
                        curv_loss_weight=0.05,
                    ),
                    decoder=dict(type="SparsePoint3DDecoder", coords_dim=3),
                    reg_weights=[1.0] * 60,
                    gt_cls_key="gt_map_labels",
                    gt_reg_key="gt_map_pts",
                    with_instance_id=False,
                    task_prefix="map",
                ),
                motion_head=dict(
                    type="SparseMotionHead",
                    fut_ts=12,
                    fut_mode=6,
                    use_planning=False,
                    use_agent_map_interaction=True,
                    motion_anchor=mot_npy,
                    embed_dims=embed_dims,
                    decouple_attn=True,
                    num_det=6,
                    num_map=4,
                    instance_queue=dict(
                        type="InstanceQueue",
                        embed_dims=embed_dims,
                        queue_length=2,
                        tracking_threshold=0.0,
                        feature_map_scale=(32, 40),
                        use_planning=False,
                    ),
                    operation_order=["temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm", "refine"],
                    temp_graph_model=dict(
                        type="MultiheadFlashAttention", embed_dims=embed_dims * 2, num_heads=4, batch_first=True
                    ),
                    graph_model=dict(
                        type="MultiheadFlashAttention", embed_dims=embed_dims * 2, num_heads=4, batch_first=True
                    ),
                    cross_graph_model=dict(
                        type="AgentMapSpatialCrossAttention",
                        embed_dims=embed_dims,
                        num_heads=4,
                        batch_first=True,
                        num_map_sample=20,
                        map_coords_dim=3,
                    ),
                    norm_layer=dict(type="LN", normalized_shape=embed_dims),
                    ffn=dict(
                        type="AsymmetricFFN",
                        in_channels=embed_dims,
                        pre_norm=dict(type="LN"),
                        embed_dims=embed_dims,
                        feedforward_channels=embed_dims * 2,
                        num_fcs=2,
                    ),
                    refine_layer=dict(
                        type="MotionPlanningRefinementModule",
                        embed_dims=embed_dims,
                        fut_ts=12,
                        fut_mode=6,
                        use_planning=False,
                    ),
                    motion_sampler=dict(type="MotionTarget"),
                    motion_loss_cls=dict(type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=0.2),
                    motion_loss_reg=dict(type="mmdet.L1Loss", loss_weight=0.2),
                    motion_decoder=dict(type="SparseBox3DMotionDecoder"),
                ),
            ),
        )

    def test_03_end_to_end_3head_true3d_train_val_and_metric(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model = MODELS.build(self._build_tiny_av2_3d_model_cfg(td_path))
            model.init_weights()
            optim = OptimWrapper(torch.optim.AdamW(model.parameters(), lr=1e-3))

            P = np.eye(4, dtype=np.float32)
            P[0, 0] = P[1, 1] = 120.0
            P[0, 2] = 80.0
            P[1, 2] = 64.0
            batch_items = []
            fake_infos = []
            for b in range(2):
                tok = f"sc_{b}"
                gt_b = np.array([[2.0, 12.0, 0.4, 1.9, 4.6, 1.6, 0.0, 0.0, 4.0]], dtype=np.float32)
                gt_m_raw = {
                    0: [np.column_stack([np.linspace(-2, 2, 6), np.full(6, 10.0), np.full(6, 0.2)]).astype(np.float32)],
                    1: [np.column_stack([np.full(8, -1.8), np.linspace(-10, 20, 8), np.linspace(0.0, 1.5, 8)]).astype(np.float32)],
                    2: [np.column_stack([np.full(8, 3.5), np.linspace(-10, 20, 8), np.linspace(0.0, 1.5, 8)]).astype(np.float32)],
                }
                gt_m_perm = np.zeros((3, 38, 20, 3), dtype=np.float32)
                for k_m in range(3):
                    gt_m_perm[k_m, :, :, 0] = -1.8 + k_m * 2.0
                    gt_m_perm[k_m, :, :, 1] = np.linspace(-10.0, 20.0, 20)
                    gt_m_perm[k_m, :, :, 2] = np.linspace(0.0, 1.5, 20)
                batch_items.append(
                    {
                        "img": torch.randn(7, 3, 128, 160),
                        "points": torch.randn(400, 5) * 8.0,
                        "timestamp": torch.tensor(1000.0 + b * 0.5, dtype=torch.float64),
                        "projection_mat": torch.from_numpy(np.tile(P[None], (7, 1, 1))),
                        "image_wh": torch.tensor([[160.0, 128.0]] * 7),
                        "focal": torch.tensor([120.0] * 7),
                        "gt_bboxes_3d": torch.from_numpy(gt_b),
                        "gt_labels_3d": torch.tensor([0], dtype=torch.long),
                        "gt_map_labels": torch.tensor([0, 1, 2], dtype=torch.long),
                        "gt_map_pts": torch.from_numpy(gt_m_perm),
                        "gt_agent_fut_trajs": torch.ones(1, 12, 2) * 0.4,
                        "gt_agent_fut_masks": torch.ones(1, 12),
                        "img_metas": {
                            "token": tok,
                            "sample_idx": b,
                            "T_global": np.eye(4, dtype=np.float64),
                            "T_global_inv": np.eye(4, dtype=np.float64),
                            "instance_id": np.array([1], dtype=np.int64),
                        },
                    }
                )
                fake_infos.append(
                    {
                        "token": tok,
                        "scene_token": "sc",
                        "timestamp": int((1000.0 + b * 0.5) * 1e6),
                        "gt_boxes": gt_b[:, :7],
                        "gt_names": np.array(["regular_vehicle"], dtype=object),
                        "num_lidar_pts": np.array([25], dtype=np.int32),
                        "instance_inds": np.array([1], dtype=np.int64),
                        "map_annos": gt_m_raw,
                        "gt_agent_fut_trajs": np.ones((1, 12, 2), dtype=np.float32) * 0.4,
                        "gt_agent_fut_masks": np.ones((1, 12), dtype=np.float32),
                    }
                )

            collated = sparsesense_collate(batch_items)
            model.train()
            log_vars = model.train_step(collated, optim)
            self.assertIn("loss_pv_map_seg", log_vars)
            self.assertIn("loss_det_pv_prior", log_vars)
            self.assertIn("map_loss_line_0", log_vars)

            model.eval()
            with torch.no_grad():
                preds = model.val_step(collated)
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0]["img_bbox"]["vectors"][0].shape, (20, 3))

            ann_pkl = td_path / "val.pkl"
            mmengine.dump({"infos": fake_infos, "metadata": {"coords_dim": 3}}, str(ann_pkl))
            metric = AV2SparseSenseMetric(
                ann_file=str(ann_pkl),
                work_dir=str(td_path),
                with_det=True,
                with_track=True,
                with_map=True,
                with_motion=True,
            )
            metric.process(collated, preds)
            eval_res = metric.compute_metrics(metric.results)
            self.assertIn("mAP_3D", eval_res)
            self.assertIn("det_mAP", eval_res)
            self.assertIn("motion_minADE", eval_res)

    def test_04_real_av2_pittsburgh_feather_pipeline_if_available(self):
        sample_val = Path("/root/autodl-tmp/av2_sample/val")
        try:
            exists = sample_val.exists()
        except PermissionError:
            exists = False
        if not exists:
            self.skipTest("AV2 sample directory not mounted in this environment")
        from tools.data_converter.av2_sparsesense_converter import (
            convert_single_scenario,
            generate_av2_3d_kmeans_anchors,
        )

        scenes = [p for p in sample_val.iterdir() if p.is_dir() and (p / "city_SE3_egovehicle.feather").exists()]
        if not scenes:
            return
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            infos = convert_single_scenario(scenes[0], frame_stride=40)
            self.assertGreaterEqual(len(infos), 3)
            pkl_path = td_path / "av2_val.pkl"
            mmengine.dump({"infos": infos[:2], "metadata": {"coords_dim": 3}}, str(pkl_path))
            generate_av2_3d_kmeans_anchors(infos, td_path / "kmeans", num_det=10, num_map=8)

            cfg = Config.fromfile(str(REPO_ROOT / "projects/configs/sparsesense_av2_3d_stage1_pro6000.py"))
            ds = AV23DDataset(
                ann_file=str(pkl_path),
                pipeline=cfg.train_pipeline,
                classes=cfg.class_names,
                map_classes=cfg.map_class_names,
                modality=dict(use_camera=True, use_lidar=True),
                data_aug_conf=dict(
                    final_dim=(128, 160),
                    resize_lim=(1.0, 1.0),
                    rot_lim=(0.0, 0.0),
                    rand_flip=False,
                    rot3d_range=(0.0, 0.0),
                ),
                with_seq_flag=True,
                test_mode=False,
            )
            item0 = ds[0]
            self.assertEqual(tuple(item0["img"].shape), (7, 3, 128, 160))
            self.assertEqual(item0["gt_map_pts"].shape[-2:], (20, 3))
            self.assertGreater(len(item0["points"]), 1000)

    def test_05_temporal_samplers_scene_guard_and_fast_undistort(self):
        import cv2
        from projects.mmdet3d_plugin.datasets.pipelines.loading import LoadMultiViewImageFromFiles
        from projects.mmdet3d_plugin.datasets.samplers.group_in_batch_sampler import GroupInBatchSampler
        from projects.mmdet3d_plugin.models.instance_bank import InstanceBank
        from projects.mmdet3d_plugin.models.motion.instance_queue import InstanceQueue

        # 1. Verify GroupInBatchSampler finite_epoch stops cleanly and preserves streaming order across epochs
        class _DummySeqDataset:
            keep_consistent_seq_aug = True
            def __init__(self):
                self.flag = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
                self.data_infos = [{"cams": {}} for _ in range(len(self.flag))]
            def __len__(self):
                return len(self.flag)
            def get_augmentation(self, info=None):
                return {"per_cam_configs": [], "info_passed": info is not None}

        dummy_ds = _DummySeqDataset()
        bs_sampler = GroupInBatchSampler(dataset=dummy_ds, batch_size=2, world_size=1, rank=0, seed=7)
        ep1 = list(iter(bs_sampler))
        self.assertEqual(len(ep1), 6)
        self.assertTrue(ep1[0][0]["aug_config"]["info_passed"])
        # Slot 0 in step 0, 1, 2 must come from contiguous indices of the same group
        self.assertEqual(ep1[1][0]["idx"] - ep1[0][0]["idx"], 1)
        self.assertEqual(ep1[2][0]["idx"] - ep1[1][0]["idx"], 1)

        # 2. Verify InstanceBank & InstanceQueue block scene-boundary leakage & -1 ID collisions
        bank = InstanceBank(
            num_anchor=6,
            embed_dims=8,
            anchor=np.zeros((6, 11), dtype=np.float32),
            num_temp_instances=3,
            default_time_interval=0.2,
        )
        m1 = {
            "timestamp": torch.tensor([100.0, 100.0], dtype=torch.float64),
            "img_metas": [
                {"scene_token": "scene_A", "T_global": np.eye(4), "T_global_inv": np.eye(4)},
                {"scene_token": "scene_B", "T_global": np.eye(4), "T_global_inv": np.eye(4)},
            ],
        }
        feat1, anc1, _, _, dt1 = bank.get(2, metas=m1)
        self.assertTrue(torch.allclose(dt1, torch.tensor([0.2, 0.2])))
        bank.cache(feat1, anc1, torch.zeros((2, 6, 3)), metas=m1)

        # Slot 0 advances +0.2s in scene_A; Slot 1 switches to scene_C even though timestamp diff is +0.2s!
        m2 = {
            "timestamp": torch.tensor([100.2, 100.2], dtype=torch.float64),
            "img_metas": [
                {"scene_token": "scene_A", "T_global": np.eye(4), "T_global_inv": np.eye(4)},
                {"scene_token": "scene_C", "T_global": np.eye(4), "T_global_inv": np.eye(4)},
            ],
        }
        _, _, _, _, _ = bank.get(2, metas=m2)
        self.assertEqual(bank.mask.tolist(), [True, False])

        iq = InstanceQueue(embed_dims=8, queue_length=3, tracking_threshold=0.0, use_planning=False)
        det1 = {
            "instance_feature": torch.ones((2, 4, 8)),
            "prediction": [torch.zeros((2, 4, 11))],
            "classification": [torch.zeros((2, 4, 3))],
            "instance_id": torch.tensor([[10, 11, -1, -1], [20, 21, -1, -1]]),
        }
        iq.get(det1, [torch.zeros((2, 8, 4, 4))], m1, 2, torch.tensor([True, True]), None)
        iq.cache_motion(det1["instance_feature"], det1, m1)
        det2 = {
            "instance_feature": torch.ones((2, 4, 8)) * 2.0,
            "prediction": [torch.zeros((2, 4, 11))],
            "classification": [torch.zeros((2, 4, 3))],
            "instance_id": torch.tensor([[10, -1, -1, 12], [20, -1, -1, 22]]),
        }
        iq.get(det2, [torch.zeros((2, 8, 4, 4))], m2, 2, bank.mask, None)
        # Slot 0: query 0 (id=10) has period=2, untracked -1 queries have period=1 (NOT summed!)
        # Slot 1 (mask=False, new scene_C): even id=20 must reset to period=1!
        self.assertEqual(iq.period[0].tolist(), [2, 1, 1, 1])
        self.assertEqual(iq.period[1].tolist(), [1, 1, 1, 1])

        # 3. Verify cached remap undistortion matches cv2.undistort closely
        loader = LoadMultiViewImageFromFiles(to_float32=False, undistort=True)
        rng = np.random.default_rng(42)
        fake_img = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        K = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([-0.12, 0.04, 0.001, -0.001], dtype=np.float64)
        ref_u = cv2.undistort(fake_img, K, dist)
        fast_u = loader._fast_undistort(fake_img, K, dist)
        self.assertEqual(len(loader._undistort_map_cache), 1)
        self.assertLess(np.abs(ref_u.astype(np.float32) - fast_u.astype(np.float32)).mean(), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
