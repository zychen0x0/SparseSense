"""CPU static checks and MMEngine integration unit tests for SparseSense (zero GPU required).

Run inside the SparseSense MMEngine CPU container:
    CUDA_VISIBLE_DEVICES= python tests/test_sparsesense_cpu.py
"""

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mmengine  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.optim import OptimWrapper  # noqa: E402
from mmengine.runner import Runner  # noqa: E402
import projects.mmdet3d_plugin  # noqa: E402,F401
from mmdet3d.registry import (  # noqa: E402
    DATA_SAMPLERS,
    DATASETS,
    METRICS,
    MODELS,
    TASK_UTILS,
    TRANSFORMS,
)

from projects.mmdet3d_plugin.datasets import (  # noqa: E402
    NuScenes3DDataset,
    NuScenesSparseSenseMetric,
    sparsesense_collate,
)
from projects.mmdet3d_plugin.datasets.pipelines import (  # noqa: E402
    BBoxRotation,
    LoadPointsFromMultiSweeps,
    NuScenesSparse4DAdaptor,
    PackSparseSenseInputs,
    PointsRangeFilter,
)
from projects.mmdet3d_plugin.models import (  # noqa: E402
    AgentMapSpatialCrossAttention,
    CrossModalSparseAggregation,
    LidarPillarEncoder,
    LidarSparseVoxelEncoder,
    LinesL1Loss,
    MultiheadFlashAttention,
    SparseDrive,
    SparseDriveHead,
    SparseLineLoss,
    SparseMotionHead,
    SparseSense,
    SparseSenseDataPreprocessor,
    SparseSenseHead,
)
from tools.convert_sparsedrive_ckpt import convert_sparsedrive_state_dict  # noqa: E402


@MODELS.register_module(force=True)
class TinyImgBackbone(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.stem = nn.Conv2d(3, c, kernel_size=3, stride=4, padding=1)

    def forward(self, x):
        f0 = self.stem(x)
        f1 = F.avg_pool2d(f0, 2)
        f2 = F.avg_pool2d(f1, 2)
        f3 = F.avg_pool2d(f2, 2)
        return [f0, f1, f2, f3]


class TestSparseSenseMMEngineStaticAndConfigs(unittest.TestCase):
    def test_all_python_files_parse_and_zero_legacy_mmcv1_imports(self):
        py_files = []
        for folder in ("projects", "tools", "tests"):
            root = REPO_ROOT / folder
            if root.exists():
                py_files.extend(root.rglob("*.py"))
        self.assertGreater(len(py_files), 25)
        forbidden = (
            "from mmcv.runner",
            "import mmcv.runner",
            "from mmcv.parallel",
            "import mmcv.parallel",
            "DataContainer",
        )
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))
            if path.name == "test_sparsesense_cpu.py":
                continue
            for token in forbidden:
                self.assertNotIn(
                    token,
                    src,
                    f"Legacy OpenMMLab 1.x symbol `{token}` found in {path}",
                )

    def test_dual_3090_mmengine_configs_invariants(self):
        cfg_dir = REPO_ROOT / "projects" / "configs"
        expected = [
            "sparsesense_r50_pointpillars_stage1_2x3090.py",
            "sparsesense_r50_pointpillars_stage2_2x3090.py",
            "sparsesense_r50_second_stage2_2x3090.py",
            "sparsesense_camera_only_noplan_stage2_2x3090.py",
            "sparsesense_mini_debug_2x3090.py",
        ]
        for fname in expected:
            cfg = Config.fromfile(str(cfg_dir / fname))
            self.assertEqual(cfg.default_scope, "mmdet3d", fname)
            self.assertEqual(cfg.optim_wrapper.type, "AmpOptimWrapper", fname)
            self.assertEqual(cfg.optim_wrapper.accumulative_counts, 4, fname)
            self.assertEqual(cfg.train_dataloader.batch_size, 2, fname)
            self.assertEqual(
                cfg.train_dataloader.batch_sampler.type, "GroupInBatchSampler", fname
            )
            self.assertEqual(
                cfg.val_dataloader.sampler.type, "SequenceDistributedSampler", fname
            )
            self.assertEqual(
                cfg.train_dataloader.collate_fn.type, "sparsesense_collate", fname
            )
            self.assertEqual(
                cfg.val_evaluator.type, "NuScenesSparseSenseMetric", fname
            )
            self.assertTrue(cfg.model.img_backbone.with_cp, fname)
            self.assertFalse(cfg.model.head.task_config.use_planning, fname)
            self.assertFalse(cfg.eval_mode.with_planning, fname)
            self.assertFalse(cfg.train_dataloader.dataset.with_planning_gt, fname)

            if "camera_only" in fname:
                self.assertFalse(cfg.model.use_lidar, fname)
                self.assertIsNone(cfg.model.pts_backbone, fname)
            else:
                self.assertTrue(cfg.model.use_lidar, fname)
                self.assertTrue(cfg.model.pts_backbone.with_cp, fname)
                self.assertEqual(
                    cfg.model.head.det_head.deformable_model.fusion_mode, "gated"
                )
                self.assertTrue(
                    cfg.model.head.map_head.deformable_model.use_ground_prior
                )
                self.assertGreater(
                    cfg.model.head.map_head.loss_reg.dir_loss_weight, 0.0
                )
                self.assertGreater(
                    cfg.model.head.map_head.loss_reg.curv_loss_weight, 0.0
                )

            if "stage2" in fname or "mini_debug" in fname:
                self.assertTrue(cfg.model.head.task_config.with_motion, fname)
                self.assertFalse(cfg.model.head.motion_head.use_planning, fname)


class TestSparseSenseMMEngineModulesCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def _build_tiny_model_cfg(self, tmpdir: str, embed_dims: int = 64):
        det_anchors = np.zeros((10, 11), dtype=np.float32)
        det_anchors[:, 3:6] = np.log([2.0, 4.5, 1.6])
        det_anchors[:, 7] = 1.0
        map_anchors = np.zeros((6, 20 * 2), dtype=np.float32)
        for i in range(6):
            map_anchors[i, 1::2] = np.linspace(-10, 10, 20)
        motion_anchors = np.zeros((10, 6, 12, 2), dtype=np.float32)

        det_npy = os.path.join(tmpdir, "det.npy")
        map_npy = os.path.join(tmpdir, "map.npy")
        mot_npy = os.path.join(tmpdir, "mot.npy")
        np.save(det_npy, det_anchors)
        np.save(map_npy, map_anchors)
        np.save(mot_npy, motion_anchors)

        return dict(
            type="SparseSense",
            data_preprocessor=dict(type="SparseSenseDataPreprocessor"),
            use_grid_mask=False,
            use_deformable_func=False,
            use_lidar=True,
            img_backbone=dict(type="TinyImgBackbone", c=embed_dims),
            pts_backbone=dict(
                type="LidarPillarEncoder",
                in_channels=5,
                feat_channels=(16, 16),
                voxel_size=[0.45, 0.45, 8.0],
                point_cloud_range=[-57.6, -57.6, -5.0, 57.6, 57.6, 3.0],
                stage_channels=(32, 64, 64),
                stage_blocks=(1, 1, 1),
                stage_strides=(2, 2, 2),
                embed_dims=embed_dims,
                with_cp=False,
                use_ground_prior=True,
            ),
            head=dict(
                type="SparseSenseHead",
                task_config=dict(
                    with_det=True,
                    with_map=True,
                    with_motion=True,
                    use_planning=False,
                ),
                det_head=dict(
                    type="Sparse4DHead",
                    cls_threshold_to_reg=0.05,
                    decouple_attn=True,
                    instance_bank=dict(
                        type="InstanceBank",
                        num_anchor=10,
                        embed_dims=embed_dims,
                        anchor=det_npy,
                        anchor_handler=dict(type="SparseBox3DKeyPointsGenerator"),
                        num_temp_instances=4,
                        confidence_decay=0.6,
                        feat_grad=False,
                    ),
                    anchor_encoder=dict(
                        type="SparseBox3DEncoder",
                        vel_dims=3,
                        embed_dims=[32, 8, 8, 16],
                        mode="cat",
                        output_fc=False,
                        in_loops=1,
                        out_loops=2,
                    ),
                    num_single_frame_decoder=1,
                    operation_order=["gnn", "norm", "deformable", "ffn", "norm", "refine"],
                    graph_model=dict(
                        type="MultiheadFlashAttention",
                        embed_dims=embed_dims * 2,
                        num_heads=4,
                        batch_first=True,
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
                        num_cams=6,
                        use_deformable_func=False,
                        use_camera_embed=True,
                        residual_mode="cat",
                        fusion_mode="gated",
                        use_ground_prior=False,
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
                    sampler=dict(type="SparseBox3DTarget"),
                    loss_cls=dict(
                        type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=2.0
                    ),
                    loss_reg=dict(
                        type="SparseBox3DLoss",
                        loss_box=dict(type="mmdet.L1Loss", loss_weight=0.25),
                        loss_centerness=dict(
                            type="mmdet.CrossEntropyLoss", use_sigmoid=True
                        ),
                        loss_yawness=dict(type="mmdet.GaussianFocalLoss"),
                    ),
                    decoder=dict(type="SparseBox3DDecoder", num_output=5),
                    reg_weights=[2.0] * 3 + [1.0] * 7,
                ),
                map_head=dict(
                    type="Sparse4DHead",
                    cls_threshold_to_reg=0.05,
                    decouple_attn=False,
                    instance_bank=dict(
                        type="InstanceBank",
                        num_anchor=6,
                        embed_dims=embed_dims,
                        anchor=map_npy,
                        anchor_handler=dict(type="SparsePoint3DKeyPointsGenerator"),
                        num_temp_instances=2,
                        confidence_decay=0.6,
                        feat_grad=True,
                    ),
                    anchor_encoder=dict(
                        type="SparsePoint3DEncoder",
                        embed_dims=embed_dims,
                        num_sample=20,
                    ),
                    num_single_frame_decoder=1,
                    operation_order=["gnn", "norm", "deformable", "ffn", "norm", "refine"],
                    graph_model=dict(
                        type="MultiheadFlashAttention",
                        embed_dims=embed_dims,
                        num_heads=4,
                        batch_first=True,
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
                        num_cams=6,
                        use_deformable_func=False,
                        use_camera_embed=True,
                        residual_mode="cat",
                        fusion_mode="gated",
                        use_ground_prior=True,
                        kps_generator=dict(
                            type="SparsePoint3DKeyPointsGenerator",
                            embed_dims=embed_dims,
                            num_sample=20,
                            num_learnable_pts=2,
                            fix_height=(0, 0.5),
                            ground_height=-1.84023,
                        ),
                    ),
                    refine_layer=dict(
                        type="SparsePoint3DRefinementModule",
                        embed_dims=embed_dims,
                        num_sample=20,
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
                                    type="LinesL1Cost",
                                    weight=10.0,
                                    beta=0.01,
                                    permute=True,
                                ),
                            ),
                        ),
                        num_cls=3,
                        num_sample=20,
                        roi_size=(30, 60),
                    ),
                    loss_cls=dict(
                        type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=1.0
                    ),
                    loss_reg=dict(
                        type="SparseLineLoss",
                        loss_line=dict(
                            type="LinesL1Loss", loss_weight=10.0, beta=0.01
                        ),
                        num_sample=20,
                        roi_size=(30, 60),
                        dir_loss_weight=0.5,
                        curv_loss_weight=0.5,
                    ),
                    decoder=dict(type="SparsePoint3DDecoder"),
                    reg_weights=[1.0] * 40,
                    gt_cls_key="gt_map_labels",
                    gt_reg_key="gt_map_pts",
                    gt_id_key="map_instance_id",
                    with_instance_id=False,
                    task_prefix="map",
                ),
                motion_head=dict(
                    type="SparseMotionHead",
                    fut_ts=12,
                    fut_mode=6,
                    motion_anchor=mot_npy,
                    embed_dims=embed_dims,
                    decouple_attn=True,
                    use_planning=False,
                    use_agent_map_interaction=True,
                    instance_queue=dict(
                        type="InstanceQueue",
                        embed_dims=embed_dims,
                        queue_length=3,
                        tracking_threshold=0.2,
                        use_planning=False,
                    ),
                    operation_order=[
                        "temp_gnn",
                        "gnn",
                        "norm",
                        "cross_gnn",
                        "norm",
                        "ffn",
                        "norm",
                        "refine",
                    ],
                    temp_graph_model=dict(
                        type="MultiheadAttention",
                        embed_dims=embed_dims * 2,
                        num_heads=4,
                        batch_first=True,
                    ),
                    graph_model=dict(
                        type="MultiheadFlashAttention",
                        embed_dims=embed_dims * 2,
                        num_heads=4,
                        batch_first=True,
                    ),
                    cross_graph_model=dict(
                        type="AgentMapSpatialCrossAttention",
                        embed_dims=embed_dims,
                        num_heads=4,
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
                    ),
                    refine_layer=dict(
                        type="MotionPlanningRefinementModule",
                        embed_dims=embed_dims,
                        fut_ts=12,
                        fut_mode=6,
                        use_planning=False,
                    ),
                    motion_sampler=dict(type="MotionTarget"),
                    motion_loss_cls=dict(
                        type="mmdet.FocalLoss", use_sigmoid=True, loss_weight=0.2
                    ),
                    motion_loss_reg=dict(type="mmdet.L1Loss", loss_weight=0.2),
                    motion_decoder=dict(type="SparseBox3DMotionDecoder"),
                    num_det=5,
                    num_map=4,
                ),
            ),
        )

    def test_lidar_pillar_and_voxel_encoders_with_ground_prior(self):
        pc_range = [-57.6, -57.6, -5.0, 57.6, 57.6, 3.0]
        pts_ground = torch.zeros(200, 5)
        pts_ground[:, 0] = torch.linspace(-10.0, 10.0, 200)
        pts_ground[:, 1] = torch.linspace(-20.0, 20.0, 200)
        pts_ground[:, 2] = -1.84
        pts_ground[:, 3] = 220.0

        pts_curb = torch.zeros(100, 5)
        pts_curb[:, 0] = 5.0
        pts_curb[:, 1] = torch.linspace(-1.0, 1.0, 100)
        pts_curb[0::2, 2] = -1.84
        pts_curb[1::2, 2] = 0.5

        pts_sample0 = torch.cat([pts_ground, pts_curb], dim=0)
        pts_sample1 = torch.zeros(0, 5)

        for enc in [
            LidarPillarEncoder(
                in_channels=5,
                feat_channels=(32, 32),
                voxel_size=[0.225, 0.225, 8.0],
                point_cloud_range=pc_range,
                stage_channels=(32, 64, 64),
                stage_blocks=(1, 1, 1),
                embed_dims=64,
                with_cp=True,
                use_ground_prior=True,
            ),
            LidarSparseVoxelEncoder(
                in_channels=5,
                voxel_size=[0.1125, 0.1125, 0.2],
                point_cloud_range=pc_range,
                stage_channels=(32, 64, 64),
                stage_blocks=(1, 1, 1),
                embed_dims=64,
                with_cp=True,
                use_ground_prior=True,
            ),
        ]:
            enc.train()
            out = enc([pts_sample0, pts_sample1])
            bev_feats, gp = out["bev_feats"], out["ground_prior"]
            self.assertEqual(bev_feats[0].shape, (2, 64, 256, 256))
            self.assertEqual(gp.shape, (2, 5, 256, 256))
            self.assertGreater(gp[0, 1].max().item(), 0.3)
            self.assertEqual(gp[1].abs().sum().item(), 0.0)
            sum(f.pow(2).mean() for f in bev_feats).backward()

    def test_cross_modal_sparse_aggregation_all_modes(self):
        bs, num_cams, embed_dims = 2, 6, 64
        img_feats = [
            torch.randn(bs, num_cams, embed_dims, h, w, requires_grad=True)
            for h, w in [(16, 44), (8, 22), (4, 11), (2, 6)]
        ]
        pts_feats = {
            "bev_feats": [
                torch.randn(bs, embed_dims, s, s, requires_grad=True)
                for s in (64, 32, 16)
            ],
            "ground_prior": torch.rand(bs, 5, 64, 64, requires_grad=True),
            "point_cloud_range": [-57.6, -57.6, -5.0, 57.6, 57.6, 3.0],
        }
        proj = torch.eye(4)[None, None].repeat(bs, num_cams, 1, 1)
        proj[:, :, 0, 0] = 200.0
        proj[:, :, 1, 1] = 200.0
        metas = {
            "projection_mat": proj,
            "image_wh": torch.tensor([[[704.0, 256.0]]] * bs).repeat(1, num_cams, 1),
        }
        det_feat = torch.randn(bs, 12, embed_dims, requires_grad=True)
        det_anchor = torch.randn(bs, 12, 11)
        det_embed = torch.randn(bs, 12, embed_dims)

        for mode in ("img_only", "add", "gated"):
            agg = CrossModalSparseAggregation(
                embed_dims=embed_dims,
                num_groups=4,
                num_levels=4,
                num_pts_levels=3,
                num_cams=num_cams,
                use_deformable_func=False,
                use_camera_embed=True,
                residual_mode="cat",
                fusion_mode=mode,
                use_ground_prior=False,
                modality_drop_prob=0.05 if mode == "gated" else 0.0,
                kps_generator=dict(
                    type="SparseBox3DKeyPointsGenerator",
                    num_learnable_pts=2,
                    fix_scale=[[0, 0, 0], [0.4, 0, 0]],
                ),
            )
            agg.init_weight()
            agg.train()
            out = agg(det_feat, det_anchor, det_embed, img_feats, metas, pts_feats=pts_feats)
            self.assertEqual(out.shape, (bs, 12, embed_dims * 2))
            out.sum().backward()

    def test_map_geometric_continuity_loss(self):
        loss_fn = SparseLineLoss(
            loss_line=dict(type="LinesL1Loss", loss_weight=10.0, beta=0.01),
            num_sample=20,
            roi_size=(30, 60),
            dir_loss_weight=0.5,
            curv_loss_weight=0.5,
        )
        xs = torch.zeros(2, 20)
        ys = torch.linspace(-20.0, 20.0, 20).unsqueeze(0).repeat(2, 1)
        gt = torch.stack([xs, ys], dim=-1).reshape(2, 40)
        out_exact = loss_fn(gt.clone().requires_grad_(True), gt)
        self.assertAlmostEqual(out_exact["loss_line_dir"].item(), 0.0, places=5)
        self.assertAlmostEqual(out_exact["loss_line_curv"].item(), 0.0, places=5)

    def test_mmengine_train_step_grad_accum_and_val_step(self):
        bs, num_cams, embed_dims = 2, 6, 64
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._build_tiny_model_cfg(tmpdir, embed_dims=embed_dims)
            model = MODELS.build(cfg)
            model.init_weights()

            # Verify zero planning parameters exist
            for name, _ in model.named_parameters():
                self.assertNotIn(".plan_", name)
                self.assertNotIn("planning", name)
                self.assertNotIn("ego_feature", name)

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            optim_wrapper = OptimWrapper(optimizer=optimizer, accumulative_counts=2)
            optim_wrapper.initialize_count_status(model, 0, 4)

            def make_batch(ts_val, start_idx):
                img = torch.randn(bs, num_cams, 3, 64, 128)
                pts = [torch.randn(120, 5), torch.randn(90, 5)]
                proj = torch.eye(4)[None, None].repeat(bs, num_cams, 1, 1)
                proj[:, :, 0, 0] = 100.0
                proj[:, :, 1, 1] = 100.0
                t_g = np.eye(4, dtype=np.float64)
                return dict(
                    img=img,
                    points=pts,
                    timestamp=torch.tensor([ts_val, ts_val], dtype=torch.float64),
                    projection_mat=proj,
                    image_wh=torch.tensor([[[128.0, 64.0]]] * bs).repeat(1, num_cams, 1),
                    img_metas=[
                        {
                            "T_global": t_g,
                            "T_global_inv": t_g,
                            "sample_idx": start_idx + i,
                            "token": f"tok_{start_idx + i}",
                        }
                        for i in range(bs)
                    ],
                    gt_bboxes_3d=[
                        torch.tensor([[2.0, 3.0, -1.0, 2.0, 4.5, 1.5, 0.1, 1.0, 0.0]])
                        for _ in range(bs)
                    ],
                    gt_labels_3d=[torch.tensor([0], dtype=torch.long) for _ in range(bs)],
                    gt_map_labels=[torch.tensor([1], dtype=torch.long) for _ in range(bs)],
                    gt_map_pts=[torch.zeros(1, 38, 20, 2) for _ in range(bs)],
                    gt_agent_fut_trajs=[torch.zeros(1, 12, 2) for _ in range(bs)],
                    gt_agent_fut_masks=[torch.ones(1, 12) for _ in range(bs)],
                )

            model.train()
            w_before = model.img_backbone.stem.weight.detach().clone()
            # Micro-step 1 (accumulating, optimizer should NOT update weights yet)
            log_vars_1 = model.train_step(make_batch(1530000000.0, 0), optim_wrapper)
            self.assertIn("loss", log_vars_1)
            self.assertTrue(torch.allclose(model.img_backbone.stem.weight, w_before))
            # Micro-step 2 (reaches accumulative_counts=2 -> updates weights!)
            log_vars_2 = model.train_step(make_batch(1530000000.5, 2), optim_wrapper)
            self.assertIn("loss", log_vars_2)
            self.assertFalse(torch.allclose(model.img_backbone.stem.weight, w_before))

            # Val step + metric ordering verification
            model.eval()
            model.head.det_head.instance_bank.reset()
            model.head.map_head.instance_bank.reset()
            model.head.motion_plan_head.instance_queue.reset()
            with torch.no_grad():
                preds_0 = model.val_step(make_batch(1530000010.0, 0))
                preds_1 = model.val_step(make_batch(1530000010.5, 2))
            self.assertEqual(len(preds_0), bs)
            self.assertEqual(preds_0[0]["sample_idx"], 0)
            self.assertEqual(preds_1[1]["sample_idx"], 3)
            self.assertIn("boxes_3d", preds_0[0]["img_bbox"])
            self.assertIn("vectors", preds_0[0]["img_bbox"])
            self.assertIn("trajs_3d", preds_0[0]["img_bbox"])

    def test_sdpa_flash_attention_masks_and_parameter_keys(self):
        mha = MultiheadFlashAttention(embed_dims=64, num_heads=4, batch_first=True)
        param_names = set(dict(mha.named_parameters()).keys())
        self.assertEqual(
            param_names,
            {"attn.in_proj_weight", "attn.in_proj_bias", "attn.out_proj.weight", "attn.out_proj.bias"},
        )
        q = torch.randn(2, 6, 64, requires_grad=True)
        k = torch.randn(2, 4, 64, requires_grad=True)
        # Include an all-masked row in key_padding_mask to verify zero-NaN safety
        kpm = torch.tensor([[False, False, True, True], [True, True, True, True]])
        out = mha(q, k, k, key_padding_mask=kpm)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_transforms_pack_collate_and_preprocessor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sweep_file = os.path.join(tmpdir, "sweep0.bin")
            np.array([[1.0, 2.0, -1.5, 50.0, 3.0]], dtype=np.float32).tofile(sweep_file)
            key_pts = np.array(
                [
                    [0.2, 0.2, 0.0, 10.0, 1.0],
                    [5.0, 10.0, -1.8, 120.0, 4.0],
                ],
                dtype=np.float32,
            )
            samples = []
            for idx in range(2):
                res = {
                    "token": f"tok_{idx}",
                    "sample_idx": idx,
                    "points": key_pts.copy(),
                    "timestamp": 1532402927.647951 + 0.5 * idx,
                    "sweeps": [
                        {
                            "data_path": sweep_file,
                            "timestamp": int((1532402927.147951 + 0.5 * idx) * 1e6),
                            "sensor2lidar_rotation": np.eye(3, dtype=np.float32),
                            "sensor2lidar_translation": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                        }
                    ],
                    "aug_config": {"rotate_3d": 0.0},
                    "lidar2img": [np.eye(4, dtype=np.float32) for _ in range(6)],
                    "lidar2global": np.eye(4, dtype=np.float64),
                    "img": [np.zeros((32, 64, 3), dtype=np.float32) for _ in range(6)],
                    "img_shape": [(32, 64) for _ in range(6)],
                    "gt_bboxes_3d": np.zeros((idx + 1, 9), dtype=np.float32),
                    "gt_labels_3d": np.zeros((idx + 1,), dtype=np.int64),
                }
                res = LoadPointsFromMultiSweeps(sweeps_num=1, test_mode=True)(res)
                res = PointsRangeFilter([-57.6, -57.6, -5.0, 57.6, 57.6, 3.0])(res)
                res = BBoxRotation()(res)
                res = NuScenesSparse4DAdaptor()(res)
                res = PackSparseSenseInputs(
                    keys=["img", "points", "timestamp", "projection_mat", "image_wh", "gt_bboxes_3d", "gt_labels_3d"],
                    meta_keys=["T_global", "T_global_inv", "timestamp", "token", "sample_idx"],
                )(res)
                samples.append(res)

            batch = sparsesense_collate(samples)
            preproc = SparseSenseDataPreprocessor()
            batch = preproc(batch, training=True)
            self.assertEqual(batch["img"].shape, (2, 6, 3, 32, 64))
            self.assertEqual(batch["timestamp"].dtype, torch.float64)
            dt = (batch["timestamp"][1] - batch["timestamp"][0]).item()
            self.assertAlmostEqual(dt, 0.5, places=6)
            self.assertEqual(len(batch["points"]), 2)
            self.assertEqual(len(batch["gt_bboxes_3d"][0]), 1)
            self.assertEqual(len(batch["gt_bboxes_3d"][1]), 2)

    def test_real_nuscenes_mini_dataloader_if_mounted(self):
        mini_val = REPO_ROOT / "data" / "infos" / "mini" / "nuscenes_infos_val.pkl"
        nusc_root = REPO_ROOT / "data" / "nuscenes"
        if not (mini_val.is_file() and nusc_root.exists()):
            self.skipTest("nuScenes mini infos/data not mounted in this environment")

        cfg = Config.fromfile(
            str(REPO_ROOT / "projects" / "configs" / "sparsesense_mini_debug_2x3090.py")
        )
        cfg.val_dataloader.num_workers = 0
        cfg.val_dataloader.persistent_workers = False
        dataloader = Runner.build_dataloader(cfg.val_dataloader)
        it = iter(dataloader)
        b0 = next(it)
        b1 = next(it)
        self.assertEqual(b0["img"].shape, (1, 6, 3, 256, 704))
        self.assertEqual(b0["timestamp"].dtype, torch.float64)
        self.assertEqual(b0["points"][0].shape[1], 5)
        self.assertGreater(b0["points"][0].shape[0], 1000)
        dt = float((b1["timestamp"][0] - b0["timestamp"][0]).item())
        self.assertGreater(dt, 0.0)
        self.assertLess(dt, 1.5)

    def test_sparsedrive_checkpoint_converter_and_resnet50_weights(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._build_tiny_model_cfg(tmpdir, embed_dims=64)
            model = MODELS.build(cfg)
            src_sd = {}
            for k, v in model.state_dict().items():
                src_sd["module." + k] = v.clone()
            # Add synthetic legacy planning keys that must be stripped cleanly
            src_sd["module.head.motion_plan_head.plan_anchor"] = torch.zeros(1, 3, 6, 2)
            src_sd["module.head.motion_plan_head.plan_cls_branch.0.weight"] = torch.zeros(64, 64)
            src_sd["module.head.motion_plan_head.instance_queue.ego_feature_encoder.0.weight"] = torch.zeros(64, 64, 3, 3)

            converted, dropped = convert_sparsedrive_state_dict(src_sd, drop_planning=True)
            self.assertEqual(len(dropped), 3)
            missing, unexpected = model.load_state_dict(converted, strict=False)
            self.assertEqual(len(missing), 0)
            self.assertEqual(len(unexpected), 0)

        r50_ckpt = REPO_ROOT / "ckpt" / "resnet50-19c8e357.pth"
        if r50_ckpt.exists():
            backbone = MODELS.build(
                dict(
                    type="mmdet.ResNet",
                    depth=50,
                    out_indices=(0, 1, 2, 3),
                    init_cfg=dict(type="Pretrained", checkpoint=str(r50_ckpt)),
                )
            )
            backbone.init_weights()

    def test_agent_map_spatial_attention_and_aliases(self):
        attn = AgentMapSpatialCrossAttention(
            embed_dims=64, num_heads=4, dropout=0.0, batch_first=True, num_map_sample=20
        )
        attn.init_weight()
        nn.init.normal_(attn.rel_bias_mlp[-1].weight, std=0.05)
        q = torch.randn(2, 4, 64, requires_grad=True)
        k = torch.randn(2, 6, 64, requires_grad=True)
        agent_anchors = torch.zeros(2, 4, 11)
        agent_anchors[:, :, 7] = 1.0
        map_anchors = torch.zeros(2, 6, 40)
        out = attn(q, key=k, agent_anchors=agent_anchors, map_anchors=map_anchors)
        self.assertEqual(out.shape, (2, 4, 64))
        out.sum().backward()
        self.assertIsNotNone(attn.rel_bias_mlp[-1].weight.grad)
        self.assertIs(SparseSense, SparseDrive)
        self.assertIs(SparseSenseHead, SparseDriveHead)


if __name__ == "__main__":
    unittest.main(verbosity=2)
