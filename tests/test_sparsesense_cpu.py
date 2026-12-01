"""CPU static checks and unit tests for SparseSense (zero GPU required).

Run directly with Python or pytest:
    python tests/test_sparsesense_cpu.py
"""

import ast
import copy
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_mm_shims_if_needed():
    """Provide minimal in-memory mmcv/mmdet shims ONLY on CPU test hosts without OpenMMLab."""
    if importlib.util.find_spec("mmcv") is not None and importlib.util.find_spec("mmdet") is not None:
        return

    class Registry:
        def __init__(self, name):
            self.name = name
            self.module_dict = {}

        def register_module(self, name=None, force=False, module=None):
            def _register(cls):
                key = name if name is not None else cls.__name__
                self.module_dict[key] = cls
                return cls

            if module is not None:
                return _register(module)
            return _register

        def get(self, key):
            return self.module_dict.get(key)

    def build_from_cfg(cfg, registry, default_args=None):
        if cfg is None:
            return None
        args = dict(cfg)
        if default_args:
            for k, v in default_args.items():
                args.setdefault(k, v)
        obj_type = args.pop("type")
        cls = registry.get(obj_type) if isinstance(obj_type, str) else obj_type
        if cls is None:
            raise KeyError(f"{obj_type} not registered in {registry.name}")
        return cls(**args)

    class BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg

        def init_weights(self):
            for m in self.modules():
                if m is not self and hasattr(m, "init_weight"):
                    m.init_weight()

    class Sequential(nn.Sequential):
        pass

    class DataContainer:
        def __init__(self, data, stack=False, padding_value=0, cpu_only=False, pad_dims=2):
            self.data = data
            self.stack = stack
            self.cpu_only = cpu_only
            self.pad_dims = pad_dims

    class _FileClient:
        def __init__(self, backend="disk", **kwargs):
            self.backend = backend

        def get(self, filepath):
            with open(filepath, "rb") as f:
                return f.read()

    # --- mmcv ---
    mmcv_mod = types.ModuleType("mmcv")
    mmcv_mod.mkdir_or_exist = lambda d: os.makedirs(d, exist_ok=True)
    mmcv_mod.is_filepath = lambda x: isinstance(x, str)
    mmcv_mod.check_file_exist = lambda x: os.path.exists(x)
    mmcv_mod.FileClient = _FileClient

    mmcv_utils = types.ModuleType("mmcv.utils")
    mmcv_utils.Registry = Registry
    mmcv_utils.build_from_cfg = build_from_cfg
    mmcv_utils.deprecated_api_warning = lambda *a, **kw: (lambda fn: fn)
    mmcv_utils.print_log = lambda *a, **kw: None
    mmcv_utils_reg = types.ModuleType("mmcv.utils.registry")
    mmcv_utils_reg.Registry = Registry
    mmcv_utils_reg.build_from_cfg = build_from_cfg

    mmcv_runner = types.ModuleType("mmcv.runner")
    mmcv_runner.BaseModule = BaseModule
    mmcv_runner.force_fp32 = lambda apply_to=None: (lambda fn: fn)
    mmcv_runner.auto_fp16 = lambda apply_to=None, out_fp32=False: (lambda fn: fn)
    mmcv_runner.HOOKS = Registry("hook")
    mmcv_runner.DistSamplerSeedHook = object
    mmcv_runner.EpochBasedRunner = object
    mmcv_runner.Fp16OptimizerHook = object
    mmcv_runner.OptimizerHook = object
    mmcv_runner.DistEvalHook = type("DistEvalHook", (), {})
    mmcv_runner.EvalHook = type("EvalHook", (), {})
    mmcv_runner.build_optimizer = lambda *a, **kw: None
    mmcv_runner.build_runner = lambda *a, **kw: None
    mmcv_runner.get_dist_info = lambda: (0, 1)

    mmcv_runner_bm = types.ModuleType("mmcv.runner.base_module")
    mmcv_runner_bm.BaseModule = BaseModule
    mmcv_runner_bm.Sequential = Sequential

    mmcv_parallel = types.ModuleType("mmcv.parallel")
    mmcv_parallel.DataContainer = DataContainer
    mmcv_parallel.collate = lambda x, **kw: x
    mmcv_parallel.MMDataParallel = object
    mmcv_parallel.MMDistributedDataParallel = object

    mmcv_image = types.ModuleType("mmcv.image")
    mmcv_image.tensor2imgs = lambda *a, **kw: []

    mmcv_cnn = types.ModuleType("mmcv.cnn")
    mmcv_cnn.Linear = nn.Linear
    mmcv_cnn.Scale = lambda scale=1.0: nn.Identity()

    def _bias_init_with_prob(prior_prob=0.01):
        return float(-np.log((1 - prior_prob) / prior_prob))

    def _xavier_init(module, gain=1, bias=0, distribution="normal"):
        if hasattr(module, "weight") and module.weight is not None:
            if distribution == "uniform":
                nn.init.xavier_uniform_(module.weight, gain=gain)
            else:
                nn.init.xavier_normal_(module.weight, gain=gain)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)

    def _constant_init(module, val, bias=0):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.constant_(module.weight, val)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)

    mmcv_cnn.bias_init_with_prob = _bias_init_with_prob
    mmcv_cnn.xavier_init = _xavier_init
    mmcv_cnn.constant_init = _constant_init

    ATTENTION = Registry("attention")
    PLUGIN_LAYERS = Registry("plugin_layers")
    POSITIONAL_ENCODING = Registry("positional_encoding")
    FEEDFORWARD_NETWORK = Registry("ffn")
    NORM_LAYERS = Registry("norm")
    DROPOUT_LAYERS = Registry("dropout")

    NORM_LAYERS.register_module(name="LN", module=nn.LayerNorm)
    NORM_LAYERS.register_module(name="BN", module=nn.BatchNorm2d)

    class _IdentityDrop(nn.Identity):
        def __init__(self, drop_prob=0.0, **kwargs):
            super().__init__()

    DROPOUT_LAYERS.register_module(name="Dropout", module=nn.Dropout)

    mmcv_cnn_bricks = types.ModuleType("mmcv.cnn.bricks")
    mmcv_cnn_bricks_reg = types.ModuleType("mmcv.cnn.bricks.registry")
    mmcv_cnn_bricks_reg.ATTENTION = ATTENTION
    mmcv_cnn_bricks_reg.PLUGIN_LAYERS = PLUGIN_LAYERS
    mmcv_cnn_bricks_reg.POSITIONAL_ENCODING = POSITIONAL_ENCODING
    mmcv_cnn_bricks_reg.FEEDFORWARD_NETWORK = FEEDFORWARD_NETWORK
    mmcv_cnn_bricks_reg.NORM_LAYERS = NORM_LAYERS
    mmcv_cnn_bricks_reg.DROPOUT_LAYERS = DROPOUT_LAYERS

    mmcv_cnn_bricks_drop = types.ModuleType("mmcv.cnn.bricks.drop")
    mmcv_cnn_bricks_drop.build_dropout = lambda cfg: nn.Dropout(cfg.get("drop_prob", 0.0)) if cfg else nn.Identity()

    mmcv_cnn_bricks_tf = types.ModuleType("mmcv.cnn.bricks.transformer")
    mmcv_cnn_bricks_tf.FFN = nn.Module

    mmcv_cnn.build_activation_layer = lambda cfg: nn.ReLU(inplace=True)
    mmcv_cnn.build_norm_layer = lambda cfg, num_features: ("ln", nn.LayerNorm(num_features))

    # --- mmdet ---
    DETECTORS = Registry("detector")
    BACKBONES = Registry("backbone")
    NECKS = Registry("neck")
    HEADS = Registry("head")
    LOSSES = Registry("loss")
    BBOX_SAMPLERS = Registry("bbox_sampler")
    BBOX_CODERS = Registry("bbox_coder")
    BBOX_ASSIGNERS = Registry("bbox_assigner")
    MATCH_COSTS = Registry("match_cost")
    PIPELINES = Registry("pipeline")
    DATASETS = Registry("dataset")

    ATTENTION.register_module(name="MultiheadAttention", module=lambda **kw: _TorchMHA(**kw))

    class _TorchMHA(nn.Module):
        def __init__(self, embed_dims, num_heads, batch_first=True, dropout=0.0, **kwargs):
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)

        def forward(self, query, key=None, value=None, query_pos=None, key_pos=None, key_padding_mask=None, attn_mask=None, **kwargs):
            if key is None:
                key = query
            if value is None:
                value = key
            q = query + query_pos if query_pos is not None else query
            k = key + key_pos if key_pos is not None else key
            out, _ = self.mha(q, k, value, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            return query + out

    class _DummyLoss(nn.Module):
        def __init__(self, loss_weight=1.0, **kwargs):
            super().__init__()
            self.loss_weight = loss_weight

        def forward(self, pred, target, weight=None, avg_factor=None, **kwargs):
            loss = F.l1_loss(pred, target.to(pred.dtype), reduction="none")
            if weight is not None:
                loss = loss * weight
            denom = max(float(avg_factor), 1.0) if avg_factor is not None else max(float(pred.numel()), 1.0)
            return (loss.sum() / denom) * self.loss_weight

    LOSSES.register_module(name="L1Loss", module=_DummyLoss)
    LOSSES.register_module(name="FocalLoss", module=lambda loss_weight=1.0, **kw: _FocalShim(loss_weight))
    LOSSES.register_module(name="CrossEntropyLoss", module=lambda loss_weight=1.0, **kw: _DummyLoss(loss_weight))
    LOSSES.register_module(name="GaussianFocalLoss", module=lambda loss_weight=1.0, **kw: _DummyLoss(loss_weight))

    class _FocalShim(nn.Module):
        def __init__(self, loss_weight=1.0):
            super().__init__()
            self.loss_weight = loss_weight

        def forward(self, pred, target, weight=None, avg_factor=None, **kwargs):
            if pred.numel() == 0:
                return pred.sum() * 0.0
            num_cls = pred.shape[-1]
            tgt = torch.zeros_like(pred)
            valid = (target >= 0) & (target < num_cls)
            if valid.any():
                tgt[valid, target[valid].long()] = 1.0
            loss = F.binary_cross_entropy_with_logits(pred, tgt, reduction="none")
            if weight is not None:
                loss = loss * weight.unsqueeze(-1)
            denom = max(float(avg_factor), 1.0) if avg_factor is not None else max(float(pred.shape[0]), 1.0)
            return (loss.sum() / denom) * self.loss_weight

    class BaseDetector(BaseModule):
        pass

    def _l1_loss(pred, target, weight=None, reduction="mean", avg_factor=None):
        loss = torch.abs(pred - target)
        if weight is not None:
            loss = loss * weight
        if reduction == "sum":
            return loss.sum()
        if avg_factor is not None:
            return loss.sum() / max(float(avg_factor), 1.0)
        return loss.mean() if reduction == "mean" else loss

    def _smooth_l1_loss(pred, target, weight=None, reduction="mean", avg_factor=None, beta=1.0):
        loss = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
        if weight is not None:
            loss = loss * weight
        if reduction == "sum":
            return loss.sum()
        if avg_factor is not None:
            return loss.sum() / max(float(avg_factor), 1.0)
        return loss.mean() if reduction == "mean" else loss

    mmdet_mod = types.ModuleType("mmdet")
    mmdet_models = types.ModuleType("mmdet.models")
    mmdet_models.DETECTORS = DETECTORS
    mmdet_models.BACKBONES = BACKBONES
    mmdet_models.NECKS = NECKS
    mmdet_models.HEADS = HEADS
    mmdet_models.LOSSES = LOSSES
    mmdet_models.BaseDetector = BaseDetector
    mmdet_models.build_backbone = lambda cfg: build_from_cfg(cfg, BACKBONES)
    mmdet_models.build_neck = lambda cfg: build_from_cfg(cfg, NECKS)
    mmdet_models.build_head = lambda cfg: build_from_cfg(cfg, HEADS)
    mmdet_models.build_loss = lambda cfg: build_from_cfg(cfg, LOSSES)
    mmdet_models.build_detector = lambda cfg: build_from_cfg(cfg, DETECTORS)

    mmdet_models_builder = types.ModuleType("mmdet.models.builder")
    mmdet_models_builder.LOSSES = LOSSES

    mmdet_models_losses = types.ModuleType("mmdet.models.losses")
    mmdet_models_losses.l1_loss = _l1_loss
    mmdet_models_losses.smooth_l1_loss = _smooth_l1_loss

    mmdet_core = types.ModuleType("mmdet.core")
    mmdet_core.reduce_mean = lambda x: x
    mmdet_core.build_assigner = lambda cfg: build_from_cfg(cfg, BBOX_ASSIGNERS)
    mmdet_core.build_sampler = lambda cfg: build_from_cfg(cfg, BBOX_SAMPLERS)
    mmdet_core.EvalHook = type("EvalHook", (), {})
    mmdet_core.encode_mask_results = lambda x: x

    mmdet_core_eval = types.ModuleType("mmdet.core.evaluation")
    mmdet_core_eval_hooks = types.ModuleType("mmdet.core.evaluation.eval_hooks")
    mmdet_core_eval_hooks.DistEvalHook = type("DistEvalHook", (), {})

    mmdet_core_bbox = types.ModuleType("mmdet.core.bbox")
    mmdet_core_bbox_builder = types.ModuleType("mmdet.core.bbox.builder")
    mmdet_core_bbox_builder.BBOX_SAMPLERS = BBOX_SAMPLERS
    mmdet_core_bbox_builder.BBOX_CODERS = BBOX_CODERS
    mmdet_core_bbox_builder.BBOX_ASSIGNERS = BBOX_ASSIGNERS

    mmdet_core_bbox_mc = types.ModuleType("mmdet.core.bbox.match_costs")
    mmdet_core_bbox_mc.MATCH_COST = MATCH_COSTS
    mmdet_core_bbox_mc.build_match_cost = lambda cfg: build_from_cfg(cfg, MATCH_COSTS)
    mmdet_core_bbox_mc_builder = types.ModuleType("mmdet.core.bbox.match_costs.builder")
    mmdet_core_bbox_mc_builder.MATCH_COST = MATCH_COSTS

    class _DummyMatchCost:
        def __init__(self, weight=1.0, **kwargs):
            self.weight = weight

        def __call__(self, *args, **kwargs):
            return 0.0

    MATCH_COSTS.register_module(name="FocalLossCost", module=_DummyMatchCost)

    class _BaseAssigner:
        pass

    class _AssignResult:
        pass

    mmdet_core_bbox_assigners = types.ModuleType("mmdet.core.bbox.assigners")
    mmdet_core_bbox_assigners.AssignResult = _AssignResult
    mmdet_core_bbox_assigners.BaseAssigner = _BaseAssigner

    mmdet_datasets = types.ModuleType("mmdet.datasets")
    mmdet_datasets.DATASETS = DATASETS
    mmdet_datasets.build_dataset = lambda *a, **kw: None
    mmdet_datasets.replace_ImageToTensor = lambda x: x
    mmdet_datasets_builder = types.ModuleType("mmdet.datasets.builder")
    mmdet_datasets_builder.PIPELINES = PIPELINES
    mmdet_datasets_builder._concat_dataset = lambda *a, **kw: None
    mmdet_datasets_pipelines = types.ModuleType("mmdet.datasets.pipelines")
    mmdet_datasets_pipelines.to_tensor = lambda x: torch.as_tensor(x)
    mmdet_datasets_pipelines.Compose = lambda x: x
    mmdet_datasets_samplers = types.ModuleType("mmdet.datasets.samplers")
    mmdet_datasets_samplers.GroupSampler = object
    mmdet_datasets_wrappers = types.ModuleType("mmdet.datasets.dataset_wrappers")
    mmdet_datasets_wrappers.ClassBalancedDataset = object
    mmdet_datasets_wrappers.ConcatDataset = object
    mmdet_datasets_wrappers.RepeatDataset = object
    mmdet_utils = types.ModuleType("mmdet.utils")
    mmdet_utils.get_root_logger = lambda *a, **kw: None
    mmdet_apis = types.ModuleType("mmdet.apis")
    mmdet_apis.train_detector = lambda *a, **kw: None

    # --- auxiliary third-party modules imported at top level by SparseDrive dataset/sampler files ---
    prettytable_mod = types.ModuleType("prettytable")
    prettytable_mod.PrettyTable = object
    pyquat_mod = types.ModuleType("pyquaternion")
    pyquat_mod.Quaternion = object
    shapely_mod = types.ModuleType("shapely")
    shapely_geom_mod = types.ModuleType("shapely.geometry")
    shapely_geom_mod.LineString = object
    nusc_mod = types.ModuleType("nuscenes")
    nusc_eval_mod = types.ModuleType("nuscenes.eval")
    nusc_eval_det_mod = types.ModuleType("nuscenes.eval.detection")
    nusc_eval_det_cfg = types.ModuleType("nuscenes.eval.detection.config")
    nusc_eval_det_cfg.config_factory = lambda *a, **kw: None
    nusc_eval_common = types.ModuleType("nuscenes.eval.common")
    nusc_eval_common_cfg = types.ModuleType("nuscenes.eval.common.config")
    nusc_eval_common_cfg.config_factory = lambda *a, **kw: None
    nusc_utils_mod = types.ModuleType("nuscenes.utils")
    nusc_utils_dc = types.ModuleType("nuscenes.utils.data_classes")
    nusc_utils_dc.Box = object
    ipython_mod = types.ModuleType("IPython")
    ipython_mod.embed = lambda *a, **kw: None
    pycoco_mod = types.ModuleType("pycocotools")
    pycoco_mask = types.ModuleType("pycocotools.mask")

    for name, mod in [
        ("mmcv", mmcv_mod),
        ("mmcv.utils", mmcv_utils),
        ("mmcv.utils.registry", mmcv_utils_reg),
        ("mmcv.runner", mmcv_runner),
        ("mmcv.runner.base_module", mmcv_runner_bm),
        ("mmcv.parallel", mmcv_parallel),
        ("mmcv.image", mmcv_image),
        ("mmcv.cnn", mmcv_cnn),
        ("mmcv.cnn.bricks", mmcv_cnn_bricks),
        ("mmcv.cnn.bricks.registry", mmcv_cnn_bricks_reg),
        ("mmcv.cnn.bricks.drop", mmcv_cnn_bricks_drop),
        ("mmcv.cnn.bricks.transformer", mmcv_cnn_bricks_tf),
        ("mmdet", mmdet_mod),
        ("mmdet.models", mmdet_models),
        ("mmdet.models.builder", mmdet_models_builder),
        ("mmdet.models.losses", mmdet_models_losses),
        ("mmdet.core", mmdet_core),
        ("mmdet.core.evaluation", mmdet_core_eval),
        ("mmdet.core.evaluation.eval_hooks", mmdet_core_eval_hooks),
        ("mmdet.core.bbox", mmdet_core_bbox),
        ("mmdet.core.bbox.builder", mmdet_core_bbox_builder),
        ("mmdet.core.bbox.match_costs", mmdet_core_bbox_mc),
        ("mmdet.core.bbox.match_costs.builder", mmdet_core_bbox_mc_builder),
        ("mmdet.core.bbox.assigners", mmdet_core_bbox_assigners),
        ("mmdet.datasets", mmdet_datasets),
        ("mmdet.datasets.builder", mmdet_datasets_builder),
        ("mmdet.datasets.pipelines", mmdet_datasets_pipelines),
        ("mmdet.datasets.samplers", mmdet_datasets_samplers),
        ("mmdet.datasets.dataset_wrappers", mmdet_datasets_wrappers),
        ("mmdet.utils", mmdet_utils),
        ("mmdet.apis", mmdet_apis),
        ("prettytable", prettytable_mod),
        ("pyquaternion", pyquat_mod),
        ("shapely", shapely_mod),
        ("shapely.geometry", shapely_geom_mod),
        ("nuscenes", nusc_mod),
        ("nuscenes.eval", nusc_eval_mod),
        ("nuscenes.eval.detection", nusc_eval_det_mod),
        ("nuscenes.eval.detection.config", nusc_eval_det_cfg),
        ("nuscenes.eval.common", nusc_eval_common),
        ("nuscenes.eval.common.config", nusc_eval_common_cfg),
        ("nuscenes.utils", nusc_utils_mod),
        ("nuscenes.utils.data_classes", nusc_utils_dc),
        ("IPython", ipython_mod),
        ("pycocotools", pycoco_mod),
        ("pycocotools.mask", pycoco_mask),
    ]:
        if name not in sys.modules:
            sys.modules[name] = mod


def _load_mmcv_style_config(path: Path) -> dict:
    """Recursively evaluate and merge an MMCV-style Python config with `_base_`."""

    def _deep_merge(base: dict, override: dict) -> dict:
        out = copy.deepcopy(base)
        for k, v in override.items():
            if isinstance(v, dict) and v.get("_delete_", False):
                cleaned = {kk: copy.deepcopy(vv) for kk, vv in v.items() if kk != "_delete_"}
                out[k] = cleaned
            elif isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = _deep_merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
        return out

    ns = {}
    code = path.read_text(encoding="utf-8")
    exec(compile(code, str(path), "exec"), ns)
    local_cfg = {k: v for k, v in ns.items() if not k.startswith("__")}
    bases = local_cfg.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for b in bases:
        merged = _deep_merge(merged, _load_mmcv_style_config((path.parent / b).resolve()))
    return _deep_merge(merged, local_cfg)


_install_mm_shims_if_needed()

from mmdet.models import BACKBONES, DETECTORS, build_detector  # noqa: E402
from mmdet.datasets.builder import PIPELINES  # noqa: E402
from projects.mmdet3d_plugin.models.sparsedrive import SparseDrive, SparseSense  # noqa: E402
from projects.mmdet3d_plugin.models.sparsedrive_head import SparseDriveHead, SparseSenseHead  # noqa: E402
from projects.mmdet3d_plugin.models.cross_modal import CrossModalSparseAggregation  # noqa: E402
from projects.mmdet3d_plugin.models.lidar import (  # noqa: E402
    GroundGeometryPrior,
    LidarPillarEncoder,
    LidarSparseVoxelEncoder,
)
from projects.mmdet3d_plugin.models.map.loss import LinesL1Loss, SparseLineLoss  # noqa: E402
from projects.mmdet3d_plugin.models.motion import (  # noqa: E402
    AgentMapSpatialCrossAttention,
    InstanceQueue,
    MotionPlanningHead,
    MotionPlanningRefinementModule,
    SparseMotionHead,
)
from projects.mmdet3d_plugin.models.blocks import AsymmetricFFN  # noqa: E402
from projects.mmdet3d_plugin.models.attention import MultiheadFlashAttention  # noqa: E402
from projects.mmdet3d_plugin.models.detection3d import (  # noqa: E402
    Sparse4DHead,
    SparseBox3DDecoder,
    SparseBox3DEncoder,
    SparseBox3DKeyPointsGenerator,
    SparseBox3DRefinementModule,
    SparseBox3DTarget,
)
from projects.mmdet3d_plugin.models.map import (  # noqa: E402
    SparsePoint3DDecoder,
    SparsePoint3DEncoder,
    SparsePoint3DKeyPointsGenerator,
    SparsePoint3DRefinementModule,
    SparsePoint3DTarget,
)
from projects.mmdet3d_plugin.datasets.pipelines.loading import LoadPointsFromMultiSweeps  # noqa: E402
from projects.mmdet3d_plugin.datasets.pipelines.transform import (  # noqa: E402
    NuScenesSparse4DAdaptor,
    PointsRangeFilter,
)
from projects.mmdet3d_plugin.datasets.pipelines.augment import BBoxRotation  # noqa: E402


class TestSparseSenseStaticAndConfigs(unittest.TestCase):
    def test_all_python_files_parse_cleanly(self):
        py_files = []
        for folder in ("projects", "tools", "sparsesense", "tests"):
            root = REPO_ROOT / folder
            if root.exists():
                py_files.extend(root.rglob("*.py"))
        self.assertGreater(len(py_files), 20)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))

    def test_dual_3090_configs_invariants(self):
        cfg_dir = REPO_ROOT / "projects" / "configs"
        expected = [
            "sparsesense_r50_pointpillars_stage1_2x3090.py",
            "sparsesense_r50_pointpillars_stage2_2x3090.py",
            "sparsesense_r50_second_stage2_2x3090.py",
            "sparsesense_camera_only_noplan_stage2_2x3090.py",
            "sparsesense_mini_debug_2x3090.py",
        ]
        for fname in expected:
            try:
                from mmcv import Config
                cfg = Config.fromfile(str(cfg_dir / fname))
            except ImportError:
                cfg = _load_mmcv_style_config(cfg_dir / fname)
            self.assertIn("fp16", cfg, fname)
            self.assertEqual(cfg["data"]["samples_per_gpu"], 2, fname)
            self.assertEqual(cfg["optimizer_config"]["cumulative_iters"], 4, fname)
            self.assertEqual(
                cfg["optimizer_config"]["type"],
                "GradientCumulativeFp16OptimizerHook",
                fname,
            )
            self.assertTrue(cfg["model"]["img_backbone"]["with_cp"], fname)
            self.assertFalse(cfg["model"]["head"]["task_config"]["use_planning"], fname)
            self.assertFalse(cfg["eval_mode"]["with_planning"], fname)
            self.assertFalse(cfg["data"]["train"]["with_planning_gt"], fname)

            if "camera_only" in fname:
                self.assertFalse(cfg["model"]["use_lidar"], fname)
                self.assertIsNone(cfg["model"]["pts_backbone"], fname)
                self.assertFalse(cfg["model"]["head"]["task_config"].get("use_planning", False))
            else:
                self.assertTrue(cfg["model"]["use_lidar"], fname)
                self.assertTrue(cfg["model"]["pts_backbone"]["with_cp"], fname)
                self.assertEqual(
                    cfg["model"]["head"]["det_head"]["deformable_model"]["fusion_mode"],
                    "gated",
                )
                self.assertTrue(
                    cfg["model"]["head"]["map_head"]["deformable_model"]["use_ground_prior"]
                )
                self.assertGreater(
                    cfg["model"]["head"]["map_head"]["loss_reg"]["dir_loss_weight"], 0.0
                )
                self.assertGreater(
                    cfg["model"]["head"]["map_head"]["loss_reg"]["curv_loss_weight"], 0.0
                )

            if "stage2" in fname or "mini_debug" in fname:
                self.assertTrue(cfg["model"]["head"]["task_config"]["with_motion"], fname)
                self.assertFalse(cfg["model"]["head"]["motion_head"]["use_planning"], fname)


class TestSparseSenseModulesCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_lidar_pillar_and_voxel_encoders_with_ground_prior(self):
        pc_range = [-57.6, -57.6, -5.0, 57.6, 57.6, 3.0]
        # Build synthetic points: ground lane line with high intensity + tall curb/obstacle
        pts_ground = torch.zeros(200, 5)
        pts_ground[:, 0] = torch.linspace(-10.0, 10.0, 200)
        pts_ground[:, 1] = torch.linspace(-20.0, 20.0, 200)
        pts_ground[:, 2] = -1.84
        pts_ground[:, 3] = 220.0

        pts_curb = torch.zeros(100, 5)
        pts_curb[:, 0] = 5.0
        pts_curb[:, 1] = torch.linspace(-1.0, 1.0, 100)
        pts_curb[0::2, 2] = -1.84
        pts_curb[1::2, 2] = 0.5  # vertical elevation jump within shared BEV cells

        pts_sample0 = torch.cat([pts_ground, pts_curb], dim=0)
        pts_sample1 = torch.zeros(0, 5)  # empty edge case

        encoders = [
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
        ]
        for enc in encoders:
            enc.train()
            out = enc([pts_sample0, pts_sample1])
            bev_feats = out["bev_feats"]
            gp = out["ground_prior"]
            self.assertEqual(len(bev_feats), 3)
            self.assertEqual(bev_feats[0].shape, (2, 64, 256, 256))
            self.assertEqual(bev_feats[1].shape, (2, 64, 128, 128))
            self.assertEqual(bev_feats[2].shape, (2, 64, 64, 64))
            self.assertEqual(gp.shape, (2, 5, 256, 256))
            # Sample 0 must reflect non-zero delta_z and intensity, sample 1 all zeros
            self.assertGreater(gp[0, 1].max().item(), 0.3)
            self.assertGreater(gp[0, 3].max().item(), 0.7)
            self.assertEqual(gp[1].abs().sum().item(), 0.0)

            loss = sum(f.pow(2).mean() for f in bev_feats)
            loss.backward()
            has_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in enc.parameters()
            )
            self.assertTrue(has_grad)

    def test_cross_modal_sparse_aggregation_all_modes(self):
        bs, num_cams, embed_dims = 2, 6, 64
        num_det_q, num_map_q = 12, 8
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
        proj[:, :, 0, 2] = 352.0
        proj[:, :, 1, 2] = 128.0
        metas = {
            "projection_mat": proj,
            "image_wh": torch.tensor([[[704.0, 256.0]]] * bs).repeat(1, num_cams, 1),
        }

        det_feat = torch.randn(bs, num_det_q, embed_dims, requires_grad=True)
        det_anchor = torch.randn(bs, num_det_q, 11)
        det_embed = torch.randn(bs, num_det_q, embed_dims)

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
            self.assertEqual(out.shape, (bs, num_det_q, embed_dims * 2))
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
            if mode == "img_only":
                self.assertIsNone(agg.pts_weights_fc)
            else:
                self.assertIsNotNone(pts_feats["bev_feats"][0].grad)

        # Map mode with ground_prior sampling
        map_feat = torch.randn(bs, num_map_q, embed_dims, requires_grad=True)
        map_anchor = torch.randn(bs, num_map_q, 20 * 2) * 5.0
        map_embed = torch.randn(bs, num_map_q, embed_dims)
        map_agg = CrossModalSparseAggregation(
            embed_dims=embed_dims,
            num_groups=4,
            num_levels=4,
            num_pts_levels=3,
            num_cams=num_cams,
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
        )
        map_agg.init_weight()
        out_map = map_agg(map_feat, map_anchor, map_embed, img_feats, metas, pts_feats=pts_feats)
        self.assertEqual(out_map.shape, (bs, num_map_q, embed_dims * 2))
        out_map.sum().backward()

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

        # Identical prediction -> zero dir & curv loss
        out_exact = loss_fn(gt.clone().requires_grad_(True), gt)
        self.assertAlmostEqual(out_exact["loss_line_dir"].item(), 0.0, places=5)
        self.assertAlmostEqual(out_exact["loss_line_curv"].item(), 0.0, places=5)

        # Zig-zag noisy prediction -> positive direction & curvature losses
        pred = gt.clone()
        pred[:, 0::2] += torch.tensor([1.0, -1.0] * 10)
        pred.requires_grad_(True)
        out_noisy = loss_fn(pred, gt, avg_factor=2.0, prefix="map_", suffix="_0")
        self.assertGreater(out_noisy["map_loss_line_dir_0"].item(), 0.01)
        self.assertGreater(out_noisy["map_loss_line_curv_0"].item(), 0.001)
        total = sum(out_noisy.values())
        total.backward()
        self.assertIsNotNone(pred.grad)

        # Empty positive sample safety
        empty = torch.zeros(0, 40, requires_grad=True)
        out_empty = loss_fn(empty, empty.detach(), avg_factor=1.0)
        self.assertEqual(out_empty["loss_line_dir"].item(), 0.0)
        self.assertEqual(out_empty["loss_line_curv"].item(), 0.0)

    def test_planning_free_motion_head_and_end_to_end_sparsesense(self):
        bs, embed_dims, num_cams = 2, 64, 6
        num_det_q, num_map_q = 10, 6
        fut_ts, fut_mode = 12, 6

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

        BACKBONES.register_module(name="TinyImgBackbone", module=TinyImgBackbone)

        det_anchors = np.zeros((num_det_q, 11), dtype=np.float32)
        det_anchors[:, 3:6] = np.log([2.0, 4.5, 1.6])
        det_anchors[:, 7] = 1.0
        map_anchors = np.zeros((num_map_q, 20 * 2), dtype=np.float32)
        for i in range(num_map_q):
            map_anchors[i, 1::2] = np.linspace(-10, 10, 20)
        motion_anchors = np.zeros((10, fut_mode, fut_ts, 2), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            det_npy = os.path.join(tmpdir, "det.npy")
            map_npy = os.path.join(tmpdir, "map.npy")
            mot_npy = os.path.join(tmpdir, "mot.npy")
            np.save(det_npy, det_anchors)
            np.save(map_npy, map_anchors)
            np.save(mot_npy, motion_anchors)

            cfg = dict(
                type="SparseSense",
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
                            num_anchor=num_det_q,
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
                            num_cams=num_cams,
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
                        loss_cls=dict(type="FocalLoss", loss_weight=2.0),
                        loss_reg=dict(
                            type="SparseBox3DLoss",
                            loss_box=dict(type="L1Loss", loss_weight=0.25),
                            loss_centerness=dict(type="CrossEntropyLoss"),
                            loss_yawness=dict(type="GaussianFocalLoss"),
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
                            num_anchor=num_map_q,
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
                            num_cams=num_cams,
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
                                    cls_cost=dict(type="FocalLossCost", weight=1.0),
                                    reg_cost=dict(type="LinesL1Cost", weight=10.0, beta=0.01, permute=True),
                                ),
                            ),
                            num_cls=3,
                            num_sample=20,
                            roi_size=(30, 60),
                        ),
                        loss_cls=dict(type="FocalLoss", loss_weight=1.0),
                        loss_reg=dict(
                            type="SparseLineLoss",
                            loss_line=dict(type="LinesL1Loss", loss_weight=10.0, beta=0.01),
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
                        fut_ts=fut_ts,
                        fut_mode=fut_mode,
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
                        operation_order=["temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm", "refine"],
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
                            fut_ts=fut_ts,
                            fut_mode=fut_mode,
                            use_planning=False,
                        ),
                        motion_sampler=dict(type="MotionTarget"),
                        motion_loss_cls=dict(type="FocalLoss", loss_weight=0.2),
                        motion_loss_reg=dict(type="L1Loss", loss_weight=0.2),
                        motion_decoder=dict(type="SparseBox3DMotionDecoder"),
                        num_det=5,
                        num_map=4,
                    ),
                ),
            )
            model = build_detector(cfg)
            model.init_weights()

            # Verify zero planning parameters or sub-modules exist
            motion_head = model.head.motion_plan_head
            self.assertIsNone(motion_head.planning_sampler)
            self.assertIsNone(motion_head.planning_decoder)
            self.assertIsNone(motion_head.plan_anchor)
            self.assertIsNone(motion_head.plan_anchor_encoder)
            self.assertIsNone(motion_head.instance_queue.ego_feature_encoder)
            for name, _ in model.named_parameters():
                self.assertNotIn(".plan_", name)
                self.assertNotIn("planning", name)
                self.assertNotIn("ego_feature", name)

            def make_batch(ts_val):
                img = torch.randn(bs, num_cams, 3, 64, 128)
                pts = [torch.randn(150, 5), torch.randn(120, 5)]
                proj = torch.eye(4)[None, None].repeat(bs, num_cams, 1, 1)
                proj[:, :, 0, 0] = 100.0
                proj[:, :, 1, 1] = 100.0
                proj[:, :, 0, 2] = 64.0
                proj[:, :, 1, 2] = 32.0
                t_g = np.eye(4, dtype=np.float32)
                return dict(
                    img=img,
                    points=pts,
                    timestamp=torch.tensor([ts_val, ts_val], dtype=torch.float32),
                    projection_mat=proj,
                    image_wh=torch.tensor([[[128.0, 64.0]]] * bs).repeat(1, num_cams, 1),
                    img_metas=[{"T_global": t_g, "T_global_inv": t_g} for _ in range(bs)],
                    gt_bboxes_3d=[torch.tensor([[2.0, 3.0, -1.0, 2.0, 4.5, 1.5, 0.1, 1.0, 0.0]]) for _ in range(bs)],
                    gt_labels_3d=[torch.tensor([0], dtype=torch.long) for _ in range(bs)],
                    gt_map_labels=[torch.tensor([1], dtype=torch.long) for _ in range(bs)],
                    gt_map_pts=[torch.zeros(1, 38, 20, 2) for _ in range(bs)],
                    gt_agent_fut_trajs=[torch.zeros(1, fut_ts, 2) for _ in range(bs)],
                    gt_agent_fut_masks=[torch.ones(1, fut_ts) for _ in range(bs)],
                )

            # Two sequential frames in training mode (tests temporal queue + 3-head loss)
            model.train()
            for step_t in (10.0, 10.5):
                batch = make_batch(step_t)
                losses = model(**batch)
                self.assertTrue(any(k.startswith("det_loss") for k in losses))
                self.assertTrue(any(k.startswith("map_loss") for k in losses))
                self.assertTrue(any(k.startswith("motion_loss") for k in losses))
                self.assertFalse(any("planning" in k for k in losses))
                total_loss = sum(losses.values())
                total_loss.backward()
                model.zero_grad(set_to_none=True)

            # Eval mode across 2 frames
            model.eval()
            model.head.det_head.instance_bank.reset()
            model.head.map_head.instance_bank.reset()
            motion_head.instance_queue.reset()
            with torch.no_grad():
                for step_t in (20.0, 20.5):
                    batch = make_batch(step_t)
                    out = model(
                        img=batch["img"],
                        points=batch["points"],
                        timestamp=batch["timestamp"],
                        projection_mat=batch["projection_mat"],
                        image_wh=batch["image_wh"],
                        img_metas=batch["img_metas"],
                    )
                    self.assertEqual(len(out), bs)
                    for item in out:
                        res = item["img_bbox"]
                        self.assertIn("boxes_3d", res)
                        self.assertIn("vectors", res)
                        self.assertIn("trajs_3d", res)
                        self.assertNotIn("planning", res)
                        self.assertNotIn("final_planning", res)

    def test_lidar_data_pipeline_transforms(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sweep_file = os.path.join(tmpdir, "sweep0.bin")
            sweep_pts = np.array([[1.0, 2.0, -1.5, 50.0, 3.0]], dtype=np.float32)
            sweep_pts.tofile(sweep_file)

            key_pts = np.array(
                [
                    [0.2, 0.2, 0.0, 10.0, 1.0],   # close self-hit (should be removed)
                    [5.0, 10.0, -1.8, 120.0, 4.0],
                    [90.0, 0.0, 0.0, 10.0, 2.0],  # out of range
                ],
                dtype=np.float32,
            )
            results = {
                "points": key_pts,
                "timestamp": 100.5,
                "sweeps": [
                    {
                        "data_path": sweep_file,
                        "timestamp": 100_000_000,  # 100.0 s -> dt = 0.5
                        "sensor2lidar_rotation": np.eye(3, dtype=np.float32),
                        "sensor2lidar_translation": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    }
                ],
                "aug_config": {"rotate_3d": np.pi / 2.0},
                "lidar2img": [np.eye(4, dtype=np.float32) for _ in range(6)],
                "gt_bboxes_3d": np.array([[5.0, 10.0, -1.8, 2.0, 4.0, 1.5, 0.0, 1.0, 0.0]], dtype=np.float32),
            }

            sweeper = LoadPointsFromMultiSweeps(sweeps_num=1, test_mode=True, remove_close=True)
            results = sweeper(results)
            # Keyframe close point removed -> 2 keyframe + 1 sweep = 3 points; sweep shifted by +1 in x
            self.assertEqual(results["points"].shape, (3, 5))
            self.assertAlmostEqual(float(results["points"][0, 4]), 0.0, places=5)
            self.assertAlmostEqual(float(results["points"][2, 0]), 2.0, places=5)
            self.assertAlmostEqual(float(results["points"][2, 4]), 0.5, places=4)

            range_filter = PointsRangeFilter([-57.6, -57.6, -5.0, 57.6, 57.6, 3.0])
            results = range_filter(results)
            self.assertEqual(results["points"].shape[0], 2)

            rotator = BBoxRotation()
            results = rotator(results)
            # After pi/2 rotation: (5, 10) -> (-10, 5) for both box and point!
            np.testing.assert_allclose(results["gt_bboxes_3d"][0, :2], [-10.0, 5.0], atol=1e-4)
            np.testing.assert_allclose(results["points"][0, :2], [-10.0, 5.0], atol=1e-4)

            results["img"] = [np.zeros((32, 64, 3), dtype=np.float32) for _ in range(6)]
            results["img_shape"] = [(32, 64) for _ in range(6)]
            results["lidar2global"] = np.eye(4, dtype=np.float32)
            results["gt_labels_3d"] = np.array([0], dtype=np.int64)
            adaptor = NuScenesSparse4DAdaptor()
            adapted = adaptor(results)
            self.assertEqual(adapted["points"].data.shape, (2, 5))
            self.assertFalse(adapted["points"].stack)

    def test_agent_map_spatial_attention_and_task_switches(self):
        bs, n_a, n_m, c = 2, 4, 6, 64
        attn = AgentMapSpatialCrossAttention(
            embed_dims=c, num_heads=4, dropout=0.0, batch_first=True, num_map_sample=20
        )
        attn.init_weight()
        # Non-zero mlp weights to verify spatial bias gradient flow
        nn.init.normal_(attn.rel_bias_mlp[-1].weight, std=0.05)

        q = torch.randn(bs, n_a, c, requires_grad=True)
        k = torch.randn(bs, n_m, c, requires_grad=True)
        q_pos = torch.randn(bs, n_a, c)
        k_pos = torch.randn(bs, n_m, c)
        agent_anchors = torch.zeros(bs, n_a, 11)
        agent_anchors[:, :, 7] = 1.0  # cos_yaw = 1
        map_anchors = torch.zeros(bs, n_m, 40)
        for m in range(n_m):
            map_anchors[:, m, 0::2] = float(m) * 3.0
            map_anchors[:, m, 1::2] = torch.linspace(-10.0, 10.0, 20)

        out = attn(
            q, key=k, query_pos=q_pos, key_pos=k_pos,
            agent_anchors=agent_anchors, map_anchors=map_anchors,
        )
        self.assertEqual(out.shape, (bs, n_a, c))
        out.sum().backward()
        self.assertIsNotNone(attn.rel_bias_mlp[-1].weight.grad)

        # Verify task_config switches for Stage 1 (no motion) and single-task ablations
        from projects.mmdet3d_plugin.models.motion import MotionPlanningHead  # noqa
        self.assertIs(SparseMotionHead, MotionPlanningHead)
        self.assertIs(SparseSenseHead, SparseDriveHead)
        self.assertIs(SparseSense, SparseDrive)


if __name__ == "__main__":
    unittest.main(verbosity=2)
