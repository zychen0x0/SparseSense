import os

# PyTorch 2.6+ defaults `torch.load(..., weights_only=True)` which breaks MMEngine loading legacy `.tar` checkpoints
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from mmengine.registry import DefaultScope, init_default_scope
from mmdet3d.registry import (
    DATA_SAMPLERS,
    DATASETS,
    METRICS,
    MODELS,
    TASK_UTILS,
    TRANSFORMS,
)

# Ensure default scope is `mmdet3d` even in standalone scripts / tests outside Runner.from_cfg
if DefaultScope.get_current_instance() is None:
    init_default_scope("mmdet3d")

# Pre-populate upstream OpenMMLab 2.0 registries before plugin `force=True` registrations
import mmdet.models  # noqa: E402,F401

for _reg in (MODELS, DATASETS, TRANSFORMS, METRICS, TASK_UTILS, DATA_SAMPLERS):
    _reg.import_from_location()

from .datasets import *  # noqa: E402,F401,F403
from .models import *  # noqa: E402,F401,F403
from .core.evaluation import *  # noqa: E402,F401,F403
