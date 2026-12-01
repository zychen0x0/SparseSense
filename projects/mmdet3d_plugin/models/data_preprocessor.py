from typing import Any, Dict
import torch
from mmengine.model import BaseDataPreprocessor
from mmdet3d.registry import MODELS

CPU_ONLY_KEYS = {"img_metas", "vectors", "fut_boxes"}


@MODELS.register_module()
class SparseSenseDataPreprocessor(BaseDataPreprocessor):
    """Move multi-view images, variable-length LiDAR point clouds, and GT tensors to device."""

    def _move_to_device(self, value: Any, key: str = "") -> Any:
        if key in CPU_ONLY_KEYS:
            return value
        if isinstance(value, torch.Tensor):
            return value.to(self.device, non_blocking=self._non_blocking)
        if isinstance(value, list):
            return [self._move_to_device(v, key) for v in value]
        if isinstance(value, tuple):
            return tuple(self._move_to_device(v, key) for v in value)
        if isinstance(value, dict):
            return {k: self._move_to_device(v, k) for k, v in value.items()}
        return value

    def forward(self, data: Dict[str, Any], training: bool = False) -> Dict[str, Any]:
        return {k: self._move_to_device(v, k) for k, v in data.items()}
