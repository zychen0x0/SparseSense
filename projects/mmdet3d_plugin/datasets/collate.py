from typing import Any, Dict, Sequence
import numpy as np
import torch
from mmengine.registry import FUNCTIONS

STACK_TENSOR_KEYS = {
    "img",
    "timestamp",
    "projection_mat",
    "image_wh",
    "focal",
    "cam_intrinsic",
    "ego_status",
    "gt_ego_fut_trajs",
    "gt_ego_fut_masks",
    "gt_ego_fut_cmd",
}

LIST_KEYS = {
    "points",
    "gt_bboxes_3d",
    "gt_labels_3d",
    "gt_map_labels",
    "gt_map_pts",
    "gt_agent_fut_trajs",
    "gt_agent_fut_masks",
    "img_metas",
    "vectors",
    "fut_boxes",
}


def _to_tensor_preserve_precision(val: Any, key: str) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        if key == "timestamp":
            return val.to(dtype=torch.float64)
        return val
    if key == "timestamp":
        return torch.as_tensor(val, dtype=torch.float64)
    if isinstance(val, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(val))
    return torch.as_tensor(val)


@FUNCTIONS.register_module()
def sparsesense_collate(data_batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if len(data_batch) == 0:
        return {}
    first = data_batch[0]
    batched: Dict[str, Any] = {}
    for key in first.keys():
        values = [sample[key] for sample in data_batch]
        if key == "gt_depth":
            num_levels = len(values[0])
            batched[key] = [
                torch.stack(
                    [_to_tensor_preserve_precision(v[lvl], key).float() for v in values],
                    dim=0,
                )
                for lvl in range(num_levels)
            ]
        elif key in STACK_TENSOR_KEYS:
            tensors = [_to_tensor_preserve_precision(v, key) for v in values]
            batched[key] = torch.stack(tensors, dim=0)
        elif key in LIST_KEYS:
            batched[key] = values
        elif isinstance(values[0], torch.Tensor):
            same_shape = all(v.shape == values[0].shape for v in values)
            batched[key] = torch.stack(values, dim=0) if same_shape else values
        else:
            batched[key] = values
    return batched
