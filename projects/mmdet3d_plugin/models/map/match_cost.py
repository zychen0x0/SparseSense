from inspect import signature
import torch
from torch.nn.functional import smooth_l1_loss
from mmengine.structures import InstanceData
from mmdet3d.registry import TASK_UTILS


@TASK_UTILS.register_module()
class LinesL1Cost(object):
    def __init__(self, weight=1.0, beta=0.0, permute=False, coords_dim=2):
        self.weight = weight
        self.permute = permute
        self.beta = beta
        self.coords_dim = coords_dim

    def __call__(self, lines_pred, gt_lines, **kwargs):
        if self.permute:
            assert len(gt_lines.shape) == 3
        else:
            assert len(gt_lines.shape) == 2

        num_pred, num_gt = len(lines_pred), len(gt_lines)
        if self.permute:
            gt_lines = gt_lines.flatten(0, 1)

        num_pts = max(lines_pred.shape[-1] // self.coords_dim, 1)

        if self.beta > 0:
            lines_pred = lines_pred.unsqueeze(1).repeat(1, len(gt_lines), 1)
            gt_lines = gt_lines.unsqueeze(0).repeat(num_pred, 1, 1)
            dist_mat = smooth_l1_loss(
                lines_pred, gt_lines, reduction="none", beta=self.beta
            ).sum(-1)
        else:
            dist_mat = torch.cdist(lines_pred, gt_lines, p=1)

        dist_mat = dist_mat / num_pts

        if self.permute:
            dist_mat = dist_mat.view(num_pred, num_gt, -1)
            dist_mat, gt_permute_index = torch.min(dist_mat, 2)
            return dist_mat * self.weight, gt_permute_index

        return dist_mat * self.weight


@TASK_UTILS.register_module()
class MapQueriesCost(object):
    def __init__(self, cls_cost, reg_cost, iou_cost=None):
        self.cls_cost = TASK_UTILS.build(cls_cost)
        self.reg_cost = TASK_UTILS.build(reg_cost)
        self.iou_cost = TASK_UTILS.build(iou_cost) if iou_cost is not None else None
        params = list(signature(self.cls_cost.__call__).parameters.keys())
        self._cls_uses_instance_data = len(params) >= 1 and params[0] == "pred_instances"

    def _compute_cls_cost(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        safe_scores = scores.float().clamp(-15.0, 15.0)
        if self._cls_uses_instance_data:
            pred_inst = InstanceData(scores=safe_scores)
            gt_inst = InstanceData(labels=labels)
            return self.cls_cost(pred_inst, gt_inst)
        return self.cls_cost(safe_scores, labels)

    def __call__(self, preds: dict, gts: dict, ignore_cls_cost: bool):
        cls_cost = self._compute_cls_cost(preds["scores"], gts["labels"])
        reg_cost = self.reg_cost(preds["lines"], gts["lines"])
        if self.reg_cost.permute:
            reg_cost, gt_permute_idx = reg_cost

        cost = reg_cost if ignore_cls_cost else (cls_cost + reg_cost)
        if self.iou_cost is not None:
            cost = cost + self.iou_cost(preds["lines"], gts["lines"])

        if self.reg_cost.permute:
            return cost, gt_permute_idx
        return cost
