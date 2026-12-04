import torch
import numpy as np
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from mmdet.models.task_modules.assigners import AssignResult, BaseAssigner
from mmdet3d.registry import TASK_UTILS

from ..base_target import BaseTargetWithDenoising


@TASK_UTILS.register_module()
class SparsePoint3DTarget(BaseTargetWithDenoising):
    def __init__(
        self,
        assigner=None,
        num_dn_groups=0,
        dn_noise_scale=0.5,
        max_dn_gt=32,
        add_neg_dn=True,
        num_temp_dn_groups=0,
        num_cls=3,
        num_sample=20,
        roi_size=(30, 60),
        coords_dim=2,
    ):
        super(SparsePoint3DTarget, self).__init__(num_dn_groups, num_temp_dn_groups)
        self.assigner = TASK_UTILS.build(assigner)
        self.dn_noise_scale = dn_noise_scale
        self.max_dn_gt = max_dn_gt
        self.add_neg_dn = add_neg_dn

        self.num_cls = num_cls
        self.num_sample = num_sample
        self.roi_size = tuple(roi_size)
        self.coords_dim = coords_dim

    def sample(
        self,
        cls_preds,
        pts_preds,
        cls_targets,
        pts_targets,
    ):
        pts_targets = [x.flatten(2, 3) if len(x.shape) == 4 else x for x in pts_targets]
        # Launch all GPU cost computations across the batch before syncing to CPU
        gpu_pairs = []
        for cls_pred, pts_pred, cls_target, pts_target in zip(
            cls_preds, pts_preds, cls_targets, pts_targets
        ):
            if pts_target.size(0) == 0 or pts_pred.size(0) == 0:
                gpu_pairs.append((None, None))
                continue
            pts_pred_n = self.normalize_line(pts_pred)
            pts_target_n = self.normalize_line(pts_target)
            preds = dict(lines=pts_pred_n, scores=cls_pred)
            gts = dict(lines=pts_target_n, labels=cls_target)
            if self.assigner.cost.reg_cost.permute:
                c_mat, perm_idx = self.assigner.cost(preds, gts, False)
            else:
                c_mat, perm_idx = self.assigner.cost(preds, gts, False), None
            gpu_pairs.append((c_mat.detach(), perm_idx))

        cpu_costs = [c.cpu() if c is not None else None for c, _ in gpu_pairs]
        indices = []
        for c_cpu, (_, perm_idx) in zip(cpu_costs, gpu_pairs):
            if c_cpu is None:
                indices.append((None, None, None))
            else:
                cost_np = np.nan_to_num(c_cpu.numpy(), nan=1e8, posinf=1e8, neginf=-1e8)
                r_ind, c_ind = linear_sum_assignment(cost_np)
                indices.append((r_ind, c_ind, perm_idx))

        bs, num_pred, num_cls = cls_preds.shape
        output_cls_target = cls_preds.new_full([bs, num_pred], fill_value=num_cls, dtype=torch.long)
        output_box_target = pts_preds.new_zeros(pts_preds.shape)
        output_reg_weights = pts_preds.new_zeros(pts_preds.shape)
        for i, (pred_idx, target_idx, gt_permute_index) in enumerate(indices):
            if pred_idx is None or len(cls_targets[i]) == 0:
                continue
            permute_idx = gt_permute_index[pred_idx, target_idx]
            output_cls_target[i, pred_idx] = cls_targets[i][target_idx]
            output_box_target[i, pred_idx] = pts_targets[i][target_idx, permute_idx]
            output_reg_weights[i, pred_idx] = 1.0

        return output_cls_target, output_box_target, output_reg_weights

    def normalize_line(self, line):
        if line.shape[0] == 0:
            return line
        line = line.view(line.shape[:-1] + (self.num_sample, -1))
        c_dim = line.shape[-1]
        if c_dim == 3:
            z_span = self.roi_size[2] if len(self.roi_size) >= 3 else 12.0
            dims = [self.roi_size[0], self.roi_size[1], z_span]
        else:
            dims = [self.roi_size[0], self.roi_size[1]]
        origin = -line.new_tensor([d / 2.0 for d in dims])
        norm = line.new_tensor(dims) + 1e-5
        line = (line - origin) / norm
        return line.flatten(-2, -1)


@TASK_UTILS.register_module()
class HungarianLinesAssigner(BaseAssigner):
    def __init__(self, cost=dict, **kwargs):
        self.cost = TASK_UTILS.build(cost)

    def assign(
        self,
        preds: dict,
        gts: dict,
        ignore_cls_cost=False,
        gt_bboxes_ignore=None,
        eps=1e-7,
    ):
        assert gt_bboxes_ignore is None, "Only case when gt_bboxes_ignore is None is supported."
        num_gts, num_lines = gts["lines"].size(0), preds["lines"].size(0)
        if num_gts == 0 or num_lines == 0:
            return None, None, None

        gt_permute_idx = None
        if self.cost.reg_cost.permute:
            cost, gt_permute_idx = self.cost(preds, gts, ignore_cls_cost)
        else:
            cost = self.cost(preds, gts, ignore_cls_cost)

        cost = cost.detach().cpu().numpy()
        cost = np.nan_to_num(cost, nan=1e8, posinf=1e8, neginf=-1e8)
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        return matched_row_inds, matched_col_inds, gt_permute_idx
