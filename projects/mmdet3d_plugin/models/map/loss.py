import torch
import torch.nn as nn

from mmengine.registry import build_from_cfg
from mmdet3d.registry import MODELS
from mmdet.models.losses import l1_loss, smooth_l1_loss


@MODELS.register_module()
class LinesL1Loss(nn.Module):

    def __init__(self, reduction='mean', loss_weight=1.0, beta=0.5):
        """
            L1 loss. The same as the smooth L1 loss
            Args:
                reduction (str, optional): The method to reduce the loss.
                    Options are "none", "mean" and "sum".
                loss_weight (float, optional): The weight of loss.
        """

        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.beta = beta

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None):
        """Forward function.
        Args:
            pred (torch.Tensor): The prediction.
                shape: [bs, ...]
            target (torch.Tensor): The learning target of the prediction.
                shape: [bs, ...]
            weight (torch.Tensor, optional): The weight of loss for each
                prediction. Defaults to None. 
                it's useful when the predictions are not all valid.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None.
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)

        if self.beta > 0:
            loss = smooth_l1_loss(
                pred, target, weight, reduction=reduction, avg_factor=avg_factor, beta=self.beta)
        
        else:
            loss = l1_loss(
                pred, target, weight, reduction=reduction, avg_factor=avg_factor)
        
        num_points = pred.shape[-1] // 2
        loss = loss / num_points

        return loss*self.loss_weight


@MODELS.register_module()
class SparseLineLoss(nn.Module):
    def __init__(
        self,
        loss_line,
        num_sample=20,
        roi_size=(30, 60),
        dir_loss_weight=0.0,
        curv_loss_weight=0.0,
        dir_eps=1e-6,
    ):
        super().__init__()

        def build(cfg, registry):
            if cfg is None:
                return None
            return build_from_cfg(cfg, registry)

        self.loss_line = build(loss_line, MODELS)
        self.num_sample = num_sample
        self.roi_size = roi_size
        self.dir_loss_weight = float(dir_loss_weight)
        self.curv_loss_weight = float(curv_loss_weight)
        self.dir_eps = float(dir_eps)

    def _compute_geometric_continuity_losses(
        self, line, line_target, weight=None, avg_factor=None
    ):
        dtype = line.dtype
        if line.shape[0] == 0 or self.num_sample < 3:
            zero = line.sum() * 0.0
            losses = {}
            if self.dir_loss_weight > 0:
                losses["dir"] = zero
            if self.curv_loss_weight > 0:
                losses["curv"] = zero
            return losses

        pred_pts = line.view(-1, self.num_sample, 2)
        tgt_pts = line_target.view(-1, self.num_sample, 2)
        if weight is not None:
            w_pts = weight.view(-1, self.num_sample, 2).abs().sum(dim=-1) > 0
        else:
            w_pts = torch.ones(
                pred_pts.shape[:2], dtype=torch.bool, device=pred_pts.device
            )

        num_lines = pred_pts.shape[0]
        denom = float(avg_factor) if avg_factor is not None else float(max(num_lines, 1))
        denom = max(denom, 1.0)
        losses = {}

        if self.dir_loss_weight > 0:
            d_pred = pred_pts[:, 1:, :] - pred_pts[:, :-1, :]
            d_tgt = tgt_pts[:, 1:, :] - tgt_pts[:, :-1, :]
            len_tgt = torch.linalg.norm(d_tgt, dim=-1)
            seg_valid = w_pts[:, 1:] & w_pts[:, :-1] & (len_tgt > 1e-4)
            len_pred = torch.linalg.norm(d_pred, dim=-1)
            u_pred = d_pred / len_pred.unsqueeze(-1).clamp(min=self.dir_eps)
            u_tgt = d_tgt / len_tgt.unsqueeze(-1).clamp(min=self.dir_eps)
            cos_err = (1.0 - (u_pred * u_tgt).sum(dim=-1)) * seg_valid.to(dtype)
            vec_err = smooth_l1_loss(
                d_pred,
                d_tgt,
                weight=seg_valid.unsqueeze(-1).to(dtype),
                reduction="sum",
                beta=0.01,
            )
            seg_scale = denom * max(self.num_sample - 1, 1)
            losses["dir"] = (
                (cos_err.sum() + vec_err) / seg_scale
            ) * self.dir_loss_weight

        if self.curv_loss_weight > 0:
            dd_pred = pred_pts[:, 2:, :] - 2.0 * pred_pts[:, 1:-1, :] + pred_pts[:, :-2, :]
            dd_tgt = tgt_pts[:, 2:, :] - 2.0 * tgt_pts[:, 1:-1, :] + tgt_pts[:, :-2, :]
            curv_valid = w_pts[:, 2:] & w_pts[:, 1:-1] & w_pts[:, :-2]
            curv_err = smooth_l1_loss(
                dd_pred,
                dd_tgt,
                weight=curv_valid.unsqueeze(-1).to(dtype),
                reduction="sum",
                beta=0.01,
            )
            curv_scale = denom * max(self.num_sample - 2, 1)
            losses["curv"] = (curv_err / curv_scale) * self.curv_loss_weight

        return losses

    def forward(
        self,
        line,
        line_target,
        weight=None,
        avg_factor=None,
        prefix="",
        suffix="",
        **kwargs,
    ):

        output = {}
        line = self.normalize_line(line)
        line_target = self.normalize_line(line_target)
        line_loss = self.loss_line(
            line, line_target, weight=weight, avg_factor=avg_factor
        )
        output[f"{prefix}loss_line{suffix}"] = line_loss

        if self.dir_loss_weight > 0 or self.curv_loss_weight > 0:
            geo_losses = self._compute_geometric_continuity_losses(
                line, line_target, weight=weight, avg_factor=avg_factor
            )
            if "dir" in geo_losses:
                output[f"{prefix}loss_line_dir{suffix}"] = geo_losses["dir"]
            if "curv" in geo_losses:
                output[f"{prefix}loss_line_curv{suffix}"] = geo_losses["curv"]

        return output

    def normalize_line(self, line):
        if line.shape[0] == 0:
            return line

        line = line.view(line.shape[:-1] + (self.num_sample, -1))
        
        origin = -line.new_tensor([self.roi_size[0]/2, self.roi_size[1]/2])
        line = line - origin

        # transform from range [0, 1] to (0, 1)
        eps = 1e-5
        norm = line.new_tensor([self.roi_size[0], self.roi_size[1]]) + eps
        line = line / norm
        line = line.flatten(-2, -1)

        return line
