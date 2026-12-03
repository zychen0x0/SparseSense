import torch
import torch.nn as nn

from mmengine.registry import build_from_cfg
from mmdet3d.registry import MODELS
from mmdet.models.losses import l1_loss, smooth_l1_loss


@MODELS.register_module()
class LinesL1Loss(nn.Module):
    def __init__(self, reduction="mean", loss_weight=1.0, beta=0.5, coords_dim=2):
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.beta = beta
        self.coords_dim = coords_dim

    def forward(
        self,
        pred,
        target,
        weight=None,
        avg_factor=None,
        reduction_override=None,
    ):
        assert reduction_override in (None, "none", "mean", "sum")
        reduction = reduction_override if reduction_override else self.reduction

        if self.beta > 0:
            loss = smooth_l1_loss(
                pred, target, weight, reduction=reduction, avg_factor=avg_factor, beta=self.beta
            )
        else:
            loss = l1_loss(
                pred, target, weight, reduction=reduction, avg_factor=avg_factor
            )

        num_points = max(pred.shape[-1] // self.coords_dim, 1)
        loss = loss / num_points
        return loss * self.loss_weight


@MODELS.register_module()
class SparseLineLoss(nn.Module):
    """2D/3D Polyline Regression + 3D Tangent Direction + Corner-Aware Adaptive Curvature Loss.

    When ``corner_curv_tau > 0``, sharp ground-truth vertices (such as 90-degree intersection curbs,
    V-shaped splitter islands, and rectangular crosswalk corners) automatically receive exponentially
    decayed curvature smoothing weights ``exp(-(1 - cos_theta_gt) / corner_curv_tau)``, preserving
    sharp geometric corners while enforcing smooth 3D road grades on straight and gently curved segments.
    """

    def __init__(
        self,
        loss_line,
        num_sample=20,
        roi_size=(30, 60),
        coords_dim=2,
        dir_loss_weight=0.0,
        curv_loss_weight=0.0,
        corner_curv_tau=0.15,
        dir_eps=1e-6,
    ):
        super().__init__()

        def build(cfg, registry):
            if cfg is None:
                return None
            return build_from_cfg(cfg, registry)

        self.loss_line = build(loss_line, MODELS)
        self.num_sample = num_sample
        self.roi_size = tuple(roi_size)
        self.coords_dim = coords_dim
        self.dir_loss_weight = float(dir_loss_weight)
        self.curv_loss_weight = float(curv_loss_weight)
        self.corner_curv_tau = float(corner_curv_tau)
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

        c_dim = line.shape[-1] // self.num_sample
        pred_pts = line.view(-1, self.num_sample, c_dim)
        tgt_pts = line_target.view(-1, self.num_sample, c_dim)
        if weight is not None:
            w_pts = weight.view(-1, self.num_sample, c_dim).abs().sum(dim=-1) > 0
        else:
            w_pts = torch.ones(
                pred_pts.shape[:2], dtype=torch.bool, device=pred_pts.device
            )

        num_lines = pred_pts.shape[0]
        denom = float(avg_factor) if avg_factor is not None else float(max(num_lines, 1))
        denom = max(denom, 1.0)
        losses = {}

        d_pred = pred_pts[:, 1:, :] - pred_pts[:, :-1, :]
        d_tgt = tgt_pts[:, 1:, :] - tgt_pts[:, :-1, :]
        eps_sq = max(self.dir_eps * self.dir_eps, 1e-10)
        len_tgt = torch.sqrt((d_tgt * d_tgt).sum(dim=-1) + eps_sq)
        len_pred = torch.sqrt((d_pred * d_pred).sum(dim=-1) + eps_sq)
        u_pred = d_pred / len_pred.unsqueeze(-1)
        u_tgt = d_tgt / len_tgt.unsqueeze(-1)

        if self.dir_loss_weight > 0:
            seg_valid = w_pts[:, 1:] & w_pts[:, :-1] & (len_tgt > 1e-4)
            cos_err = (1.0 - (u_pred * u_tgt).sum(dim=-1)) * seg_valid.to(dtype)
            vec_err = smooth_l1_loss(
                d_pred,
                d_tgt,
                weight=seg_valid.unsqueeze(-1).to(dtype),
                reduction="sum",
                beta=0.01,
            )
            seg_scale = denom * max(self.num_sample - 1, 1)
            losses["dir"] = ((cos_err.sum() + vec_err) / seg_scale) * self.dir_loss_weight

        if self.curv_loss_weight > 0:
            dd_pred = pred_pts[:, 2:, :] - 2.0 * pred_pts[:, 1:-1, :] + pred_pts[:, :-2, :]
            dd_tgt = tgt_pts[:, 2:, :] - 2.0 * tgt_pts[:, 1:-1, :] + tgt_pts[:, :-2, :]
            curv_valid = w_pts[:, 2:] & w_pts[:, 1:-1] & w_pts[:, :-2]
            if self.corner_curv_tau > 0:
                # Corner-aware weighting: 1 - cos(angle) between consecutive GT segments
                turn_strength = (1.0 - (u_tgt[:, 1:, :] * u_tgt[:, :-1, :]).sum(dim=-1)).clamp(min=0.0)
                corner_gate = torch.exp(-turn_strength / self.corner_curv_tau)
                curv_w = curv_valid.to(dtype) * corner_gate.detach()
            else:
                curv_w = curv_valid.to(dtype)
            curv_err = smooth_l1_loss(
                dd_pred,
                dd_tgt,
                weight=curv_w.unsqueeze(-1),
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
