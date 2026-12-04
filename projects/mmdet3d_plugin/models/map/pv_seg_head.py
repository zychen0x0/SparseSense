"""Training-Only Perspective-View 2D Map Auxiliary Segmentation Head (`pv_seg`) with 3D Z-Buffer Occlusion Filtering.

Projects True-3D (`coords_dim=3`) map vectors onto the 7 surround camera FPN feature maps using 6-DoF
projection matrices, filters occluded road lines behind foreground 3D GT boxes & LiDAR surface depth
(e.g. underpass streets beneath an overpass bridge!), and applies focal + dice auxiliary supervision
during training with ZERO inference latency overhead.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule, bias_init_with_prob
from mmdet3d.registry import MODELS


@MODELS.register_module()
class PerspectiveViewMapAuxHead(BaseModule):
    def __init__(
        self,
        in_channels: int = 256,
        feat_channels: int = 128,
        num_classes: int = 3,
        line_thickness: int = 2,
        loss_weight: float = 1.0,
        max_depth: float = 55.0,
        z_buffer_margin: float = 1.25,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_classes = num_classes
        self.line_thickness = int(line_thickness)
        self.loss_weight = float(loss_weight)
        self.max_depth = float(max_depth)
        self.z_buffer_margin = float(z_buffer_margin)

        self.seg_conv = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, num_classes, kernel_size=1),
        )

    def init_weights(self):
        bias_init = bias_init_with_prob(0.02)
        nn.init.constant_(self.seg_conv[-1].bias, bias_init)

    def forward(self, pv_feat_level0: torch.Tensor) -> torch.Tensor:
        """Args:
            pv_feat_level0: ``(B, N_cam, C, H_f, W_f)``
        Returns:
            logits: ``(B, N_cam, num_classes, H_f, W_f)``
        """
        bs, n_cam, c, hf, wf = pv_feat_level0.shape
        logits = self.seg_conv(pv_feat_level0.reshape(bs * n_cam, c, hf, wf))
        return logits.reshape(bs, n_cam, self.num_classes, hf, wf)

    @torch.no_grad()
    def _rasterize_pv_targets(
        self,
        logits: torch.Tensor,
        data: dict,
    ) -> torch.Tensor:
        bs, n_cam, n_cls, hf, wf = logits.shape
        device = logits.device
        targets = torch.zeros((bs, n_cam, n_cls, hf, wf), dtype=logits.dtype, device=device)
        ignore = torch.zeros((bs, n_cam, n_cls, hf, wf), dtype=torch.bool, device=device)
        proj_mats = data.get("projection_mat")
        img_wh = data.get("image_wh")
        gt_map_pts_list = data.get("gt_map_pts")
        gt_map_labels_list = data.get("gt_map_labels")
        if proj_mats is None or img_wh is None or gt_map_pts_list is None or gt_map_labels_list is None:
            return targets, ignore

        points_list = data.get("points")
        proj_f = proj_mats.to(device=device, dtype=torch.float32)
        wh_f = img_wh.to(device=device, dtype=torch.float32)
        t_steps = torch.linspace(0.0, 1.0, 24, device=device, dtype=torch.float32)

        for b in range(bs):
            pts_m = gt_map_pts_list[b]
            lbl_m = gt_map_labels_list[b]
            if len(lbl_m) == 0:
                continue
            lbl_t = lbl_m.to(device=device, dtype=torch.long)
            valid_cls = (lbl_t >= 0) & (lbl_t < n_cls)
            if not valid_cls.any():
                continue

            raw = (pts_m[:, 0] if pts_m.dim() == 4 else pts_m).to(device=device, dtype=torch.float32)
            raw = raw[valid_cls]
            lbl_t = lbl_t[valid_cls]
            if raw.shape[-1] == 2:
                z_col = torch.full(raw.shape[:-1] + (1,), -1.84, device=device, dtype=torch.float32)
                raw = torch.cat([raw, z_col], dim=-1)

            P = proj_f[b]  # (N_cam, 4, 4)
            sx = wf / wh_f[b, :, 0].clamp(min=1.0)
            sy = hf / wh_f[b, :, 1].clamp(min=1.0)

            # 1. Batched 7-camera t=0 keyframe LiDAR Z-Buffer on GPU/CPU tensor
            zbuf_grid = None
            if points_list is not None and b < len(points_list) and len(points_list[b]) > 0:
                pts_b = points_list[b].to(device=device, dtype=torch.float32)
                if pts_b.shape[-1] >= 5:
                    kf_m = pts_b[:, 4].abs() < 1e-3
                    if kf_m.any():
                        pts_b = pts_b[kf_m]
                xyz = pts_b[:: max(1, len(pts_b) // 16000), :3]
                if len(xyz) > 0:
                    lp = torch.einsum("cij,mj->cmi", P[:, :3, :3], xyz) + P[:, None, :3, 3]
                    lz = lp[..., 2]
                    lu = (lp[..., 0] / lz.clamp(min=1e-3) * sx[:, None]).clamp(-2.0, float(wf + 1)).long()
                    lv = (lp[..., 1] / lz.clamp(min=1e-3) * sy[:, None]).clamp(-2.0, float(hf + 1)).long()
                    vm = (lz > 0.5) & (lz < self.max_depth) & (lu >= 0) & (lu < wf) & (lv >= 0) & (lv < hf)
                    if vm.any():
                        zbuf_flat = torch.full((n_cam * hf * wf,), float("inf"), device=device, dtype=torch.float32)
                        c_ids, m_ids = torch.where(vm)
                        pix_idx = c_ids * (hf * wf) + lv[c_ids, m_ids] * wf + lu[c_ids, m_ids]
                        zbuf_flat.scatter_reduce_(0, pix_idx, lz[c_ids, m_ids], reduce="amin", include_self=True)
                        z2d = zbuf_flat.view(n_cam, 1, hf, wf)
                        neg_z = torch.where(torch.isfinite(z2d), -z2d, torch.full_like(z2d, -1e6))
                        eroded = (-F.max_pool2d(neg_z, kernel_size=3, stride=1, padding=1)).squeeze(1)
                        zbuf_grid = torch.where(
                            eroded < 5e5,
                            eroded,
                            torch.full((n_cam, hf, wf), float("inf"), device=device, dtype=torch.float32),
                        )

            # 2. Vectorized 7-camera dense 3D polyline rasterization with Z-Buffer occlusion gating
            p0 = raw[:, :-1, :]
            p1 = raw[:, 1:, :]
            pts_dense = (p0.unsqueeze(2) + (p1 - p0).unsqueeze(2) * t_steps[None, None, :, None]).flatten(1, 2)
            cp = torch.einsum("cij,gpj->cgpi", P[:, :3, :3], pts_dense) + P[:, None, None, :3, 3]
            cz = cp[..., 2]
            cu = (cp[..., 0] / cz.clamp(min=1e-3) * sx[:, None, None]).clamp(-2.0, float(wf + 1)).round().long()
            cv_p = (cp[..., 1] / cz.clamp(min=1e-3) * sy[:, None, None]).clamp(-2.0, float(hf + 1)).round().long()
            keep = (cz >= 0.6) & (cz <= self.max_depth) & (cu >= 0) & (cu < wf) & (cv_p >= 0) & (cv_p < hf)

            cu_c = cu.clamp(0, wf - 1)
            cv_c = cv_p.clamp(0, hf - 1)
            occluded = torch.zeros_like(keep)
            if zbuf_grid is not None:
                c_grid = torch.arange(n_cam, device=device)[:, None, None].expand_as(cu_c)
                zb_val = zbuf_grid[c_grid, cv_c, cu_c]
                # Depth-adaptive tolerance absorbs LiDAR range noise & calibration error at long range
                margin = torch.clamp(0.03 * cz, min=self.z_buffer_margin)
                visible = (~torch.isfinite(zb_val)) | (cz <= zb_val + margin)
                occluded = keep & ~visible
                keep = keep & visible

            canvas = torch.zeros((n_cam, n_cls, hf, wf), device=device, dtype=torch.float32)
            if keep.any():
                ci, gi, pi = torch.where(keep)
                canvas[ci, lbl_t[gi], cv_c[ci, gi, pi], cu_c[ci, gi, pi]] = 1.0
            if occluded.any():
                # Occluded map pixels are neither positive nor negative: excluded from the loss (ignore)
                ign = torch.zeros((n_cam, n_cls, hf, wf), device=device, dtype=torch.float32)
                oi, og, op = torch.where(occluded)
                ign[oi, lbl_t[og], cv_c[oi, og, op], cu_c[oi, og, op]] = 1.0
                if self.line_thickness >= 2:
                    ign = F.max_pool2d(ign, kernel_size=3, stride=1, padding=1)
                ignore[b] = ign.bool()
            if keep.any():
                if self.line_thickness >= 2:
                    canvas = F.max_pool2d(canvas, kernel_size=3, stride=1, padding=1)
                targets[b] = canvas.to(dtype=logits.dtype)
        ignore = ignore & (targets < 0.5)
        return targets, ignore

    def loss(self, pv_feat_level0: torch.Tensor, data: dict) -> Dict[str, torch.Tensor]:
        logits = self.forward(pv_feat_level0).float()
        targets, ignore = self._rasterize_pv_targets(logits, data)
        targets = targets.float()
        valid_w = (~ignore).float()

        # Sigmoid Focal Loss + Soft Dice Loss for thin road marking structures (occluded pixels ignored)
        probs = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = 0.25 * targets + 0.75 * (1.0 - targets)
        focal = (alpha_t * ((1.0 - p_t) ** 2.0) * ce * valid_w).sum() / valid_w.sum().clamp(min=1.0)

        probs_v = probs * valid_w
        inter = (probs_v * targets).sum(dim=(-2, -1))
        denom = probs_v.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1.0
        has_fg = targets.sum(dim=(-2, -1)) > 0
        if has_fg.any():
            dice = (1.0 - (2.0 * inter[has_fg] + 1.0) / denom[has_fg]).mean()
        else:
            dice = logits.sum() * 0.0

        return {"loss_pv_map_seg": (focal * 4.0 + dice) * self.loss_weight}
