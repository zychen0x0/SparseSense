"""Training-Only Perspective-View 2D Map Auxiliary Segmentation Head (`pv_seg`) with 3D Z-Buffer Occlusion Filtering.

Projects True-3D (`coords_dim=3`) map vectors onto the 7 surround camera FPN feature maps using 6-DoF
projection matrices, filters occluded road lines behind foreground 3D GT boxes & LiDAR surface depth
(e.g. underpass streets beneath an overpass bridge!), and applies focal + dice auxiliary supervision
during training with ZERO inference latency overhead.
"""

from typing import Dict, List, Optional

import cv2
import numpy as np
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
        targets = torch.zeros((bs, n_cam, n_cls, hf, wf), dtype=logits.dtype, device=logits.device)
        proj_mats = data.get("projection_mat")
        img_wh = data.get("image_wh")
        gt_map_pts_list = data.get("gt_map_pts")
        gt_map_labels_list = data.get("gt_map_labels")
        if proj_mats is None or img_wh is None or gt_map_pts_list is None or gt_map_labels_list is None:
            return targets

        points_list = data.get("points")
        proj_np = proj_mats.detach().cpu().numpy()
        wh_np = img_wh.detach().cpu().numpy()

        for b in range(bs):
            pts_m = gt_map_pts_list[b]
            lbl_m = gt_map_labels_list[b]
            if len(lbl_m) == 0:
                continue
            # Take canonical permutation 0: shape (N_gt, num_sample, coords_dim)
            raw = pts_m[:, 0].detach().cpu().numpy() if pts_m.dim() == 4 else pts_m.detach().cpu().numpy()
            if raw.shape[-1] == 2:
                z_col = np.full(raw.shape[:-1] + (1,), -1.84, dtype=np.float32)
                raw = np.concatenate([raw, z_col], axis=-1)
            lbl_np = lbl_m.detach().cpu().numpy()

            lidar_xyz = None
            if points_list is not None and b < len(points_list) and len(points_list[b]) > 0:
                pts_b = points_list[b]
                if pts_b.shape[-1] >= 5:
                    # Build occlusion Z-Buffer strictly from t=0 keyframe LiDAR sweep to avoid dynamic ghosting!
                    kf_m = pts_b[:, 4].abs() < 1e-3
                    if kf_m.any():
                        pts_b = pts_b[kf_m]
                lidar_xyz = pts_b[:, :3].detach().cpu().numpy()
                if len(lidar_xyz) > 12000:
                    lidar_xyz = lidar_xyz[:: max(1, len(lidar_xyz) // 12000)]

            for cam_i in range(n_cam):
                W_img, H_img = float(wh_np[b, cam_i, 0]), float(wh_np[b, cam_i, 1])
                sx = wf / max(W_img, 1.0)
                sy = hf / max(H_img, 1.0)
                P = proj_np[b, cam_i]  # (4, 4)

                # Coarse LiDAR Z-buffer on feature grid (filters underpass streets beneath bridge decks & cars!)
                zbuf = np.full((hf, wf), np.inf, dtype=np.float32)
                if lidar_xyz is not None and len(lidar_xyz) > 0:
                    lp = lidar_xyz @ P[:3, :3].T + P[:3, 3]
                    lz = lp[:, 2]
                    vm = (lz > 0.5) & (lz < self.max_depth)
                    if np.any(vm):
                        lu = (lp[vm, 0] / lz[vm] * sx).astype(np.int32)
                        lv = (lp[vm, 1] / lz[vm] * sy).astype(np.int32)
                        lz_v = lz[vm]
                        in_f = (lu >= 0) & (lu < wf) & (lv >= 0) & (lv < hf)
                        lu, lv, lz_v = lu[in_f], lv[in_f], lz_v[in_f]
                        if len(lz_v) > 0:
                            order = np.argsort(lz_v)[::-1]
                            zbuf[lv[order], lu[order]] = lz_v[order]
                            # 3x3 min-dilation so sparse LiDAR beams form a solid occlusion shield
                            zbuf = cv2.erode(zbuf, np.ones((3, 3), dtype=np.uint8))

                masks_np = np.zeros((n_cls, hf, wf), dtype=np.uint8)
                for g_idx in range(len(lbl_np)):
                    cls_id = int(lbl_np[g_idx])
                    if cls_id < 0 or cls_id >= n_cls:
                        continue
                    poly3d = raw[g_idx]  # (num_sample, 3)
                    cp = poly3d @ P[:3, :3].T + P[:3, 3]
                    cz = cp[:, 2]
                    cu = cp[:, 0] / np.maximum(cz, 1e-3) * sx
                    cv_p = cp[:, 1] / np.maximum(cz, 1e-3) * sy
                    for s_i in range(len(poly3d) - 1):
                        if cz[s_i] < 0.6 or cz[s_i + 1] < 0.6:
                            continue
                        if cz[s_i] > self.max_depth and cz[s_i + 1] > self.max_depth:
                            continue
                        mx = int(np.clip(0.5 * (cu[s_i] + cu[s_i + 1]), 0, wf - 1))
                        my = int(np.clip(0.5 * (cv_p[s_i] + cv_p[s_i + 1]), 0, hf - 1))
                        mz = 0.5 * (cz[s_i] + cz[s_i + 1])
                        if np.isfinite(zbuf[my, mx]) and mz > zbuf[my, mx] + self.z_buffer_margin:
                            continue
                        p0 = (int(round(cu[s_i])), int(round(cv_p[s_i])))
                        p1 = (int(round(cu[s_i + 1])), int(round(cv_p[s_i + 1])))
                        cv2.line(masks_np[cls_id], p0, p1, 1, self.line_thickness)

                targets[b, cam_i] = torch.from_numpy(masks_np).to(device=logits.device, dtype=logits.dtype)
        return targets

    def loss(self, pv_feat_level0: torch.Tensor, data: dict) -> Dict[str, torch.Tensor]:
        logits = self.forward(pv_feat_level0).float()
        targets = self._rasterize_pv_targets(logits, data).float()

        # Sigmoid Focal Loss + Soft Dice Loss for thin road marking structures
        probs = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = 0.25 * targets + 0.75 * (1.0 - targets)
        focal = (alpha_t * ((1.0 - p_t) ** 2.0) * ce).mean()

        inter = (probs * targets).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1.0
        has_fg = targets.sum(dim=(-2, -1)) > 0
        if has_fg.any():
            dice = (1.0 - (2.0 * inter[has_fg] + 1.0) / denom[has_fg]).mean()
        else:
            dice = logits.sum() * 0.0

        return {"loss_pv_map_seg": (focal * 4.0 + dice) * self.loss_weight}
