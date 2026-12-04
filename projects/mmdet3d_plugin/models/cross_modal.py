from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmengine.model import constant_init, xavier_init
from mmdet3d.registry import MODELS

from .blocks import DeformableFeatureAggregation


@MODELS.register_module()
class CrossModalSparseAggregation(DeformableFeatureAggregation):
    """Dual-branch cross-modal sparse sampling and adaptive gated fusion module.

    Samples multi-view camera FPN feature maps and multi-scale LiDAR BEV feature maps
    at shared 3D anchor keypoints in LiDAR coordinates, optionally augmented with the
    physical ground geometry & intensity prior (for vectorized map polylines), and
    fuses both modalities via query-conditioned adaptive gating.

    Args:
        num_pts_levels (int): Number of multi-scale LiDAR BEV feature levels.
        point_cloud_range (Sequence[float]): [x_min, y_min, z_min, x_max, y_max, z_max].
        fusion_mode (str): One of ``"img_only"``, ``"add"``, or ``"gated"``.
        use_ground_prior (bool): Whether to sample the 5-channel physical ground
            geometry & intensity prior map (recommended for ``map_head``).
        use_height_embed (bool): Whether to condition LiDAR features on keypoint Z height.
        ground_height (float): Reference ground height in LiDAR coordinates.
        modality_drop_prob (float): Stochastic single-modality dropout probability during
            training for sensor degradation robustness.
    """

    def __init__(
        self,
        num_pts_levels: int = 3,
        point_cloud_range: Sequence[float] = (-57.6, -57.6, -5.0, 57.6, 57.6, 3.0),
        fusion_mode: str = "gated",
        use_ground_prior: bool = False,
        use_height_embed: bool = True,
        ground_height: float = -1.84023,
        modality_drop_prob: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert fusion_mode in ("img_only", "add", "gated"), (
            f"Unsupported fusion_mode: {fusion_mode}"
        )
        self.num_pts_levels = num_pts_levels
        self.point_cloud_range = list(point_cloud_range)
        self.fusion_mode = fusion_mode
        self.use_ground_prior = use_ground_prior
        self.use_height_embed = use_height_embed
        self.ground_height = float(ground_height)
        self.modality_drop_prob = float(modality_drop_prob)

        if self.fusion_mode != "img_only":
            self.pts_weights_fc = Linear(
                self.embed_dims,
                self.num_groups * self.num_pts_levels * self.num_pts,
            )
            if self.use_height_embed:
                self.pts_z_fc = Linear(1, self.embed_dims)
            else:
                self.pts_z_fc = None

            if self.use_ground_prior:
                self.ground_prior_proj = nn.Sequential(
                    Linear(5, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(inplace=True),
                    Linear(64, self.embed_dims),
                )
            else:
                self.ground_prior_proj = None

            if self.fusion_mode == "add":
                self.pts_proj = Linear(self.embed_dims, self.embed_dims)
                self.gate_net = None
                self.fusion_proj = None
            else:  # gated
                self.pts_proj = nn.Sequential(
                    Linear(self.embed_dims, self.embed_dims),
                    nn.LayerNorm(self.embed_dims),
                )
                self.gate_net = nn.Sequential(
                    Linear(self.embed_dims * 3, self.embed_dims),
                    nn.ReLU(inplace=True),
                    Linear(self.embed_dims, self.embed_dims * 2),
                )
                self.fusion_proj = nn.Sequential(
                    Linear(self.embed_dims * 2, self.embed_dims),
                    nn.LayerNorm(self.embed_dims),
                )
                self.fusion_scale = nn.Parameter(
                    torch.full((1, 1, self.embed_dims), 0.1)
                )
        else:
            self.pts_weights_fc = None
            self.pts_z_fc = None
            self.ground_prior_proj = None
            self.pts_proj = None
            self.gate_net = None
            self.fusion_proj = None
            self.fusion_scale = None

    def init_weight(self):
        super().init_weight()
        if self.pts_weights_fc is not None:
            constant_init(self.pts_weights_fc, val=0.0, bias=0.0)
        if self.fusion_proj is not None:
            xavier_init(self.fusion_proj[0], distribution="uniform", bias=0.0)

    def _project_points_to_bev_grid(
        self,
        key_points: torch.Tensor,
        pc_range: Sequence[float],
    ) -> torch.Tensor:
        """Map LiDAR-frame 3D keypoints ``(B, N_q, N_pts, 3)`` to ``[-1, 1]`` BEV grid."""
        x_min, y_min, _, x_max, y_max, _ = pc_range
        u = 2.0 * (key_points[..., 0] - x_min) / (x_max - x_min) - 1.0
        v = 2.0 * (key_points[..., 1] - y_min) / (y_max - y_min) - 1.0
        return torch.stack([u, v], dim=-1)

    def _sample_lidar_features(
        self,
        instance_feature: torch.Tensor,
        anchor_embed: torch.Tensor,
        key_points: torch.Tensor,
        pts_feats: Union[Dict, List[torch.Tensor]],
    ) -> torch.Tensor:
        bs, num_anchor = instance_feature.shape[:2]
        if isinstance(pts_feats, dict):
            bev_feats = pts_feats["bev_feats"]
            ground_prior = pts_feats.get("ground_prior")
            pc_range = pts_feats.get("point_cloud_range", self.point_cloud_range)
        else:
            bev_feats = pts_feats
            ground_prior = None
            pc_range = self.point_cloud_range

        bev_feats = bev_feats[: self.num_pts_levels]
        bev_grid = self._project_points_to_bev_grid(key_points, pc_range)
        bev_grid_f = bev_grid.to(dtype=bev_feats[0].dtype)

        # Sample each BEV scale: (B, C, N_q, N_pts) -> stack -> (B, N_q, L_pts, N_pts, C)
        sampled_levels = []
        for fm in bev_feats:
            sampled = F.grid_sample(
                fm,
                bev_grid_f,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            sampled_levels.append(sampled.permute(0, 2, 3, 1))
        sampled_bev = torch.stack(sampled_levels, dim=2)  # (B, N_q, L_pts, N_pts, C)

        # Query-conditioned LiDAR scale & keypoint weights
        query = instance_feature + anchor_embed
        pts_weights = (
            self.pts_weights_fc(query)
            .reshape(bs, num_anchor, self.num_pts_levels * self.num_pts, self.num_groups)
            .softmax(dim=-2)
            .reshape(bs, num_anchor, self.num_pts_levels, self.num_pts, self.num_groups)
        )
        if self.training and self.attn_drop > 0:
            mask = (
                torch.rand(
                    bs, num_anchor, 1, self.num_pts, 1, device=pts_weights.device
                )
                > self.attn_drop
            ).to(pts_weights.dtype)
            pts_weights = (pts_weights * mask) / (1.0 - self.attn_drop)

        grouped = sampled_bev.reshape(
            bs, num_anchor, self.num_pts_levels, self.num_pts, self.num_groups, self.group_dims
        )
        # Sum across scales and keypoints -> (B, N_q, G, D_g) -> (B, N_q, C)
        feat_pts = (pts_weights[..., None] * grouped).sum(dim=2).sum(dim=2).reshape(
            bs, num_anchor, self.embed_dims
        )

        # Point-level attention distribution used to pool Z height & ground prior
        pt_attn = pts_weights.sum(dim=2).mean(dim=-1)  # (B, N_q, N_pts)

        if self.pts_z_fc is not None:
            rel_z = (key_points[..., 2] - self.ground_height) / 4.0
            weighted_z = (rel_z * pt_attn).sum(dim=-1, keepdim=True)
            feat_pts = feat_pts + self.pts_z_fc(weighted_z.to(feat_pts.dtype))

        if self.ground_prior_proj is not None and ground_prior is not None:
            sampled_prior = F.grid_sample(
                ground_prior.to(dtype=bev_grid_f.dtype),
                bev_grid_f,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).permute(0, 2, 3, 1)  # (B, N_q, N_pts, 5)
            pooled_prior = (sampled_prior * pt_attn.unsqueeze(-1)).sum(dim=2)
            feat_pts = feat_pts + self.ground_prior_proj(pooled_prior.to(feat_pts.dtype))

        return feat_pts

    def _apply_modality_dropout(
        self, feat_img: torch.Tensor, feat_pts: torch.Tensor
    ):
        if not self.training or self.modality_drop_prob <= 0.0:
            return feat_img, feat_pts, None
        bs = feat_img.shape[0]
        device = feat_img.device
        # Sample per-batch dropout choices: 0=keep both (no scale shift!), 1=drop img, 2=drop pts
        p = torch.rand(bs, device=device)
        drop_img_mask = (p < self.modality_drop_prob)[:, None, None]
        drop_pts_mask = (
            (p >= self.modality_drop_prob) & (p < 2.0 * self.modality_drop_prob)
        )[:, None, None]
        feat_img = feat_img.masked_fill(drop_img_mask, 0.0)
        feat_pts = feat_pts.masked_fill(drop_pts_mask, 0.0)
        return feat_img, feat_pts, drop_img_mask

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        feature_maps: List[torch.Tensor],
        metas: dict,
        pts_feats: Optional[Union[Dict, List[torch.Tensor]]] = None,
        **kwargs: dict,
    ):
        key_points = self.kps_generator(anchor, instance_feature)
        feat_img = self._sample_image_features(
            instance_feature, anchor_embed, key_points, feature_maps, metas
        )

        if self.fusion_mode == "img_only" or pts_feats is None:
            features = feat_img
        else:
            feat_pts = self._sample_lidar_features(
                instance_feature, anchor_embed, key_points, pts_feats
            )
            feat_pts = self.pts_proj(feat_pts.to(feat_img.dtype))
            if self.fusion_mode == "add":
                features = feat_img + feat_pts
            else:
                feat_img_m, feat_pts_m, drop_img_mask = self._apply_modality_dropout(
                    feat_img, feat_pts
                )
                gate_in = torch.cat(
                    [instance_feature + anchor_embed, feat_img_m, feat_pts_m],
                    dim=-1,
                )
                g_img, g_pts = torch.sigmoid(self.gate_net(gate_in)).chunk(2, dim=-1)
                fused_delta = self.fusion_proj(
                    torch.cat([g_img * feat_img_m, g_pts * feat_pts_m], dim=-1)
                )
                scaled_fused = feat_img_m + self.fusion_scale.to(fused_delta.dtype) * fused_delta
                if drop_img_mask is not None:
                    # Full-strength LiDAR fallback when camera is dropped; zero scale shift otherwise
                    features = torch.where(drop_img_mask, fused_delta, scaled_fused)
                else:
                    features = scaled_fused

        output = self.proj_drop(self.output_proj(features))
        if self.residual_mode == "add":
            output = output + instance_feature
        elif self.residual_mode == "cat":
            output = torch.cat([output, instance_feature], dim=-1)
        return output
