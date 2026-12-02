from typing import Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet3d.registry import MODELS

from .bev_backbone import LightweightBEVBackbone
from .ground_prior import GroundGeometryPrior


class _PFNLayer(nn.Module):
    """Single PointPillars PFN layer with segmented max-pooling."""

    def __init__(self, in_channels: int, out_channels: int, last_layer: bool = False):
        super().__init__()
        self.last_layer = last_layer
        mid_channels = out_channels if last_layer else out_channels // 2
        self.linear = nn.Linear(in_channels, mid_channels, bias=False)
        self.norm = nn.BatchNorm1d(mid_channels, eps=1e-3, momentum=0.01)
        self.act = nn.ReLU(inplace=True)

    def forward(
        self,
        inputs: torch.Tensor,
        inverse_indices: torch.Tensor,
        num_pillars: int,
    ) -> torch.Tensor:
        x = self.act(self.norm(self.linear(inputs)))
        pillar_max = torch.full(
            (num_pillars, x.shape[1]),
            torch.finfo(x.dtype).min,
            device=x.device,
            dtype=x.dtype,
        )
        idx = inverse_indices.unsqueeze(-1).expand_as(x)
        pillar_max.scatter_reduce_(0, idx, x, reduce="amax", include_self=False)
        if self.last_layer:
            return pillar_max
        return torch.cat([x, pillar_max[inverse_indices]], dim=-1)


class DynamicPillarVFE(BaseModule):
    """Pure-PyTorch dynamic PointPillars voxel feature encoder (zero truncation)."""

    def __init__(
        self,
        in_channels: int = 5,
        feat_channels: Sequence[int] = (64, 64),
        voxel_size: Sequence[float] = (0.225, 0.225, 8.0),
        point_cloud_range: Sequence[float] = (-57.6, -57.6, -5.0, 57.6, 57.6, 3.0),
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.voxel_size = list(voxel_size)
        self.point_cloud_range = list(point_cloud_range)
        self.in_channels = in_channels
        self.has_time_lag = in_channels >= 5
        # Augmented point dims: raw in_channels + (dx_mean, dy_mean, dz_mean, dx_center, dy_center) [+ keyframe freshness]
        pfn_in_dims = in_channels + (6 if self.has_time_lag else 5)
        self.grid_w = int(
            round((self.point_cloud_range[3] - self.point_cloud_range[0]) / self.voxel_size[0])
        )
        self.grid_h = int(
            round((self.point_cloud_range[4] - self.point_cloud_range[1]) / self.voxel_size[1])
        )

        pfn_layers = []
        c_in = pfn_in_dims
        for i, c_out in enumerate(feat_channels):
            last = i == len(feat_channels) - 1
            pfn_layers.append(_PFNLayer(c_in, c_out, last_layer=last))
            c_in = c_out
        self.pfn_layers = nn.ModuleList(pfn_layers)
        self.out_channels = feat_channels[-1]

    def forward(self, points_list: List[torch.Tensor]) -> torch.Tensor:
        bs = len(points_list)
        ref = points_list[0]
        device = ref.device
        out_dtype = self.pfn_layers[0].linear.weight.dtype
        bev_canvas = torch.zeros(
            (bs, self.out_channels, self.grid_h, self.grid_w),
            device=device,
            dtype=out_dtype,
        )

        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        vx, vy = self.voxel_size[0], self.voxel_size[1]

        all_pts = []
        all_coords = []
        for b, pts in enumerate(points_list):
            if pts is None or pts.numel() == 0:
                continue
            pts_f = pts.float()
            mask = (
                (pts_f[:, 0] >= x_min)
                & (pts_f[:, 0] < x_max)
                & (pts_f[:, 1] >= y_min)
                & (pts_f[:, 1] < y_max)
                & (pts_f[:, 2] >= z_min)
                & (pts_f[:, 2] < z_max)
            )
            pts_valid = pts_f[mask]
            if pts_valid.numel() == 0:
                continue
            ix = torch.floor((pts_valid[:, 0] - x_min) / vx).long().clamp(0, self.grid_w - 1)
            iy = torch.floor((pts_valid[:, 1] - y_min) / vy).long().clamp(0, self.grid_h - 1)
            b_col = torch.full_like(ix, b)
            all_pts.append(pts_valid[:, : self.in_channels])
            all_coords.append(torch.stack([b_col, iy, ix], dim=-1))

        if not all_pts:
            # Preserve graph connectivity cleanly when all samples have zero valid points
            return bev_canvas + sum(p.sum() * 0.0 for p in self.parameters())

        pts_cat = torch.cat(all_pts, dim=0)
        coords_cat = torch.cat(all_coords, dim=0)
        flat_keys = (
            coords_cat[:, 0] * (self.grid_h * self.grid_w)
            + coords_cat[:, 1] * self.grid_w
            + coords_cat[:, 2]
        )
        unique_keys, inverse_idx, counts = torch.unique(
            flat_keys, sorted=False, return_inverse=True, return_counts=True
        )
        num_pillars = unique_keys.shape[0]

        if self.has_time_lag:
            # Weight cluster centroid toward t=0 keyframe points so moving-object trails do not drag box centers!
            freshness = torch.exp(-5.0 * pts_cat[:, 4].abs()).clamp(min=0.05)
            w_xyz_sum = torch.zeros((num_pillars, 3), device=device, dtype=torch.float32)
            w_sum = torch.zeros((num_pillars,), device=device, dtype=torch.float32)
            w_xyz_sum.index_add_(0, inverse_idx, pts_cat[:, :3] * freshness.unsqueeze(-1))
            w_sum.index_add_(0, inverse_idx, freshness)
            xyz_mean = w_xyz_sum / w_sum.unsqueeze(-1).clamp(min=1e-4)
        else:
            xyz_sum = torch.zeros((num_pillars, 3), device=device, dtype=torch.float32)
            xyz_sum.index_add_(0, inverse_idx, pts_cat[:, :3])
            xyz_mean = xyz_sum / counts.unsqueeze(-1).float()
        f_cluster = pts_cat[:, :3] - xyz_mean[inverse_idx]

        # Recover pillar (iy, ix) centers
        rem = unique_keys % (self.grid_h * self.grid_w)
        u_iy = torch.div(rem, self.grid_w, rounding_mode="floor")
        u_ix = rem % self.grid_w
        u_b = torch.div(unique_keys, self.grid_h * self.grid_w, rounding_mode="floor")

        center_x = x_min + (u_ix.float() + 0.5) * vx
        center_y = y_min + (u_iy.float() + 0.5) * vy
        f_center_x = pts_cat[:, 0] - center_x[inverse_idx]
        f_center_y = pts_cat[:, 1] - center_y[inverse_idx]

        # Scale raw intensity & relative time lag gently for numerical stability in FP16/BF16
        pts_norm = pts_cat.clone()
        if self.in_channels >= 4:
            pts_norm[:, 3] = torch.clamp(pts_norm[:, 3] / 255.0, 0.0, 1.0)
        if self.has_time_lag:
            pts_norm[:, 4] = torch.clamp(pts_cat[:, 4] / 0.5, -1.0, 1.0)
            feat_list = [pts_norm, freshness.unsqueeze(-1), f_cluster, f_center_x.unsqueeze(-1), f_center_y.unsqueeze(-1)]
        else:
            feat_list = [pts_norm, f_cluster, f_center_x.unsqueeze(-1), f_center_y.unsqueeze(-1)]

        features = torch.cat(feat_list, dim=-1).to(dtype=out_dtype)
        for pfn in self.pfn_layers:
            features = pfn(features, inverse_idx, num_pillars)

        bev_canvas[u_b, :, u_iy, u_ix] = features.to(bev_canvas.dtype)
        return bev_canvas


@MODELS.register_module()
class LidarPillarEncoder(BaseModule):
    """Lightweight PointPillars + Ground Geometry & Reflectivity Encoder for SparseSense.

    Outputs multi-scale LiDAR BEV feature maps aligned in LiDAR coordinates plus an
    explicit ground height & intensity prior map for map polyline sampling.
    """

    def __init__(
        self,
        in_channels: int = 5,
        feat_channels: Sequence[int] = (64, 64),
        voxel_size: Sequence[float] = (0.225, 0.225, 8.0),
        point_cloud_range: Sequence[float] = (-57.6, -57.6, -5.0, 57.6, 57.6, 3.0),
        stage_channels: Sequence[int] = (64, 128, 256),
        stage_blocks: Sequence[int] = (2, 3, 3),
        stage_strides: Sequence[int] = (2, 2, 2),
        embed_dims: int = 256,
        with_cp: bool = True,
        use_ground_prior: bool = True,
        ground_height: float = -1.84023,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.point_cloud_range = list(point_cloud_range)
        self.voxel_size = list(voxel_size)
        self.embed_dims = embed_dims
        self.use_ground_prior = use_ground_prior

        self.vfe = DynamicPillarVFE(
            in_channels=in_channels,
            feat_channels=feat_channels,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
        )
        self.bev_backbone = LightweightBEVBackbone(
            in_channels=self.vfe.out_channels,
            stage_channels=stage_channels,
            stage_blocks=stage_blocks,
            stage_strides=stage_strides,
            out_channels=embed_dims,
            with_cp=with_cp,
        )

        stride0 = stage_strides[0]
        prior_h = self.vfe.grid_h // stride0
        prior_w = self.vfe.grid_w // stride0
        if use_ground_prior:
            self.ground_prior = GroundGeometryPrior(
                point_cloud_range=point_cloud_range,
                grid_size_xy=(prior_h, prior_w),
                ground_height=ground_height,
            )
            self.ground_stem = nn.Sequential(
                nn.Conv2d(5, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, embed_dims, kernel_size=1, bias=False),
                nn.BatchNorm2d(embed_dims, eps=1e-3, momentum=0.01),
            )
        else:
            self.ground_prior = None
            self.ground_stem = None

    @staticmethod
    def _normalize_points(
        points: Union[torch.Tensor, List[torch.Tensor]]
    ) -> List[torch.Tensor]:
        if isinstance(points, torch.Tensor):
            if points.dim() == 2:
                return [points]
            return [points[i] for i in range(points.shape[0])]
        return list(points)

    def forward(
        self, points: Union[torch.Tensor, List[torch.Tensor]]
    ) -> Dict[str, Union[List[torch.Tensor], torch.Tensor, None]]:
        pts_list = self._normalize_points(points)
        bev_in = self.vfe(pts_list)
        bev_feats = self.bev_backbone(bev_in)

        ground_prior = None
        if self.ground_prior is not None:
            ground_prior = self.ground_prior(pts_list)
            stem_dtype = self.ground_stem[0].weight.dtype
            bev_feats[0] = bev_feats[0] + self.ground_stem(
                ground_prior.to(dtype=stem_dtype)
            ).to(dtype=bev_feats[0].dtype)

        return {
            "bev_feats": bev_feats,
            "ground_prior": ground_prior,
            "point_cloud_range": self.point_cloud_range,
        }
