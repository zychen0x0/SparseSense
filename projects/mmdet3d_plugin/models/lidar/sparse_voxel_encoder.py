from typing import Dict, List, Sequence, Union

import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet3d.registry import MODELS

from .bev_backbone import LightweightBEVBackbone
from .ground_prior import GroundGeometryPrior
from .pillar_encoder import DynamicPillarVFE, LidarPillarEncoder

try:
    import spconv.pytorch as spconv
    HAS_SPCONV = True
except ImportError:
    spconv = None
    HAS_SPCONV = False


@MODELS.register_module()
class LidarSparseVoxelEncoder(BaseModule):
    """SECOND/VoxelNet-style lightweight 3D sparse voxel encoder with spconv.

    Uses ``spconv.pytorch`` 3D sparse convolutions on CUDA when available, and falls
    back cleanly to a dynamic pillar-to-BEV encoder on CPU or when ``spconv`` is not
    installed, preserving output shapes and downstream interfaces.
    """

    def __init__(
        self,
        in_channels: int = 5,
        voxel_size: Sequence[float] = (0.1125, 0.1125, 0.2),
        point_cloud_range: Sequence[float] = (-57.6, -57.6, -5.0, 57.6, 57.6, 3.0),
        sparse_channels: Sequence[int] = (16, 32, 64, 64),
        stage_channels: Sequence[int] = (128, 192, 256),
        stage_blocks: Sequence[int] = (2, 3, 3),
        stage_strides: Sequence[int] = (1, 2, 2),
        embed_dims: int = 256,
        with_cp: bool = True,
        use_ground_prior: bool = True,
        ground_height: float = -1.84023,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.voxel_size = list(voxel_size)
        self.point_cloud_range = list(point_cloud_range)
        self.embed_dims = embed_dims
        self.use_ground_prior = use_ground_prior

        self.grid_w = int(
            round((self.point_cloud_range[3] - self.point_cloud_range[0]) / self.voxel_size[0])
        )
        self.grid_h = int(
            round((self.point_cloud_range[4] - self.point_cloud_range[1]) / self.voxel_size[1])
        )
        self.grid_z = int(
            round((self.point_cloud_range[5] - self.point_cloud_range[2]) / self.voxel_size[2])
        )

        # Exact Z-dimension progression through 4 stride-2 downsamplings:
        # pad=1, pad=1, pad=1, pad=0 with kernel=3, stride=2
        z_out = self.grid_z
        for p_z in (1, 1, 1, 0):
            z_out = (z_out + 2 * p_z - 3) // 2 + 1
        bev_in_channels = sparse_channels[-1] * max(1, z_out)
        if HAS_SPCONV and torch.cuda.is_available():
            c0, c1, c2, c3 = sparse_channels
            self.voxel_mlp = nn.Sequential(
                nn.Linear(in_channels, c0, bias=False),
                nn.BatchNorm1d(c0, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.spconv_net = spconv.SparseSequential(
                spconv.SubMConv3d(c0, c0, 3, padding=1, bias=False, indice_key="subm0"),
                nn.BatchNorm1d(c0, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(c0, c1, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm1d(c1, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                spconv.SubMConv3d(c1, c1, 3, padding=1, bias=False, indice_key="subm1"),
                nn.BatchNorm1d(c1, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm1d(c2, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(
                    c2, c3, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False
                ),
                nn.BatchNorm1d(c3, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(
                    c3, c3, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0), bias=False
                ),
                nn.BatchNorm1d(c3, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.cpu_fallback_vfe = None
        else:
            self.voxel_mlp = None
            self.spconv_net = None
            # CPU / no-spconv fallback matching the 4x XY downsampled BEV resolution
            self.cpu_fallback_vfe = DynamicPillarVFE(
                in_channels=in_channels,
                feat_channels=(bev_in_channels // 2, bev_in_channels),
                voxel_size=(self.voxel_size[0] * 4.0, self.voxel_size[1] * 4.0, 8.0),
                point_cloud_range=point_cloud_range,
            )
        self.bev_in_channels = bev_in_channels

        self.bev_backbone = LightweightBEVBackbone(
            in_channels=bev_in_channels,
            stage_channels=stage_channels,
            stage_blocks=stage_blocks,
            stage_strides=stage_strides,
            out_channels=embed_dims,
            with_cp=with_cp,
        )

        base_h = self.grid_h // (4 * stage_strides[0])
        base_w = self.grid_w // (4 * stage_strides[0])
        if use_ground_prior:
            self.ground_prior = GroundGeometryPrior(
                point_cloud_range=point_cloud_range,
                grid_size_xy=(base_h, base_w),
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

    def _dynamic_voxelize_3d(self, points_list: List[torch.Tensor]):
        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        vx, vy, vz = self.voxel_size
        all_pts, all_coords = [], []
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
            pts_v = pts_f[mask]
            if pts_v.numel() == 0:
                continue
            ix = torch.floor((pts_v[:, 0] - x_min) / vx).long().clamp(0, self.grid_w - 1)
            iy = torch.floor((pts_v[:, 1] - y_min) / vy).long().clamp(0, self.grid_h - 1)
            iz = torch.floor((pts_v[:, 2] - z_min) / vz).long().clamp(0, self.grid_z - 1)
            b_col = torch.full_like(ix, b)
            all_pts.append(pts_v[:, : self.in_channels])
            all_coords.append(torch.stack([b_col, iz, iy, ix], dim=-1))

        if not all_pts:
            return None, None
        pts_cat = torch.cat(all_pts, dim=0)
        coords_cat = torch.cat(all_coords, dim=0)
        if self.in_channels >= 4:
            pts_cat = pts_cat.clone()
            pts_cat[:, 3] = torch.clamp(pts_cat[:, 3] / 255.0, 0.0, 1.0)

        keys = (
            coords_cat[:, 0] * (self.grid_z * self.grid_h * self.grid_w)
            + coords_cat[:, 1] * (self.grid_h * self.grid_w)
            + coords_cat[:, 2] * self.grid_w
            + coords_cat[:, 3]
        )
        unique_keys, inv, counts = torch.unique(
            keys, sorted=False, return_inverse=True, return_counts=True
        )
        num_voxels = unique_keys.shape[0]
        feat_sum = torch.zeros((num_voxels, self.in_channels), device=pts_cat.device, dtype=pts_cat.dtype)
        feat_sum.index_add_(0, inv, pts_cat)
        voxel_feats = feat_sum / counts.unsqueeze(-1).to(pts_cat.dtype)

        ub = torch.div(unique_keys, self.grid_z * self.grid_h * self.grid_w, rounding_mode="floor")
        rem1 = unique_keys % (self.grid_z * self.grid_h * self.grid_w)
        uz = torch.div(rem1, self.grid_h * self.grid_w, rounding_mode="floor")
        rem2 = rem1 % (self.grid_h * self.grid_w)
        uy = torch.div(rem2, self.grid_w, rounding_mode="floor")
        ux = rem2 % self.grid_w
        voxel_coords = torch.stack([ub, uz, uy, ux], dim=-1).int()
        return voxel_feats, voxel_coords

    def forward(
        self, points: Union[torch.Tensor, List[torch.Tensor]]
    ) -> Dict[str, Union[List[torch.Tensor], torch.Tensor, None]]:
        pts_list = LidarPillarEncoder._normalize_points(points)
        bs = len(pts_list)
        ref = pts_list[0]

        if self.spconv_net is not None and ref.is_cuda:
            voxel_feats, voxel_coords = self._dynamic_voxelize_3d(pts_list)
            w_dtype = self.voxel_mlp[0].weight.dtype
            if voxel_feats is None:
                bev_in = torch.zeros(
                    (bs, self.bev_in_channels, self.grid_h // 4, self.grid_w // 4),
                    device=ref.device,
                    dtype=w_dtype,
                ) + sum(p.sum() * 0.0 for p in self.parameters())
            else:
                x_sp = spconv.SparseConvTensor(
                    features=self.voxel_mlp(voxel_feats.to(dtype=w_dtype)),
                    indices=voxel_coords,
                    spatial_shape=[self.grid_z, self.grid_h, self.grid_w],
                    batch_size=bs,
                )
                out_sp = self.spconv_net(x_sp)
                dense = out_sp.dense()  # (B, C, Z', H', W')
                bev_in = dense.flatten(1, 2)
        elif self.cpu_fallback_vfe is not None:
            bev_in = self.cpu_fallback_vfe(pts_list)
        else:
            raise RuntimeError(
                "LidarSparseVoxelEncoder built with spconv requires CUDA tensors."
            )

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
