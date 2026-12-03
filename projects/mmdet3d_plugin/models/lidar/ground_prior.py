from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from mmengine.model import BaseModule


class GroundGeometryPrior(BaseModule):
    """Compute physical BEV ground elevation and reflectivity statistics from LiDAR points.

    Produces a 5-channel BEV prior tensor of shape ``(B, 5, H, W)`` containing:
        0: normalized mean elevation ``(mean_z - ground_height) / z_scale``
        1: local vertical height span ``clamp(max_z - min_z, 0, span_max) / span_max``
        2: normalized mean LiDAR intensity
        3: normalized max LiDAR intensity
        4: normalized log point density ``log1p(count) / density_scale``

    Args:
        point_cloud_range (Sequence[float]): [x_min, y_min, z_min, x_max, y_max, z_max].
        grid_size_xy (Tuple[int, int]): Output BEV spatial size ``(H, W)`` where ``H``
            corresponds to the Y axis and ``W`` corresponds to the X axis.
        ground_height (float): Reference LiDAR-frame ground elevation in meters.
        z_scale (float): Elevation normalization scale in meters.
        span_max (float): Maximum vertical height span in meters.
        intensity_scale (float): Intensity divisor (255.0 for nuScenes raw intensity).
        density_scale (float): Divisor for log point count normalization.
    """

    def __init__(
        self,
        point_cloud_range: Sequence[float] = (-57.6, -57.6, -5.0, 57.6, 57.6, 3.0),
        grid_size_xy: Tuple[int, int] = (256, 256),
        ground_height: float = -1.84023,
        z_scale: float = 2.0,
        span_max: float = 4.0,
        intensity_scale: float = 255.0,
        density_scale: float = 4.0,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.point_cloud_range = list(point_cloud_range)
        self.grid_h, self.grid_w = int(grid_size_xy[0]), int(grid_size_xy[1])
        self.ground_height = float(ground_height)
        self.z_scale = float(z_scale)
        self.span_max = float(span_max)
        self.intensity_scale = float(intensity_scale)
        self.density_scale = float(density_scale)

    @torch.no_grad()
    def forward(self, points_list: List[torch.Tensor]) -> torch.Tensor:
        """Compute ``(B, 5, H, W)`` ground geometry and reflectivity prior map."""
        bs = len(points_list)
        ref = points_list[0]
        device = ref.device
        out_dtype = torch.float32
        num_cells = self.grid_h * self.grid_w

        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        cell_x = (x_max - x_min) / self.grid_w
        cell_y = (y_max - y_min) / self.grid_h

        prior = torch.zeros(
            (bs, 5, self.grid_h, self.grid_w), device=device, dtype=out_dtype
        )

        all_flat = []
        all_z = []
        all_int = []
        for b, pts in enumerate(points_list):
            if pts is None or pts.numel() == 0:
                continue
            pts_f = pts.float()
            in_range = (
                (pts_f[:, 0] >= x_min)
                & (pts_f[:, 0] < x_max)
                & (pts_f[:, 1] >= y_min)
                & (pts_f[:, 1] < y_max)
                & (pts_f[:, 2] >= z_min)
                & (pts_f[:, 2] < z_max)
            )
            pts_f = pts_f[in_range]
            if pts_f.numel() == 0:
                continue

            ix = torch.floor((pts_f[:, 0] - x_min) / cell_x).long().clamp(0, self.grid_w - 1)
            iy = torch.floor((pts_f[:, 1] - y_min) / cell_y).long().clamp(0, self.grid_h - 1)
            flat_idx = b * num_cells + iy * self.grid_w + ix
            z = pts_f[:, 2]
            intensity = (
                torch.clamp(pts_f[:, 3] / self.intensity_scale, 0.0, 1.0)
                if pts_f.shape[1] > 3
                else torch.zeros_like(z)
            )
            all_flat.append(flat_idx)
            all_z.append(z)
            all_int.append(intensity)

        if not all_flat:
            return prior.to(dtype=ref.dtype)

        flat_cat = torch.cat(all_flat, dim=0)
        z_cat = torch.cat(all_z, dim=0)
        int_cat = torch.cat(all_int, dim=0)
        total_cells = bs * num_cells

        count = torch.zeros(total_cells, device=device, dtype=out_dtype)
        count.index_add_(0, flat_cat, torch.ones_like(z_cat))

        sum_z = torch.zeros(total_cells, device=device, dtype=out_dtype)
        sum_z.index_add_(0, flat_cat, z_cat)

        sum_int = torch.zeros(total_cells, device=device, dtype=out_dtype)
        sum_int.index_add_(0, flat_cat, int_cat)

        max_z = torch.full((total_cells,), z_min, device=device, dtype=out_dtype)
        min_z = torch.full((total_cells,), z_max, device=device, dtype=out_dtype)
        max_int = torch.zeros(total_cells, device=device, dtype=out_dtype)

        max_z.scatter_reduce_(0, flat_cat, z_cat, reduce="amax", include_self=False)
        min_z.scatter_reduce_(0, flat_cat, z_cat, reduce="amin", include_self=False)
        max_int.scatter_reduce_(0, flat_cat, int_cat, reduce="amax", include_self=False)

        valid = count > 0
        zeros = torch.zeros_like(count)
        safe_count = count.clamp(min=1.0)
        mean_z = torch.where(valid, (sum_z / safe_count - self.ground_height) / self.z_scale, zeros)
        delta_z = torch.where(valid, torch.clamp(max_z - min_z, 0.0, self.span_max) / self.span_max, zeros)
        mean_int = torch.where(valid, sum_int / safe_count, zeros)
        max_int = torch.where(valid, max_int, zeros)
        log_density = torch.clamp(torch.log1p(count) / self.density_scale, 0.0, 1.0)

        prior = (
            torch.stack([mean_z, delta_z, mean_int, max_int, log_density], dim=1)
            .view(bs, num_cells, 5)
            .permute(0, 2, 1)
            .contiguous()
            .view(bs, 5, self.grid_h, self.grid_w)
        )
        return prior.to(dtype=ref.dtype)
