from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from mmcv.cnn import Linear, Scale
from mmengine.model import BaseModule, Sequential, bias_init_with_prob, xavier_init
from mmdet3d.registry import MODELS

from ..blocks import linear_relu_ln


@MODELS.register_module()
class SparsePoint3DEncoder(BaseModule):
    def __init__(
        self,
        embed_dims: int = 256,
        num_sample: int = 20,
        coords_dim: int = 2,
    ):
        super(SparsePoint3DEncoder, self).__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.coords_dim = coords_dim
        self.input_dims = num_sample * coords_dim

        def embedding_layer(input_dims):
            return nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, input_dims))

        self.pos_fc = embedding_layer(self.input_dims)

    def forward(self, anchor: torch.Tensor):
        pos_feat = self.pos_fc(anchor)
        return pos_feat


@MODELS.register_module()
class SparsePoint3DRefinementModule(BaseModule):
    def __init__(
        self,
        embed_dims: int = 256,
        num_sample: int = 20,
        coords_dim: int = 2,
        num_cls: int = 3,
        with_cls_branch: bool = True,
    ):
        super(SparsePoint3DRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.coords_dim = coords_dim
        self.output_dim = num_sample * coords_dim
        self.num_cls = num_cls

        self.layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            Linear(self.embed_dims, self.output_dim),
            Scale([1.0] * self.output_dim),
        )

        self.with_cls_branch = with_cls_branch
        if with_cls_branch:
            self.cls_layers = nn.Sequential(
                *linear_relu_ln(embed_dims, 1, 2),
                Linear(self.embed_dims, self.num_cls),
            )

    def init_weight(self):
        if self.with_cls_branch:
            bias_init = bias_init_with_prob(0.01)
            nn.init.constant_(self.cls_layers[-1].bias, bias_init)

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        time_interval: torch.Tensor = 1.0,
        return_cls=True,
    ):
        output = self.layers(instance_feature + anchor_embed)
        output = output + anchor
        if return_cls:
            assert self.with_cls_branch, "Without classification layers !!!"
            cls = self.cls_layers(instance_feature)
        else:
            cls = None
        qt = None
        return output, cls, qt


@MODELS.register_module()
class SparsePoint3DKeyPointsGenerator(BaseModule):
    """3D keypoint generator supporting both 2D BEV (`coords_dim=2`) and True-3D (`coords_dim=3`) map anchors.

    - When ``coords_dim == 2`` (e.g. nuScenes): lifts `(x, y)` control points to ``ground_height + fix_height``.
    - When ``coords_dim == 3`` (e.g. Argoverse 2 True-3D): uses each control point's OWN predicted 3D `(x, y, z)`
      with learnable 3D offsets `(dx, dy, dz)` + ``fix_height`` vertical pillar offsets, and performs full 6-DoF
      SE(3) ``anchor_projection`` across temporal frames!
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_sample: int = 20,
        num_learnable_pts: int = 0,
        fix_height: Tuple = (0,),
        ground_height: float = 0.0,
        coords_dim: int = 2,
    ):
        super(SparsePoint3DKeyPointsGenerator, self).__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.num_learnable_pts = num_learnable_pts
        self.coords_dim = coords_dim
        self.num_pts = num_sample * len(fix_height) * max(num_learnable_pts, 1)
        if self.num_learnable_pts > 0:
            self.learnable_fc = Linear(self.embed_dims, self.num_pts * coords_dim)
        else:
            self.learnable_fc = None

        self.fix_height = np.array(fix_height, dtype=np.float32)
        self.ground_height = float(ground_height)

    def init_weight(self):
        if self.learnable_fc is not None:
            xavier_init(self.learnable_fc, distribution="uniform", bias=0.0)

    def forward(
        self,
        anchor,
        instance_feature=None,
        T_cur2temp_list=None,
        cur_timestamp=None,
        temp_timestamps=None,
    ):
        assert self.num_learnable_pts > 0, "No learnable pts"
        bs, num_anchor, total_dim = anchor.shape
        c_dim = total_dim // self.num_sample
        key_points = anchor.view(bs, num_anchor, self.num_sample, c_dim)
        offset = self.learnable_fc(instance_feature).reshape(
            bs, num_anchor, self.num_sample, len(self.fix_height), self.num_learnable_pts, self.coords_dim
        )

        if c_dim == 3 and self.coords_dim == 3:
            # Native True-3D anchor (x, y, z) + learnable 3D offset (dx, dy, dz)
            key_points = key_points[..., None, None, :] + offset
        else:
            key_points_xy = key_points[..., :2][..., None, None, :] + offset[..., :2]
            if c_dim >= 3:
                base_z = key_points[..., 2:3][..., None, None, :].expand_as(key_points_xy[..., :1])
            else:
                base_z = key_points.new_full(key_points_xy.shape[:-1] + (1,), fill_value=self.ground_height)
            key_points = torch.cat([key_points_xy, base_z], dim=-1)

        fix_height = key_points.new_tensor(self.fix_height)
        height_offset = key_points.new_zeros([len(fix_height), 3])
        height_offset[:, 2] = fix_height
        key_points = key_points + height_offset[None, None, None, :, None, :]
        key_points = key_points.flatten(2, 4)

        if (
            cur_timestamp is None
            or temp_timestamps is None
            or T_cur2temp_list is None
            or len(temp_timestamps) == 0
        ):
            return key_points

        temp_key_points_list = []
        for i, _ in enumerate(temp_timestamps):
            T_cur2temp = T_cur2temp_list[i].to(dtype=key_points.dtype)
            temp_kp = (
                T_cur2temp[:, None, None, :3]
                @ torch.cat([key_points, torch.ones_like(key_points[..., :1])], dim=-1).unsqueeze(-1)
            ).squeeze(-1)
            temp_key_points_list.append(temp_kp)
        return key_points, temp_key_points_list

    def anchor_projection(
        self,
        anchor,
        T_src2dst_list,
        src_timestamp=None,
        dst_timestamps=None,
        time_intervals=None,
    ):
        bs, num_anchor, total_dim = anchor.shape
        c_dim = total_dim // self.num_sample
        dst_anchors = []
        for i in range(len(T_src2dst_list)):
            dst_anchor = anchor.clone().reshape(bs, num_anchor * self.num_sample, c_dim)
            T_src2dst = torch.unsqueeze(T_src2dst_list[i].to(dtype=anchor.dtype), dim=1)
            if c_dim == 3:
                # Full 6-DoF SE(3) rigid transformation preserving 3D pitch, roll, and road grade!
                dst_anchor = (
                    torch.matmul(T_src2dst[..., :3, :3], dst_anchor[..., None]).squeeze(dim=-1)
                    + T_src2dst[..., :3, 3]
                )
            else:
                dst_anchor = (
                    torch.matmul(T_src2dst[..., :2, :2], dst_anchor[..., None]).squeeze(dim=-1)
                    + T_src2dst[..., :2, 3]
                )
            dst_anchor = dst_anchor.reshape(bs, num_anchor, self.num_sample * c_dim)
            dst_anchors.append(dst_anchor)
        return dst_anchors
