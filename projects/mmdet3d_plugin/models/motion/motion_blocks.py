import torch
import torch.nn as nn
import numpy as np

from mmcv.cnn import Linear, Scale
from mmengine.model import BaseModule, Sequential, bias_init_with_prob, xavier_init
from mmdet3d.registry import MODELS

from projects.mmdet3d_plugin.core.box3d import *
from ..blocks import linear_relu_ln


@MODELS.register_module()
class MotionPlanningRefinementModule(BaseModule):
    def __init__(
        self,
        embed_dims=256,
        fut_ts=12,
        fut_mode=6,
        ego_fut_ts=6,
        ego_fut_mode=3,
        use_planning=True,
    ):
        super(MotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.use_planning = use_planning

        self.motion_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            Linear(embed_dims, 1),
        )
        self.motion_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, fut_ts * 2),
        )
        if self.use_planning:
            self.plan_cls_branch = nn.Sequential(
                *linear_relu_ln(embed_dims, 1, 2),
                Linear(embed_dims, 1),
            )
            self.plan_reg_branch = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, ego_fut_ts * 2),
            )
            self.plan_status_branch = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, 10),
            )
        else:
            self.plan_cls_branch = None
            self.plan_reg_branch = None
            self.plan_status_branch = None

    def init_weight(self):
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.motion_cls_branch[-1].bias, bias_init)
        if self.plan_cls_branch is not None:
            nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        motion_query,
        plan_query=None,
        ego_feature=None,
        ego_anchor_embed=None,
    ):
        bs, num_anchor = motion_query.shape[:2]
        motion_cls = self.motion_cls_branch(motion_query).squeeze(-1)
        motion_reg = self.motion_reg_branch(motion_query).reshape(
            bs, num_anchor, self.fut_mode, self.fut_ts, 2
        )
        if not self.use_planning:
            return motion_cls, motion_reg, None, None, None
        plan_cls = self.plan_cls_branch(plan_query).squeeze(-1)
        plan_reg = self.plan_reg_branch(plan_query).reshape(
            bs, 1, 3 * self.ego_fut_mode, self.ego_fut_ts, 2
        )
        planning_status = self.plan_status_branch(ego_feature + ego_anchor_embed)
        return motion_cls, motion_reg, plan_cls, plan_reg, planning_status


@MODELS.register_module()
class AgentMapSpatialCrossAttention(BaseModule):
    """Agent-to-Map cross-attention with 2D/3D road grade & overpass-layer geometric bias.

    - When ``map_coords_dim == 2``: encodes 10D planar agent-centric geometry & heading alignment.
    - When ``map_coords_dim == 3`` (Argoverse 2 True-3D): encodes 13D 3D geometry adding:
        (11) signed vertical height offset ``(z_map - z_agent_tire) / 3.0``;
        (12) vertical layer separation ``log1p(|z_map - z_agent_tire|)`` (suppressing cross-layer
             attention between overpass bridge decks and underpass streets!);
        (13) longitudinal road grade ``sin_grade = (z_end - z_start) / L_3d``.
    """

    supports_spatial_anchors = True

    def __init__(
        self,
        embed_dims=256,
        num_heads=8,
        dropout=0.1,
        batch_first=True,
        num_map_sample=20,
        map_coords_dim=2,
        spatial_scale=20.0,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        assert embed_dims % num_heads == 0
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dim = embed_dims // num_heads
        self.batch_first = batch_first
        self.num_map_sample = num_map_sample
        self.map_coords_dim = map_coords_dim
        self.spatial_scale = float(spatial_scale)

        self.q_proj = Linear(embed_dims, embed_dims)
        self.k_proj = Linear(embed_dims, embed_dims)
        self.v_proj = Linear(embed_dims, embed_dims)
        self.out_proj = Linear(embed_dims, embed_dims)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        in_geom_dims = 13 if self.map_coords_dim == 3 else 10
        self.rel_bias_mlp = nn.Sequential(
            Linear(in_geom_dims, embed_dims // 2),
            nn.ReLU(inplace=True),
            Linear(embed_dims // 2, num_heads),
        )

    def init_weight(self):
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            xavier_init(proj, distribution="uniform", bias=0.0)
        nn.init.zeros_(self.rel_bias_mlp[-1].weight)
        nn.init.zeros_(self.rel_bias_mlp[-1].bias)

    def _compute_spatial_bias(
        self,
        agent_anchors: torch.Tensor,
        map_anchors: torch.Tensor,
    ) -> torch.Tensor:
        bs, n_a = agent_anchors.shape[:2]
        n_m = map_anchors.shape[1]
        c_dim = map_anchors.shape[-1] // self.num_map_sample
        pts = map_anchors.reshape(bs, n_m, self.num_map_sample, c_dim)
        p_start = pts[:, :, 0, :2]
        p_mid = pts[:, :, self.num_map_sample // 2, :2]
        p_end = pts[:, :, -1, :2]

        a_xy = agent_anchors[:, :, :2]
        sin_y = agent_anchors[:, :, SIN_YAW]
        cos_y = agent_anchors[:, :, COS_YAW]

        def to_agent_frame(target_xy):
            diff = target_xy[:, None, :, :] - a_xy[:, :, None, :]
            dx, dy = diff[..., 0], diff[..., 1]
            c = cos_y[:, :, None]
            s = sin_y[:, :, None]
            lx = (c * dx + s * dy) / self.spatial_scale
            ly = (-s * dx + c * dy) / self.spatial_scale
            return lx, ly, torch.sqrt(dx * dx + dy * dy + 1e-6)

        sx, sy, d_s = to_agent_frame(p_start)
        mx, my, d_m = to_agent_frame(p_mid)
        ex, ey, d_e = to_agent_frame(p_end)

        min_dist = torch.minimum(d_s, torch.minimum(d_m, d_e))
        log_dist = torch.log1p(min_dist) / 4.0

        seg = p_end - p_start
        seg_len = torch.linalg.norm(seg, dim=-1, keepdim=True).clamp(min=1e-4)
        u_map = seg / seg_len
        # In SparseSense (+X right, +Y forward, yaw=0 facing +Y), agent forward unit vector is (-sin_y, +cos_y)
        hx = -sin_y[:, :, None]
        hy = cos_y[:, :, None]
        cos_align = hx * u_map[:, None, :, 0] + hy * u_map[:, None, :, 1]
        sin_align = hx * u_map[:, None, :, 1] - hy * u_map[:, None, :, 0]
        norm_len = (seg_len.squeeze(-1) / self.spatial_scale)[:, None, :].expand(bs, n_a, n_m)

        feats = [sx, sy, mx, my, ex, ey, log_dist, cos_align, sin_align, norm_len]

        if self.map_coords_dim == 3:
            if c_dim >= 3:
                z_start = pts[:, :, 0, 2]
                z_mid = pts[:, :, self.num_map_sample // 2, 2]
                z_end = pts[:, :, -1, 2]
            else:
                z_start = pts.new_zeros((bs, n_m))
                z_mid = z_start
                z_end = z_start
            # Agent bottom tire elevation = z_center - 0.5 * exp(log_H)
            a_h = agent_anchors[:, :, H].clamp(-3.0, 3.0).exp()
            a_z_bot = agent_anchors[:, :, Z] - 0.5 * a_h  # (B, N_a)
            dz = z_mid[:, None, :] - a_z_bot[:, :, None]  # (B, N_a, N_m)
            dz_norm = (dz / 3.0).clamp(-4.0, 4.0)
            layer_sep = torch.log1p(dz.abs()) / 2.0
            seg_3d_len = torch.sqrt(seg_len.squeeze(-1) ** 2 + (z_end - z_start) ** 2 + 1e-4)
            sin_grade = ((z_end - z_start) / seg_3d_len.clamp(min=0.5))[:, None, :].expand(bs, n_a, n_m)
            feats.extend([dz_norm, layer_sep, sin_grade])

        geom = torch.stack(feats, dim=-1)
        bias = self.rel_bias_mlp(geom.to(dtype=self.rel_bias_mlp[0].weight.dtype))
        return bias.permute(0, 3, 1, 2)

    def forward(
        self,
        query,
        key=None,
        value=None,
        identity=None,
        query_pos=None,
        key_pos=None,
        agent_anchors=None,
        map_anchors=None,
        **kwargs,
    ):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
            identity = identity.transpose(0, 1)
            if query_pos is not None:
                query_pos = query_pos.transpose(0, 1)
            if key_pos is not None:
                key_pos = key_pos.transpose(0, 1)

        q_in = query + query_pos if query_pos is not None else query
        k_in = key + key_pos if key_pos is not None else key
        bs, n_q, _ = q_in.shape
        n_k = k_in.shape[1]

        q = self.q_proj(q_in).view(bs, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(bs, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bs, n_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        if agent_anchors is not None and map_anchors is not None:
            n_a = agent_anchors.shape[1]
            bias = self._compute_spatial_bias(agent_anchors, map_anchors).float()
            if n_q == n_a:
                scores = scores + bias
            elif n_q > n_a:
                scores[:, :, :n_a, :] = scores[:, :, :n_a, :] + bias

        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v.float()).to(query.dtype)
        out = out.transpose(1, 2).contiguous().view(bs, n_q, self.embed_dims)
        out = identity + self.proj_drop(self.out_proj(out))

        if not self.batch_first:
            out = out.transpose(0, 1)
        return out
