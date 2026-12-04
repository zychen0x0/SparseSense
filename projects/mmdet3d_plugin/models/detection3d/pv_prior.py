"""MV2DFusion / Far3D Inspired Perspective-View 2D Foreground Prior Query Enhancer.

Extracts Top-K high-confidence 2D foreground semantic tokens across surround-view FPN feature maps,
embeds their 3D camera-ray directions in the ego-LiDAR coordinate frame, and injects them into 3D
dynamic object queries via gated cross-attention, with auxiliary 2D foreground focal supervision.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmengine.model import BaseModule, bias_init_with_prob, xavier_init
from mmdet3d.registry import MODELS


@MODELS.register_module()
class PVInstancePriorEnhancer(BaseModule):
    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        topk_tokens: int = 96,
        loss_weight: float = 0.5,
        dropout: float = 0.1,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.topk_tokens = int(topk_tokens)
        self.loss_weight = float(loss_weight)

        self.fg_head = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims // 2, 1, kernel_size=1),
        )
        # 6D Plucker-like ray embedding: camera origin (tx, ty, tz) + unit ray direction (rx, ry, rz) in LiDAR frame
        self.ray_pos_mlp = nn.Sequential(
            Linear(6, embed_dims // 2),
            nn.LayerNorm(embed_dims // 2),
            nn.ReLU(inplace=True),
            Linear(embed_dims // 2, embed_dims),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dims, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.gate_fc = nn.Sequential(
            Linear(embed_dims * 2, embed_dims),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(embed_dims)
        # Zero-initialized Flamingo-style residual scale guarantees Step-0 equivalence with baseline
        self.prior_scale = nn.Parameter(torch.zeros(1, 1, embed_dims))

    def init_weights(self):
        nn.init.constant_(self.fg_head[-1].bias, bias_init_with_prob(0.05))
        xavier_init(self.gate_fc[0], distribution="uniform", bias=0.0)
        nn.init.zeros_(self.prior_scale)

    def _compute_ray_embeddings(
        self,
        u_px: torch.Tensor,
        v_px: torch.Tensor,
        cam_idx: torch.Tensor,
        metas: dict,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute 6D camera ray (origin + unit direction in LiDAR frame) for selected Top-K 2D tokens."""
        bs, k = u_px.shape
        proj = metas.get("projection_mat")
        if proj is None:
            return torch.zeros((bs, k, self.embed_dims), device=u_px.device, dtype=dtype)

        # Invert 4x4 projection_mat via fast batched LU (fallback pinv only on singular mock inputs)
        P = proj.float()  # (B, N_cam, 4, 4)
        eye_pad = torch.eye(4, device=P.device, dtype=torch.float32).expand_as(P).clone()
        eye_pad[..., :3, :] = P[..., :3, :]
        P_inv, info = torch.linalg.inv_ex(eye_pad)
        if (info != 0).any():
            P_inv = torch.linalg.pinv(eye_pad)

        b_arange = torch.arange(bs, device=u_px.device)[:, None].expand(bs, k)
        P_inv_sel = P_inv[b_arange, cam_idx]  # (B, K, 4, 4)

        ones = torch.ones_like(u_px, dtype=torch.float32)
        # Two depths z1 = 1m, z2 = 10m along pixel ray [u*z, v*z, z, 1]^T
        p1_img = torch.stack([u_px * 1.0, v_px * 1.0, ones * 1.0, ones], dim=-1).unsqueeze(-1)
        p2_img = torch.stack([u_px * 10.0, v_px * 10.0, ones * 10.0, ones], dim=-1).unsqueeze(-1)
        p1_lid = (P_inv_sel @ p1_img).squeeze(-1)[..., :3]
        p2_lid = (P_inv_sel @ p2_img).squeeze(-1)[..., :3]

        ray_dir = F.normalize(p2_lid - p1_lid, dim=-1, eps=1e-5)
        cam_orig = (p1_lid / 10.0).clamp(-5.0, 5.0)
        ray_6d = torch.cat([cam_orig, ray_dir], dim=-1).to(dtype=dtype)
        return self.ray_pos_mlp(ray_6d)

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor_embed: torch.Tensor,
        pv_feat_level0: torch.Tensor,
        metas: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bs, n_cam, c, hf, wf = pv_feat_level0.shape
        fg_logits = self.fg_head(pv_feat_level0.reshape(bs * n_cam, c, hf, wf)).reshape(
            bs, n_cam, 1, hf, wf
        )
        fg_probs = fg_logits.sigmoid()
        # Soft 3x3 local-peak NMS prevents a single nearby large vehicle from hogging all Top-K tokens
        local_max = F.max_pool2d(fg_probs.reshape(bs * n_cam, 1, hf, wf), kernel_size=3, stride=1, padding=1).reshape(
            bs, n_cam, 1, hf, wf
        )
        peak_scores = torch.where(fg_probs >= local_max - 1e-6, fg_probs, fg_probs * 0.25)
        scores_flat = peak_scores.reshape(bs, n_cam * hf * wf)
        feats_flat = pv_feat_level0.permute(0, 1, 3, 4, 2).reshape(bs, n_cam * hf * wf, c)

        k = min(self.topk_tokens, scores_flat.shape[1])
        _, top_idx = torch.topk(scores_flat, k=k, dim=1)
        raw_scores_sel = torch.gather(fg_probs.reshape(bs, n_cam * hf * wf), dim=1, index=top_idx)
        idx_exp = top_idx.unsqueeze(-1).expand(bs, k, c)
        kv_tokens = torch.gather(feats_flat, dim=1, index=idx_exp) * raw_scores_sel.unsqueeze(-1)

        cam_idx = top_idx // (hf * wf)
        rem = top_idx % (hf * wf)
        vf = (rem // wf).float() + 0.5
        uf = (rem % wf).float() + 0.5
        img_wh = metas.get("image_wh")
        if img_wh is not None:
            b_ar = torch.arange(bs, device=top_idx.device)[:, None].expand(bs, k)
            wh_sel = img_wh[b_ar, cam_idx].float()
            u_px = uf * (wh_sel[..., 0] / float(wf))
            v_px = vf * (wh_sel[..., 1] / float(hf))
        else:
            u_px, v_px = uf * 4.0, vf * 4.0

        ray_pos = self._compute_ray_embeddings(u_px, v_px, cam_idx, metas, dtype=kv_tokens.dtype)
        q_in = instance_feature + anchor_embed
        kv_in = kv_tokens + ray_pos
        attn_out, _ = self.cross_attn(query=q_in, key=kv_in, value=kv_tokens)
        attn_normed = self.norm(attn_out)
        gate = self.gate_fc(torch.cat([q_in, attn_normed], dim=-1))
        scale = self.prior_scale.to(dtype=attn_normed.dtype)
        enhanced = instance_feature + scale * (gate * attn_normed)
        return enhanced, fg_logits

    def loss(self, fg_logits: torch.Tensor, data: dict) -> Dict[str, torch.Tensor]:
        bs, n_cam, _, hf, wf = fg_logits.shape
        logits = fg_logits.float()
        targets = torch.zeros_like(logits)
        proj = data.get("projection_mat")
        img_wh = data.get("image_wh")
        gt_boxes_list = data.get("gt_bboxes_3d")

        if proj is not None and img_wh is not None and gt_boxes_list is not None:
            with torch.no_grad():
                gy, gx = torch.meshgrid(
                    torch.arange(hf, device=logits.device, dtype=torch.float32),
                    torch.arange(wf, device=logits.device, dtype=torch.float32),
                    indexing="ij",
                )
                proj_f = proj.to(device=logits.device, dtype=torch.float32)
                wh_f = img_wh.to(device=logits.device, dtype=torch.float32).clamp(min=1.0)
                for b in range(bs):
                    boxes = gt_boxes_list[b]
                    if len(boxes) == 0:
                        continue
                    boxes_f = boxes.to(device=logits.device, dtype=torch.float32)
                    xyz = boxes_f[:, :3]  # (N_b, 3)
                    dims_max = boxes_f[:, 3:6].max(dim=-1).values  # (N_b,)
                    P_b = proj_f[b]  # (N_cam, 4, 4)
                    cp = torch.einsum("cij,nj->cni", P_b[:, :3, :3], xyz) + P_b[:, None, :3, 3]
                    cz = cp[..., 2]
                    sx = wf / wh_f[b, :, 0]
                    sy = hf / wh_f[b, :, 1]
                    cu = cp[..., 0] / cz.clamp(min=1e-3) * sx[:, None]
                    cv = cp[..., 1] / cz.clamp(min=1e-3) * sy[:, None]
                    valid = (cz > 0.8) & (cz < 60.0) & (cu >= 0) & (cu < wf) & (cv >= 0) & (cv < hf)
                    if not valid.any():
                        continue
                    c_ids, n_ids = torch.where(valid)
                    cu_v = cu[c_ids, n_ids]
                    cv_v = cv[c_ids, n_ids]
                    cz_v = cz[c_ids, n_ids]
                    d_v = dims_max[n_ids]
                    sigma = (d_v * wf / (cz_v * 4.0)).clamp(min=1.2, max=5.0)[:, None, None]
                    dist2 = (gx[None] - cu_v[:, None, None]) ** 2 + (gy[None] - cv_v[:, None, None]) ** 2
                    g_maps = torch.exp(-dist2 / (2.0 * sigma * sigma))  # (M, H_f, W_f)
                    flat_t = torch.zeros((n_cam, hf, wf), device=logits.device, dtype=torch.float32)
                    idx_exp = c_ids[:, None, None].expand_as(g_maps)
                    flat_t.scatter_reduce_(0, idx_exp, g_maps, reduce="amax", include_self=True)
                    targets[b, :, 0] = flat_t

        probs = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = 0.25 * targets + 0.75 * (1.0 - targets)
        focal = (alpha_t * ((1.0 - p_t) ** 2.0) * ce).mean()
        return {"loss_det_pv_prior": focal * self.loss_weight}
