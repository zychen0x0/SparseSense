import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import linear
from torch.nn.init import constant_, xavier_uniform_

from mmcv.cnn.bricks.drop import build_dropout
from mmengine.model import BaseModule
from mmengine.utils import deprecated_api_warning
from mmdet3d.registry import MODELS
from ..core.amp_utils import auto_fp16

try:
    from einops import rearrange
    HAS_EINOPS = True
except ImportError:
    HAS_EINOPS = False

try:
    from flash_attn.flash_attn_interface import flash_attn_unpadded_kvpacked_func
    HAS_FLASH_ATTN = True
except ImportError:
    try:
        from flash_attn.flash_attn_interface import (
            flash_attn_varlen_kvpacked_func as flash_attn_unpadded_kvpacked_func,
        )
        HAS_FLASH_ATTN = True
    except ImportError:
        flash_attn_unpadded_kvpacked_func = None
        HAS_FLASH_ATTN = False

if HAS_FLASH_ATTN:
    from flash_attn.bert_padding import unpad_input
else:
    unpad_input = None


def _in_projection_packed(q, k, v, w, b=None):
    w_q, w_k, w_v = w.chunk(3)
    if b is None:
        b_q = b_k = b_v = None
    else:
        b_q, b_k, b_v = b.chunk(3)
    return linear(q, w_q, b_q), linear(k, w_k, b_k), linear(v, w_v, b_v)


class FlashAttention(nn.Module):
    def __init__(self, softmax_scale=None, attention_dropout=0.0, device=None, dtype=None):
        super().__init__()
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout
        self.fp16_enabled = True

    @auto_fp16(apply_to=("q", "kv"), out_fp32=True)
    def forward(self, q, kv, causal=False, key_padding_mask=None):
        batch_size = q.shape[0]
        seqlen_q, seqlen_k = q.shape[1], kv.shape[1]
        if key_padding_mask is None:
            q, kv = rearrange(q, "b s ... -> (b s) ..."), rearrange(kv, "b s ... -> (b s) ...")
            cu_seqlens_q = torch.arange(
                0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32, device=q.device
            )
            cu_seqlens_k = torch.arange(
                0, (batch_size + 1) * seqlen_k, step=seqlen_k, dtype=torch.int32, device=kv.device
            )
            output = flash_attn_unpadded_kvpacked_func(
                q, kv, cu_seqlens_q, cu_seqlens_k, seqlen_q, seqlen_k,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal,
            )
            output = rearrange(output, "(b s) ... -> b s ...", b=batch_size)
        else:
            nheads = kv.shape[-2]
            q = rearrange(q, "b s ... -> (b s) ...")
            cu_seqlens_q = torch.arange(
                0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32, device=q.device
            )
            x = rearrange(kv, "b s two h d -> b s (two h d)")
            x_unpad, _, cu_seqlens_k, max_sk = unpad_input(x, key_padding_mask)
            x_unpad = rearrange(x_unpad, "nnz (two h d) -> nnz two h d", two=2, h=nheads)
            output_unpad = flash_attn_unpadded_kvpacked_func(
                q, x_unpad, cu_seqlens_q, cu_seqlens_k, seqlen_q, max_sk,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal,
            )
            output = rearrange(output_unpad, "(b s) ... -> b s ...", b=batch_size)
        return output, None


class FlashMHA(nn.Module):
    """Multi-head attention preserving exact SparseDrive parameter keys with PyTorch 2.x SDPA."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        bias=True,
        batch_first=True,
        attention_dropout=0.0,
        causal=False,
        device=None,
        dtype=None,
        **kwargs,
    ) -> None:
        assert batch_first
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal
        self.bias = bias
        self.num_heads = num_heads
        assert self.embed_dim % num_heads == 0
        self.head_dim = self.embed_dim // num_heads
        self.attention_dropout = attention_dropout

        self.in_proj_weight = nn.Parameter(torch.empty((3 * embed_dim, embed_dim)))
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        else:
            self.register_parameter("in_proj_bias", None)
        if HAS_FLASH_ATTN and HAS_EINOPS:
            self.inner_attn = FlashAttention(attention_dropout=attention_dropout)
        else:
            self.inner_attn = None
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.0)
            constant_(self.out_proj.bias, 0.0)

    def _sdpa_attn(self, q, k, v, attn_mask=None, key_padding_mask=None):
        bs, sq, _ = q.shape
        sk = k.shape[1]
        q_h = q.view(bs, sq, self.num_heads, self.head_dim).transpose(1, 2)
        k_h = k.view(bs, sk, self.num_heads, self.head_dim).transpose(1, 2)
        v_h = v.view(bs, sk, self.num_heads, self.head_dim).transpose(1, 2)

        sdpa_mask = None
        all_masked = None
        if attn_mask is not None or key_padding_mask is not None:
            if attn_mask is not None and attn_mask.dtype != torch.bool:
                sdpa_mask = attn_mask.to(dtype=q_h.dtype)
                if sdpa_mask.dim() == 2:
                    sdpa_mask = sdpa_mask[None, None, :, :]
                if key_padding_mask is not None:
                    pad_disallow = key_padding_mask[:, None, None, :].bool()
                    sdpa_mask = sdpa_mask.masked_fill(pad_disallow, float("-inf"))
            elif key_padding_mask is None and attn_mask is not None and attn_mask.dim() == 2:
                # Fast path for 2D boolean DN self-attention mask (zero per-batch allocation or .all() sync!)
                disallow_2d = attn_mask.bool()
                all_m_2d = disallow_2d.all(dim=-1, keepdim=True)
                sdpa_mask = ((~disallow_2d) | all_m_2d)[None, None, :, :]
                if all_m_2d.any():
                    all_masked = all_m_2d[None, None, :, :]
            else:
                disallow = torch.zeros((bs, 1, sq, sk), dtype=torch.bool, device=q.device)
                if attn_mask is not None:
                    disallow = disallow | attn_mask.bool()[None, None, :, :]
                if key_padding_mask is not None:
                    disallow = disallow | key_padding_mask[:, None, None, :].bool()
                all_masked = disallow.all(dim=-1, keepdim=True)
                keep_mask = (~disallow) | all_masked
                sdpa_mask = keep_mask

        dropout_p = self.attention_dropout if self.training else 0.0
        context = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=self.causal and sdpa_mask is None,
        )
        if all_masked is not None:
            context = context.masked_fill(all_masked, 0.0)
        context = context.transpose(1, 2).contiguous().view(bs, sq, self.embed_dim)
        return self.out_proj(context), None

    def forward(self, q, k, v, key_padding_mask=None, attn_mask=None):
        q, k, v = _in_projection_packed(q, k, v, self.in_proj_weight, self.in_proj_bias)
        use_flash = (
            self.inner_attn is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and k.dtype in (torch.float16, torch.bfloat16)
            and attn_mask is None
        )
        if not use_flash:
            return self._sdpa_attn(
                q, k, v, attn_mask=attn_mask, key_padding_mask=key_padding_mask
            )
        q = rearrange(q, "b s (h d) -> b s h d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b s h d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b s h d", h=self.num_heads)
        kv = torch.stack([k, v], dim=2)
        context, attn_weights = self.inner_attn(
            q, kv, key_padding_mask=key_padding_mask, causal=self.causal
        )
        return self.out_proj(rearrange(context, "b s h d -> b s (h d)")), attn_weights


@MODELS.register_module()
class MultiheadFlashAttention(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_heads,
        attn_drop=0.0,
        proj_drop=0.0,
        dropout_layer=dict(type="Dropout", drop_prob=0.0),
        init_cfg=None,
        batch_first=True,
        **kwargs,
    ):
        super().__init__(init_cfg)
        if "dropout" in kwargs:
            attn_drop = kwargs.pop("dropout")
            dropout_layer = dict(dropout_layer) if dropout_layer else dict(type="Dropout")
            dropout_layer["drop_prob"] = attn_drop

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.attn = FlashMHA(
            embed_dim=embed_dims,
            num_heads=num_heads,
            attention_dropout=attn_drop,
            **kwargs,
        )
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = build_dropout(dropout_layer) if dropout_layer else nn.Identity()

    @deprecated_api_warning({"residual": "identity"}, cls_name="MultiheadAttention")
    def forward(
        self,
        query,
        key=None,
        value=None,
        identity=None,
        query_pos=None,
        key_pos=None,
        attn_mask=None,
        key_padding_mask=None,
        **kwargs,
    ):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None and query_pos is not None:
            if query_pos.shape == key.shape:
                key_pos = query_pos
            else:
                warnings.warn(f"position encoding of key is missing in {self.__class__.__name__}.")
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        out = self.attn(
            q=query,
            k=key,
            v=value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
        )[0]

        if not self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))


def gen_sineembed_for_position(pos_tensor, hidden_dim=256):
    half_hidden_dim = hidden_dim // 2
    scale = 2 * math.pi
    dim_t = torch.arange(half_hidden_dim, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / half_hidden_dim)
    x_embed = pos_tensor[..., 0] * scale
    y_embed = pos_tensor[..., 1] * scale
    pos_x = x_embed[..., None] / dim_t
    pos_y = y_embed[..., None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    return torch.cat((pos_y, pos_x), dim=-1)
