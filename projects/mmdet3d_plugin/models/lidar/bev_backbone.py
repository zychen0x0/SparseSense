from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmengine.model import BaseModule


class _ConvBlock(nn.Module):
    """Lightweight residual 2D conv block for BEV feature extraction."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        self.act = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class LightweightBEVBackbone(BaseModule):
    """SECOND-style lightweight multi-scale 2D BEV backbone and top-down FPN.

    Args:
        in_channels (int): Input BEV channel dimension.
        stage_channels (Sequence[int]): Output channel width of each downsample stage.
        stage_blocks (Sequence[int]): Number of residual blocks per stage.
        stage_strides (Sequence[int]): Spatial stride of the first block in each stage.
        out_channels (int): Unified FPN output channel dimension (matches ``embed_dims``).
        with_cp (bool): Whether to apply activation checkpointing during training.
    """

    def __init__(
        self,
        in_channels: int = 64,
        stage_channels: Sequence[int] = (64, 128, 256),
        stage_blocks: Sequence[int] = (2, 3, 3),
        stage_strides: Sequence[int] = (2, 2, 2),
        out_channels: int = 256,
        with_cp: bool = True,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        assert len(stage_channels) == len(stage_blocks) == len(stage_strides)
        self.with_cp = with_cp
        self.num_stages = len(stage_channels)

        self.stages = nn.ModuleList()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        cur_c = in_channels
        for out_c, num_b, stride in zip(stage_channels, stage_blocks, stage_strides):
            blocks = [_ConvBlock(cur_c, out_c, stride=stride)]
            for _ in range(num_b - 1):
                blocks.append(_ConvBlock(out_c, out_c, stride=1))
            self.stages.append(nn.Sequential(*blocks))
            self.lateral_convs.append(
                nn.Conv2d(out_c, out_channels, kernel_size=1, bias=False)
            )
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(
                        out_channels, out_channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                )
            )
            cur_c = out_c

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        stage_outs = []
        feat = x
        for stage in self.stages:
            if self.with_cp and self.training and feat.requires_grad:
                feat = cp.checkpoint(stage, feat, use_reentrant=False)
            else:
                feat = stage(feat)
            stage_outs.append(feat)

        laterals = [conv(f) for conv, f in zip(self.lateral_convs, stage_outs)]
        for i in range(self.num_stages - 1, 0, -1):
            up = F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="bilinear", align_corners=False
            )
            laterals[i - 1] = laterals[i - 1] + up

        return [fpn_conv(lat) for fpn_conv, lat in zip(self.fpn_convs, laterals)]
