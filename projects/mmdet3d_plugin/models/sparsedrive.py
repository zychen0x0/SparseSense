from inspect import signature

import torch

from mmcv.runner import force_fp32, auto_fp16
from mmcv.utils import build_from_cfg
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmdet.models import (
    DETECTORS,
    BaseDetector,
    build_backbone,
    build_head,
    build_neck,
)
from .grid_mask import GridMask

try:
    from ..ops import feature_maps_format, deformable_aggregation_function
    DAF_VALID = deformable_aggregation_function is not None
except Exception:
    feature_maps_format = None
    DAF_VALID = False

__all__ = ["SparseDrive", "SparseSense"]


@DETECTORS.register_module()
class SparseDrive(BaseDetector):
    """Multimodal sparse instance perception and motion prediction detector."""

    def __init__(
        self,
        img_backbone,
        head,
        img_neck=None,
        pts_backbone=None,
        pts_neck=None,
        init_cfg=None,
        train_cfg=None,
        test_cfg=None,
        pretrained=None,
        use_grid_mask=True,
        use_deformable_func=False,
        depth_branch=None,
        use_lidar=False,
    ):
        super(SparseDrive, self).__init__(init_cfg=init_cfg)
        if pretrained is not None:
            img_backbone = dict(img_backbone)
            img_backbone["pretrained"] = pretrained
        self.img_backbone = build_backbone(img_backbone)
        if img_neck is not None:
            self.img_neck = build_neck(img_neck)
        else:
            self.img_neck = None

        self.use_lidar = bool(use_lidar or pts_backbone is not None)
        if pts_backbone is not None:
            self.pts_backbone = build_backbone(pts_backbone)
        else:
            self.pts_backbone = None
        if pts_neck is not None:
            self.pts_neck = build_neck(pts_neck)
        else:
            self.pts_neck = None

        self.head = build_head(head)
        self.use_grid_mask = use_grid_mask
        if use_deformable_func:
            assert DAF_VALID, "deformable_aggregation needs to be set up."
        self.use_deformable_func = use_deformable_func
        if depth_branch is not None:
            self.depth_branch = build_from_cfg(depth_branch, PLUGIN_LAYERS)
        else:
            self.depth_branch = None
        if use_grid_mask:
            self.grid_mask = GridMask(
                True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7
            )

    @auto_fp16(apply_to=("img",), out_fp32=True)
    def extract_img_feat(self, img, return_depth=False, metas=None):
        bs = img.shape[0]
        if img.dim() == 5:  # multi-view
            num_cams = img.shape[1]
            img = img.flatten(end_dim=1)
        else:
            num_cams = 1
        if self.use_grid_mask and self.training:
            img = self.grid_mask(img)
        if "metas" in signature(self.img_backbone.forward).parameters:
            feature_maps = self.img_backbone(img, num_cams, metas=metas)
        else:
            feature_maps = self.img_backbone(img)
        if self.img_neck is not None:
            feature_maps = list(self.img_neck(feature_maps))
        for i, feat in enumerate(feature_maps):
            feature_maps[i] = torch.reshape(
                feat, (bs, num_cams) + feat.shape[1:]
            )
        if return_depth and self.depth_branch is not None:
            depths = self.depth_branch(
                feature_maps, metas.get("focal") if metas is not None else None
            )
        else:
            depths = None
        if self.use_deformable_func:
            feature_maps = feature_maps_format(feature_maps)
        if return_depth:
            return feature_maps, depths
        return feature_maps

    def extract_pts_feat(self, points):
        if self.pts_backbone is None or points is None:
            return None
        pts_feats = self.pts_backbone(points)
        if self.pts_neck is not None:
            pts_feats = self.pts_neck(pts_feats)
        return pts_feats

    def extract_feat(self, img, return_depth=False, metas=None, return_pts=False):
        img_out = self.extract_img_feat(img, return_depth=return_depth, metas=metas)
        pts_feats = None
        if return_pts and self.pts_backbone is not None and metas is not None:
            pts_feats = self.extract_pts_feat(metas.get("points"))
        if return_depth:
            feature_maps, depths = img_out
            if return_pts:
                return feature_maps, depths, pts_feats
            return feature_maps, depths
        if return_pts:
            return img_out, pts_feats
        return img_out

    @force_fp32(apply_to=("img",))
    def forward(self, img, **data):
        if self.training:
            return self.forward_train(img, **data)
        else:
            return self.forward_test(img, **data)

    def forward_train(self, img, **data):
        feature_maps, depths, pts_feats = self.extract_feat(
            img, return_depth=True, metas=data, return_pts=True
        )
        model_outs = self.head(feature_maps, data, pts_feats=pts_feats)
        output = self.head.loss(model_outs, data)
        if depths is not None and "gt_depth" in data:
            output["loss_dense_depth"] = self.depth_branch.loss(
                depths, data["gt_depth"]
            )
        return output

    def forward_test(self, img, **data):
        if isinstance(img, list):
            return self.aug_test(img, **data)
        else:
            return self.simple_test(img, **data)

    def simple_test(self, img, **data):
        feature_maps, pts_feats = self.extract_feat(
            img, return_depth=False, metas=data, return_pts=True
        )
        model_outs = self.head(feature_maps, data, pts_feats=pts_feats)
        results = self.head.post_process(model_outs, data)
        output = [{"img_bbox": result} for result in results]
        return output

    def aug_test(self, img, **data):
        # fake test time augmentation
        for key in data.keys():
            if isinstance(data[key], list):
                data[key] = data[key][0]
        return self.simple_test(img[0], **data)


DETECTORS.register_module(name="SparseSense", module=SparseDrive)
SparseSense = SparseDrive
