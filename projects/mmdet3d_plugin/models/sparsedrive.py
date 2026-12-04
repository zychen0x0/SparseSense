import copy
import os
from inspect import signature
import torch
from mmengine.model import BaseModel
from mmdet3d.registry import MODELS
from ..core.amp_utils import auto_fp16
from .grid_mask import GridMask

try:
    from ..ops import feature_maps_format, deformable_aggregation_function
    DAF_VALID = deformable_aggregation_function is not None
except Exception:
    feature_maps_format = None
    DAF_VALID = False

__all__ = ["SparseDrive", "SparseSense"]


def _build_model(cfg):
    if cfg is None or isinstance(cfg, torch.nn.Module):
        return cfg
    return MODELS.build(cfg)


@MODELS.register_module()
class SparseDrive(BaseModel):
    """MMEngine Multimodal True-3D Sparse Instance Perception & Motion Prediction Model."""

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
        data_preprocessor=None,
    ):
        if data_preprocessor is None:
            data_preprocessor = dict(type="SparseSenseDataPreprocessor")
        if isinstance(data_preprocessor, dict):
            data_preprocessor = _build_model(data_preprocessor)
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        img_backbone_cfg = copy.deepcopy(img_backbone)
        img_neck_cfg = copy.deepcopy(img_neck)
        if isinstance(img_backbone_cfg, dict):
            legacy_ckpt = img_backbone_cfg.pop("pretrained", None)
            ckpt = pretrained if pretrained is not None else legacy_ckpt
            if ckpt is not None and "init_cfg" not in img_backbone_cfg:
                img_backbone_cfg["init_cfg"] = dict(
                    type="Pretrained", checkpoint=ckpt
                )
            icfg = img_backbone_cfg.get("init_cfg")
            if isinstance(icfg, dict) and icfg.get("checkpoint"):
                cp = icfg["checkpoint"]
                if not os.path.isfile(cp):
                    fb = "ckpt/resnet50-19c8e357.pth"
                    if os.path.isfile(fb):
                        img_backbone_cfg["init_cfg"] = dict(type="Pretrained", checkpoint=fb)
                    else:
                        img_backbone_cfg["init_cfg"] = None
        if isinstance(img_neck_cfg, dict):
            nicfg = img_neck_cfg.get("init_cfg")
            if isinstance(nicfg, dict) and nicfg.get("checkpoint") and not os.path.isfile(nicfg["checkpoint"]):
                img_neck_cfg["init_cfg"] = None
        self.img_backbone = _build_model(img_backbone_cfg)
        self.img_neck = _build_model(img_neck_cfg)

        self.use_lidar = bool(use_lidar or pts_backbone is not None)
        self.pts_backbone = _build_model(pts_backbone)
        self.pts_neck = _build_model(pts_neck)

        self.head = _build_model(head)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.use_grid_mask = use_grid_mask
        if use_deformable_func:
            assert DAF_VALID, "deformable_aggregation_ext is not available."
        self.use_deformable_func = use_deformable_func
        self.depth_branch = _build_model(depth_branch)
        if use_grid_mask:
            self.grid_mask = GridMask(
                True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7
            )

    @auto_fp16(apply_to=("img",), out_fp32=True)
    def extract_img_feat(self, img, return_depth=False, metas=None):
        bs = img.shape[0]
        if img.dim() == 5:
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
        else:
            feature_maps = list(feature_maps)
        for i, feat in enumerate(feature_maps):
            feature_maps[i] = torch.reshape(
                feat, (bs, num_cams) + feat.shape[1:]
            )
        if metas is not None and len(feature_maps) > 0:
            metas["_pv_feat_level0"] = feature_maps[0]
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

    def forward(self, img, mode=None, **data):
        if mode is None:
            mode = "loss" if self.training else "predict"
        if mode == "loss":
            return self.forward_train(img, **data)
        if mode == "predict":
            return self.forward_test(img, **data)
        if mode == "tensor":
            feature_maps, pts_feats = self.extract_feat(
                img, return_depth=False, metas=data, return_pts=True
            )
            return self.head(feature_maps, data, pts_feats=pts_feats)
        raise ValueError(f"Unsupported forward mode: {mode}")

    def train_step(self, data, optim_wrapper):
        with optim_wrapper.optim_context(self):
            batch = self.data_preprocessor(data, True)
            losses = self.forward(mode="loss", **batch)
        parsed_losses, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(parsed_losses)
        return log_vars

    def val_step(self, data):
        batch = self.data_preprocessor(data, False)
        img_t = batch.get("img")
        use_bf16 = (
            isinstance(img_t, torch.Tensor)
            and img_t.is_cuda
            and torch.cuda.is_bf16_supported()
        )
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.forward(mode="predict", **batch)
        return self.forward(mode="predict", **batch)

    def test_step(self, data):
        return self.val_step(data)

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
        return self.simple_test(img, **data)

    def simple_test(self, img, **data):
        feature_maps, pts_feats = self.extract_feat(
            img, return_depth=False, metas=data, return_pts=True
        )
        model_outs = self.head(feature_maps, data, pts_feats=pts_feats)
        results = self.head.post_process(model_outs, data)
        metas = data.get("img_metas", [{}] * len(results))
        outputs = []
        for i, result in enumerate(results):
            meta = metas[i] if i < len(metas) else {}
            outputs.append(
                {
                    "img_bbox": result,
                    "sample_idx": meta.get("sample_idx"),
                    "token": meta.get("token"),
                }
            )
        return outputs

    def aug_test(self, img, **data):
        for key in list(data.keys()):
            if isinstance(data[key], list):
                data[key] = data[key][0]
        return self.simple_test(img[0], **data)


MODELS.register_module(name="SparseSense", module=SparseDrive, force=True)
SparseSense = SparseDrive
