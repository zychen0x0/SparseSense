import copy
from typing import List, Union

import torch

from mmengine.model import BaseModule
from mmdet3d.registry import MODELS


@MODELS.register_module()
class SparseDriveHead(BaseModule):
    """Unified multi-task sparse head for 3D det/track, True-3D online mapping, and 3D motion.

    Supports:
      - ``use_planning=False`` (zero planning / Ego Query / DPO parameters or runtime cost);
      - Optional training-only ``pv_seg_head`` (Perspective-View 2D map auxiliary supervision
        with 6-DoF + LiDAR Z-Buffer occlusion filtering, zero inference overhead).
    """

    def __init__(
        self,
        task_config: dict,
        det_head=None,
        map_head=None,
        motion_plan_head=None,
        motion_head=None,
        pv_seg_head=None,
        init_cfg=None,
        **kwargs,
    ):
        super(SparseDriveHead, self).__init__(init_cfg)
        self.task_config = dict(task_config)
        self.with_det = bool(self.task_config.get("with_det", True))
        self.with_map = bool(self.task_config.get("with_map", True))
        self.with_motion = bool(
            self.task_config.get(
                "with_motion", self.task_config.get("with_motion_plan", False)
            )
        )
        self.use_planning = bool(
            self.task_config.get(
                "use_planning", self.task_config.get("with_motion_plan", False)
            )
        )

        if self.with_det:
            assert det_head is not None
            self.det_head = MODELS.build(det_head)
        if self.with_map:
            assert map_head is not None
            self.map_head = MODELS.build(map_head)
        if pv_seg_head is not None and self.with_map:
            self.pv_seg_head = MODELS.build(pv_seg_head)
        else:
            self.pv_seg_head = None
        if self.with_motion:
            motion_cfg = motion_head if motion_head is not None else motion_plan_head
            assert motion_cfg is not None, (
                "Either `motion_head` or `motion_plan_head` must be provided when motion is enabled."
            )
            motion_cfg = copy.deepcopy(motion_cfg)
            if "use_planning" not in motion_cfg:
                motion_cfg["use_planning"] = self.use_planning
            self.motion_plan_head = MODELS.build(motion_cfg)

    def init_weights(self):
        if self.with_det:
            self.det_head.init_weights()
        if self.with_map:
            self.map_head.init_weights()
        if self.pv_seg_head is not None:
            self.pv_seg_head.init_weights()
        if self.with_motion:
            self.motion_plan_head.init_weights()

    def forward(
        self,
        feature_maps: Union[torch.Tensor, List],
        metas: dict,
        pts_feats=None,
    ):
        if self.with_det:
            det_output = self.det_head(feature_maps, metas, pts_feats=pts_feats)
        else:
            det_output = None

        if self.with_map:
            map_output = self.map_head(feature_maps, metas, pts_feats=pts_feats)
        else:
            map_output = None

        if self.with_motion:
            motion_output, planning_output = self.motion_plan_head(
                det_output,
                map_output,
                feature_maps,
                metas,
                self.det_head.anchor_encoder,
                self.det_head.instance_bank.mask,
                self.det_head.instance_bank.anchor_handler,
            )
        else:
            motion_output, planning_output = None, None

        return det_output, map_output, motion_output, planning_output

    def loss(self, model_outs, data):
        det_output, map_output, motion_output, planning_output = model_outs
        losses = dict()
        if self.with_det:
            loss_det = self.det_head.loss(det_output, data)
            losses.update(loss_det)

        if self.with_map:
            loss_map = self.map_head.loss(map_output, data)
            losses.update(loss_map)
            if self.pv_seg_head is not None and data.get("_pv_feat_level0") is not None:
                losses.update(self.pv_seg_head.loss(data["_pv_feat_level0"], data))

        if self.with_motion:
            motion_loss_cache = dict(
                indices=self.det_head.sampler.indices,
            )
            loss_motion = self.motion_plan_head.loss(
                motion_output,
                planning_output,
                data,
                motion_loss_cache,
            )
            losses.update(loss_motion)

        return losses

    def post_process(self, model_outs, data):
        det_output, map_output, motion_output, planning_output = model_outs
        batch_size = None
        if self.with_det:
            det_result = self.det_head.post_process(det_output)
            batch_size = len(det_result)

        if self.with_map:
            map_result = self.map_head.post_process(map_output)
            batch_size = len(map_result)

        if self.with_motion:
            motion_result, planning_result = self.motion_plan_head.post_process(
                det_output,
                motion_output,
                planning_output,
                data,
            )
            if batch_size is None:
                batch_size = len(motion_result)
        else:
            motion_result, planning_result = None, None

        assert batch_size is not None, "At least one task head must be enabled."
        results = [dict() for _ in range(batch_size)]
        for i in range(batch_size):
            if self.with_det:
                results[i].update(det_result[i])
            if self.with_map:
                results[i].update(map_result[i])
            if self.with_motion:
                results[i].update(motion_result[i])
                if self.use_planning and planning_result is not None:
                    results[i].update(planning_result[i])

        return results


MODELS.register_module(name="SparseSenseHead", module=SparseDriveHead)
SparseSenseHead = SparseDriveHead
