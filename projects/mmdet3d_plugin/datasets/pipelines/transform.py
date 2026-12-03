import numpy as np
import torch
import mmcv
from mmdet3d.registry import TRANSFORMS


def _to_tensor(data):
    if isinstance(data, torch.Tensor):
        return data
    if isinstance(data, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(data))
    return torch.as_tensor(data)


@TRANSFORMS.register_module(force=True)
class MultiScaleDepthMapGenerator(object):
    def __init__(self, downsample=1, max_depth=60):
        if not isinstance(downsample, (list, tuple)):
            downsample = [downsample]
        self.downsample = downsample
        self.max_depth = max_depth

    def __call__(self, input_dict):
        raw_pts = input_dict["points"]
        if raw_pts.shape[-1] >= 5:
            # Project ONLY current-frame (dt == 0) LiDAR points onto t=0 camera images to avoid moving-object trails!
            kf_mask = np.abs(raw_pts[:, 4]) < 1e-3
            if np.any(kf_mask):
                raw_pts = raw_pts[kf_mask]
        points = raw_pts[..., :3, None]
        gt_depth = []
        img_shapes = input_dict["img_shape"]
        for i, lidar2img in enumerate(input_dict["lidar2img"]):
            if isinstance(img_shapes, (list, tuple)) and isinstance(img_shapes[0], (list, tuple, np.ndarray)):
                H, W = img_shapes[i][:2]
            else:
                H, W = img_shapes[:2]

            pts_2d = (
                np.squeeze(lidar2img[:3, :3] @ points, axis=-1)
                + lidar2img[:3, 3]
            )
            pts_2d[:, :2] /= np.where(np.abs(pts_2d[:, 2:3]) > 1e-5, pts_2d[:, 2:3], 1e-5)
            U = np.round(pts_2d[:, 0]).astype(np.int32)
            V = np.round(pts_2d[:, 1]).astype(np.int32)
            depths = pts_2d[:, 2]
            mask = np.logical_and.reduce(
                [
                    V >= 0,
                    V < H,
                    U >= 0,
                    U < W,
                    depths >= 0.1,
                ]
            )
            V, U, depths = V[mask], U[mask], depths[mask]
            sort_idx = np.argsort(depths)[::-1]
            V, U, depths = V[sort_idx], U[sort_idx], depths[sort_idx]
            depths = np.clip(depths, 0.1, self.max_depth)
            for j, downsample in enumerate(self.downsample):
                if len(gt_depth) < j + 1:
                    gt_depth.append([])
                h, w = max(int(H / downsample), 1), max(int(W / downsample), 1)
                u = np.clip(np.floor(U / downsample).astype(np.int32), 0, w - 1)
                v = np.clip(np.floor(V / downsample).astype(np.int32), 0, h - 1)
                depth_map = np.ones([h, w], dtype=np.float32) * -1
                depth_map[v, u] = depths
                gt_depth[j].append(depth_map)

        input_dict["gt_depth"] = [
            torch.from_numpy(np.ascontiguousarray(np.stack(x))).float()
            for x in gt_depth
        ]
        return input_dict


@TRANSFORMS.register_module(force=True)
class NuScenesSparse4DAdaptor(object):
    def __init__(self):
        pass

    def __call__(self, input_dict):
        input_dict["projection_mat"] = torch.from_numpy(
            np.ascontiguousarray(np.stack(input_dict["lidar2img"]), dtype=np.float32)
        )
        input_dict["image_wh"] = torch.from_numpy(
            np.ascontiguousarray(
                np.array(input_dict["img_shape"], dtype=np.float32)[:, :2][:, ::-1]
            )
        )
        input_dict["T_global_inv"] = np.linalg.inv(input_dict["lidar2global"])
        input_dict["T_global"] = input_dict["lidar2global"]
        if "cam_intrinsic" in input_dict:
            cam_intr = np.ascontiguousarray(
                np.stack(input_dict["cam_intrinsic"]), dtype=np.float32
            )
            input_dict["cam_intrinsic"] = torch.from_numpy(cam_intr)
            input_dict["focal"] = input_dict["cam_intrinsic"][..., 0, 0]
        if "instance_inds" in input_dict:
            input_dict["instance_id"] = input_dict["instance_inds"]

        if "gt_bboxes_3d" in input_dict:
            if len(input_dict["gt_bboxes_3d"]) > 0:
                input_dict["gt_bboxes_3d"][:, 6] = self.limit_period(
                    input_dict["gt_bboxes_3d"][:, 6], offset=0.5, period=2 * np.pi
                )
            input_dict["gt_bboxes_3d"] = _to_tensor(input_dict["gt_bboxes_3d"]).float()
        if "gt_labels_3d" in input_dict:
            input_dict["gt_labels_3d"] = _to_tensor(input_dict["gt_labels_3d"]).long()

        imgs = [img.transpose(2, 0, 1) for img in input_dict["img"]]
        imgs = np.ascontiguousarray(np.stack(imgs, axis=0), dtype=np.float32)
        input_dict["img"] = torch.from_numpy(imgs)

        if "points" in input_dict:
            pts = np.ascontiguousarray(input_dict["points"], dtype=np.float32)
            input_dict["points"] = torch.from_numpy(pts).float()

        for key in ["gt_map_labels"]:
            if key in input_dict:
                input_dict[key] = _to_tensor(input_dict[key]).long()

        for key in [
            "gt_map_pts",
            "gt_agent_fut_trajs",
            "gt_agent_fut_masks",
            "gt_ego_fut_trajs",
            "gt_ego_fut_masks",
            "gt_ego_fut_cmd",
            "ego_status",
        ]:
            if key in input_dict:
                input_dict[key] = _to_tensor(input_dict[key]).float()

        return input_dict

    @staticmethod
    def limit_period(
        val: np.ndarray, offset: float = 0.5, period: float = np.pi
    ) -> np.ndarray:
        return val - np.floor(val / period + offset) * period


@TRANSFORMS.register_module(force=True)
class PackSparseSenseInputs(object):
    """MMEngine input packing transform (also registered under legacy alias `Collect`)."""

    DEFAULT_META_KEYS = ("token", "scene_token", "sample_idx", "timestamp", "T_global", "T_global_inv")

    def __init__(self, keys, meta_keys=()):
        self.keys = list(keys)
        merged_meta = list(meta_keys)
        for mk in self.DEFAULT_META_KEYS:
            if mk not in merged_meta:
                merged_meta.append(mk)
        self.meta_keys = merged_meta

    def __call__(self, results):
        packed = {}
        img_meta = {}
        for k in self.meta_keys:
            if k in results:
                img_meta[k] = results[k]
        packed["img_metas"] = img_meta
        for k in self.keys:
            if k not in results:
                continue
            if k == "timestamp":
                packed[k] = torch.as_tensor(results[k], dtype=torch.float64)
            else:
                packed[k] = results[k]
        return packed

    def __repr__(self):
        return f"{self.__class__.__name__}(keys={self.keys}, meta_keys={self.meta_keys})"


TRANSFORMS.register_module(name="Collect", module=PackSparseSenseInputs, force=True)


@TRANSFORMS.register_module(force=True)
class InstanceNameFilter(object):
    def __init__(self, classes):
        self.classes = classes
        self.labels = list(range(len(self.classes)))

    def __call__(self, input_dict):
        gt_labels_3d = input_dict["gt_labels_3d"]
        gt_bboxes_mask = np.array(
            [n in self.labels for n in gt_labels_3d], dtype=np.bool_
        )
        input_dict["gt_bboxes_3d"] = input_dict["gt_bboxes_3d"][gt_bboxes_mask]
        input_dict["gt_labels_3d"] = input_dict["gt_labels_3d"][gt_bboxes_mask]
        if "instance_inds" in input_dict:
            input_dict["instance_inds"] = input_dict["instance_inds"][gt_bboxes_mask]
        if "gt_agent_fut_trajs" in input_dict:
            input_dict["gt_agent_fut_trajs"] = input_dict["gt_agent_fut_trajs"][gt_bboxes_mask]
            input_dict["gt_agent_fut_masks"] = input_dict["gt_agent_fut_masks"][gt_bboxes_mask]
        return input_dict

    def __repr__(self):
        return f"{self.__class__.__name__}(classes={self.classes})"


@TRANSFORMS.register_module(force=True)
class CircleObjectRangeFilter(object):
    def __init__(
        self, class_dist_thred=[52.5] * 5 + [31.5] + [42] * 3 + [31.5]
    ):
        self.class_dist_thred = class_dist_thred

    def __call__(self, input_dict):
        gt_bboxes_3d = input_dict["gt_bboxes_3d"]
        gt_labels_3d = input_dict["gt_labels_3d"]
        if len(gt_bboxes_3d) == 0:
            return input_dict
        dist = np.sqrt(np.sum(gt_bboxes_3d[:, :2] ** 2, axis=-1))
        mask = np.zeros(len(dist), dtype=bool)
        for label_idx, dist_thred in enumerate(self.class_dist_thred):
            mask = np.logical_or(
                mask,
                np.logical_and(gt_labels_3d == label_idx, dist <= dist_thred),
            )

        input_dict["gt_bboxes_3d"] = gt_bboxes_3d[mask]
        input_dict["gt_labels_3d"] = gt_labels_3d[mask]
        if "instance_inds" in input_dict:
            input_dict["instance_inds"] = input_dict["instance_inds"][mask]
        if "gt_agent_fut_trajs" in input_dict:
            input_dict["gt_agent_fut_trajs"] = input_dict["gt_agent_fut_trajs"][mask]
            input_dict["gt_agent_fut_masks"] = input_dict["gt_agent_fut_masks"][mask]
        return input_dict

    def __repr__(self):
        return f"{self.__class__.__name__}(class_dist_thred={self.class_dist_thred})"


@TRANSFORMS.register_module(force=True)
class NormalizeMultiviewImage(object):
    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        results["img"] = [
            mmcv.imnormalize(img, self.mean, self.std, self.to_rgb)
            for img in results["img"]
        ]
        results["img_norm_cfg"] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb
        )
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})"


@TRANSFORMS.register_module(force=True)
class PointsRangeFilter(object):
    def __init__(self, point_cloud_range):
        self.point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)

    def __call__(self, results):
        points = results["points"]
        mask = (
            (points[:, 0] >= self.point_cloud_range[0])
            & (points[:, 1] >= self.point_cloud_range[1])
            & (points[:, 2] >= self.point_cloud_range[2])
            & (points[:, 0] <= self.point_cloud_range[3])
            & (points[:, 1] <= self.point_cloud_range[4])
            & (points[:, 2] <= self.point_cloud_range[5])
        )
        results["points"] = points[mask]
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(point_cloud_range={self.point_cloud_range.tolist()})"
