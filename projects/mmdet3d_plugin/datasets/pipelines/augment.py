import cv2
import torch

import numpy as np
from numpy import random
import mmcv
from shapely.geometry import LineString
from mmdet3d.registry import TRANSFORMS
from PIL import Image


@TRANSFORMS.register_module(force=True)
class ResizeCropFlipImage(object):
    """Multi-view image resize/crop/flip supporting shared dict OR per-camera list of aug_configs (AV2)."""

    def __call__(self, results):
        aug_config = results.get("aug_config")
        if aug_config is None:
            return results
        imgs = results["img"]
        N = len(imgs)
        per_cam = aug_config.get("per_cam_configs") if isinstance(aug_config, dict) else None
        new_imgs = []
        for i in range(N):
            cfg_i = per_cam[i] if (per_cam is not None and i < len(per_cam)) else aug_config
            img, mat = self._img_transform(imgs[i], cfg_i)
            new_imgs.append(img)
            results["lidar2img"][i] = mat @ results["lidar2img"][i]
            if "cam_intrinsic" in results:
                K_new = mat[:3, :3] @ results["cam_intrinsic"][i][:3, :3]
                # Keep fx, fy positive magnitude even under horizontal flip (DenseDepthNet focal scale)
                K_new[0, 0] = abs(K_new[0, 0])
                K_new[1, 1] = abs(K_new[1, 1])
                results["cam_intrinsic"][i][:3, :3] = K_new

        results["img"] = new_imgs
        results["img_shape"] = [x.shape[:2] for x in new_imgs]
        return results

    def _img_transform(self, img, aug_configs):
        H, W = img.shape[:2]
        resize = aug_configs.get("resize", 1.0)
        if isinstance(resize, (tuple, list)):
            rw, rh = float(resize[0]), float(resize[1])
        else:
            rw = rh = float(resize)
        new_w, new_h = int(round(W * rw)), int(round(H * rh))
        resize_dims = (new_w, new_h)
        crop = aug_configs.get("crop", [0, 0, new_w, new_h])
        flip = bool(aug_configs.get("flip", False))
        rotate = float(aug_configs.get("rotate", 0))

        transform_matrix = np.eye(3)
        transform_matrix[0, 0] = rw
        transform_matrix[1, 1] = rh
        transform_matrix[:2, 2] -= np.array(crop[:2])
        if flip:
            flip_matrix = np.array(
                [[-1, 0, crop[2] - crop[0]], [0, 1, 0], [0, 0, 1]]
            )
            transform_matrix = flip_matrix @ transform_matrix
        rotate_rad = rotate / 180 * np.pi
        rot_matrix = np.array(
            [
                [np.cos(rotate_rad), np.sin(rotate_rad), 0],
                [-np.sin(rotate_rad), np.cos(rotate_rad), 0],
                [0, 0, 1],
            ]
        )
        out_w, out_h = int(crop[2] - crop[0]), int(crop[3] - crop[1])
        rot_center = np.array([out_w, out_h]) / 2.0
        rot_matrix[:2, 2] = -rot_matrix[:2, :2] @ rot_center + rot_center
        transform_matrix = rot_matrix @ transform_matrix

        # Fast & dtype-safe OpenCV resize/crop/flip/rotate (works natively for both uint8 and float32!)
        img_rs = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        c0, c1, c2, c3 = int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])
        # Pad safely if crop extends outside resized image
        if c0 < 0 or c1 < 0 or c2 > new_w or c3 > new_h:
            pad_l, pad_t = max(0, -c0), max(0, -c1)
            pad_r, pad_b = max(0, c2 - new_w), max(0, c3 - new_h)
            img_rs = cv2.copyMakeBorder(
                img_rs, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0
            )
            c0, c1, c2, c3 = c0 + pad_l, c1 + pad_t, c2 + pad_l, c3 + pad_t
        img_cr = img_rs[c1:c3, c0:c2]
        if flip:
            img_cr = img_cr[:, ::-1]
        if abs(rotate) > 1e-4:
            M_rot = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), rotate, 1.0)
            img_cr = cv2.warpAffine(
                np.ascontiguousarray(img_cr),
                M_rot,
                (out_w, out_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        img_out = np.ascontiguousarray(img_cr, dtype=np.float32)

        extend_matrix = np.eye(4)
        extend_matrix[:3, :3] = transform_matrix
        return img_out, extend_matrix


@TRANSFORMS.register_module(force=True)
class BBoxRotation(object):
    def __call__(self, results):
        aug_cfg = results.get("aug_config")
        if aug_cfg is None:
            return results
        angle = aug_cfg.get("rotate_3d", 0.0)
        if angle == 0.0:
            return results
        rot_cos = np.cos(angle)
        rot_sin = np.sin(angle)

        rot_mat = np.array(
            [
                [rot_cos, -rot_sin, 0, 0],
                [rot_sin, rot_cos, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        rot_mat_inv = np.linalg.inv(rot_mat)
        rot_2d_T = np.array([[rot_cos, rot_sin], [-rot_sin, rot_cos]], dtype=np.float32)

        num_view = len(results["lidar2img"])
        for view in range(num_view):
            results["lidar2img"][view] = results["lidar2img"][view] @ rot_mat_inv
            if "lidar2cam" in results and view < len(results["lidar2cam"]):
                results["lidar2cam"][view] = results["lidar2cam"][view] @ rot_mat_inv
        if "lidar2global" in results:
            results["lidar2global"] = results["lidar2global"] @ rot_mat_inv
        if "gt_bboxes_3d" in results and len(results["gt_bboxes_3d"]) > 0:
            results["gt_bboxes_3d"] = self.box_rotate(results["gt_bboxes_3d"], angle)
        if "points" in results and len(results["points"]) > 0:
            rot_mat_T = np.array(
                [[rot_cos, rot_sin, 0], [-rot_sin, rot_cos, 0], [0, 0, 1]],
                dtype=results["points"].dtype,
            )
            results["points"][:, :3] = results["points"][:, :3] @ rot_mat_T
        if "map_geoms" in results:
            new_geoms = {}
            for lbl, g_list in results["map_geoms"].items():
                new_geoms[lbl] = []
                for g in g_list:
                    pts = np.asarray(g.coords if hasattr(g, "coords") else g, dtype=np.float32).copy()
                    pts[:, :2] = pts[:, :2] @ rot_2d_T
                    new_geoms[lbl].append(LineString(pts))
            results["map_geoms"] = new_geoms
        if "gt_agent_fut_trajs" in results and len(results["gt_agent_fut_trajs"]) > 0:
            results["gt_agent_fut_trajs"] = results["gt_agent_fut_trajs"] @ rot_2d_T
        return results

    @staticmethod
    def box_rotate(bbox_3d, angle):
        rot_cos = np.cos(angle)
        rot_sin = np.sin(angle)
        rot_mat_T = np.array(
            [[rot_cos, rot_sin, 0], [-rot_sin, rot_cos, 0], [0, 0, 1]]
        )
        bbox_3d[:, :3] = bbox_3d[:, :3] @ rot_mat_T
        bbox_3d[:, 6] += angle
        if bbox_3d.shape[-1] > 7:
            vel_dims = bbox_3d[:, 7:].shape[-1]
            bbox_3d[:, 7:] = bbox_3d[:, 7:] @ rot_mat_T[:vel_dims, :vel_dims]
        return bbox_3d


@TRANSFORMS.register_module(force=True)
class PhotoMetricDistortionMultiViewImage:
    def __init__(
        self,
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18,
    ):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        imgs = results["img"]
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, (
                "PhotoMetricDistortion needs the input image of dtype np.float32,"
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            )
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta, self.brightness_delta)
                img += delta

            mode = random.randint(2)
            if mode == 1 and random.randint(2):
                img *= random.uniform(self.contrast_lower, self.contrast_upper)

            img = mmcv.bgr2hsv(img)
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower, self.saturation_upper)
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360
            img = mmcv.hsv2bgr(img)

            if mode == 0 and random.randint(2):
                img *= random.uniform(self.contrast_lower, self.contrast_upper)
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results["img"] = new_imgs
        return results

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(brightness_delta={self.brightness_delta}, "
            f"contrast_range={(self.contrast_lower, self.contrast_upper)}, "
            f"saturation_range={(self.saturation_lower, self.saturation_upper)}, "
            f"hue_delta={self.hue_delta})"
        )
