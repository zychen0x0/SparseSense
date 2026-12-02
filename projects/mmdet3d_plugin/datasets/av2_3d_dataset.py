"""Argoverse 2 Sensor True-3D Dataset (`AV23DDataset`) for SparseSense.

Supports:
  - 7 Heterogeneous Ring Cameras (`ring_front_center` 2048x1550 portrait + 6x 1550x2048 landscape)
    automatically cropped/resized to a uniform `(fH, fW)` tensor with exact per-camera `lidar2img`;
  - Multi-sweep 64-beam-equivalent `.feather` LiDAR point clouds;
  - 10 core autonomous driving 3D object classes with continuous tracking `instance_inds`;
  - True-3D (`coords_dim=3`) vectorized HD maps (`ped_crossing`, `divider`, `boundary`);
  - Multi-agent future 5.0s / 6.0s motion prediction trajectories.
"""

import copy
import math
from os import path as osp
from typing import Dict, List, Optional

import mmengine
import numpy as np
import pyquaternion
from mmengine.dataset import Compose
from mmdet3d.registry import DATASETS
from shapely.geometry import LineString
from torch.utils.data import Dataset

AV2_RING_CAMERAS = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)

AV2_CLASSES = (
    "regular_vehicle",
    "large_vehicle",
    "bus",
    "truck",
    "vehicular_trailer",
    "pedestrian",
    "bicyclist",
    "motorcyclist",
    "construction_cone",
    "bollard",
)

AV2_MAP_CLASSES = (
    "ped_crossing",
    "divider",
    "boundary",
)


@DATASETS.register_module()
class AV23DDataset(Dataset):
    CLASSES = AV2_CLASSES
    MAP_CLASSES = AV2_MAP_CLASSES

    def __init__(
        self,
        ann_file: str,
        pipeline=None,
        data_root: Optional[str] = None,
        classes=None,
        map_classes=None,
        load_interval: int = 1,
        with_velocity: bool = True,
        modality: Optional[dict] = None,
        test_mode: bool = False,
        use_valid_flag: bool = False,
        data_aug_conf: Optional[dict] = None,
        sequences_split_num: int = 1,
        with_seq_flag: bool = False,
        keep_consistent_seq_aug: bool = True,
        work_dir: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.data_root = data_root
        self.ann_file = ann_file
        self.load_interval = load_interval
        self.with_velocity = with_velocity
        self.test_mode = test_mode
        self.use_valid_flag = use_valid_flag
        self.data_aug_conf = data_aug_conf
        self.sequences_split_num = sequences_split_num
        self.keep_consistent_seq_aug = keep_consistent_seq_aug
        self.work_dir = work_dir

        if classes is not None:
            self.CLASSES = tuple(classes)
        if map_classes is not None:
            self.MAP_CLASSES = tuple(map_classes)
        self.cat2id = {name: i for i, name in enumerate(self.CLASSES)}
        self.modality = modality or dict(use_camera=True, use_lidar=True)

        self.data_infos = self.load_annotations(self.ann_file)
        self.pipeline = Compose(pipeline) if pipeline is not None else None
        if with_seq_flag:
            self._set_sequence_group_flag()

    def __len__(self):
        return len(self.data_infos)

    def load_annotations(self, ann_file: str):
        data = mmengine.load(ann_file)
        infos = list(
            sorted(
                data["infos"],
                key=lambda e: (str(e.get("scene_token", "")), int(e["timestamp"])),
            )
        )
        infos = infos[:: self.load_interval]
        self.metadata = data.get("metadata", {"dataset": "av2-sensor-3d"})
        return infos

    def _set_sequence_group_flag(self):
        res = []
        curr_seq = 0
        prev_scene = None
        for idx, info in enumerate(self.data_infos):
            sc = info.get("scene_token")
            if idx > 0 and (sc != prev_scene or len(info.get("sweeps", [])) == 0):
                curr_seq += 1
            res.append(curr_seq)
            prev_scene = sc
        self.flag = np.array(res, dtype=np.int64)

        if self.sequences_split_num not in (1, None):
            if self.sequences_split_num == "all":
                self.flag = np.arange(len(self.data_infos), dtype=np.int64)
            elif self.sequences_split_num > 1:
                bin_counts = np.bincount(self.flag)
                new_flags = []
                curr_new_flag = 0
                for curr_flag in range(len(bin_counts)):
                    step = max(1, math.ceil(bin_counts[curr_flag] / self.sequences_split_num))
                    bounds = list(range(0, bin_counts[curr_flag], step)) + [bin_counts[curr_flag]]
                    for seg_len in np.diff(bounds):
                        new_flags.extend([curr_new_flag] * int(seg_len))
                        curr_new_flag += 1
                self.flag = np.array(new_flags, dtype=np.int64)

    def _resolve_path(self, p: str) -> str:
        p_norm = p.replace("\\", "/")
        if osp.exists(p_norm):
            return p_norm
        if self.data_root:
            if not osp.isabs(p_norm):
                cand = osp.join(self.data_root, p_norm)
                if osp.exists(cand):
                    return cand
            # Fallback: strip any foreign host prefix before {train,val,test}/<scene_id>/...
            for split_tag in ("train/", "val/", "test/"):
                marker = "/" + split_tag
                if marker in p_norm:
                    rel = split_tag + p_norm.split(marker, 1)[1]
                    return osp.join(self.data_root, rel)
                if p_norm.startswith(split_tag):
                    return osp.join(self.data_root, p_norm)
            if not osp.isabs(p_norm):
                return osp.join(self.data_root, p_norm)
        return p_norm

    def get_augmentation(self, info: Optional[dict] = None) -> Optional[dict]:
        """Build per-camera resize/crop configs unifying portrait `ring_front_center` & 6 landscape views."""
        if self.data_aug_conf is None:
            return None
        fH, fW = self.data_aug_conf["final_dim"]
        if not self.test_mode:
            scale_jitter = np.random.uniform(*self.data_aug_conf.get("resize_lim", (0.94, 1.06)))
            flip = bool(self.data_aug_conf.get("rand_flip", False) and np.random.choice([0, 1]))
            rotate = float(np.random.uniform(*self.data_aug_conf.get("rot_lim", (0.0, 0.0))))
            rotate_3d = float(np.random.uniform(*self.data_aug_conf.get("rot3d_range", (0.0, 0.0))))
        else:
            scale_jitter = 1.0
            flip = False
            rotate = 0.0
            rotate_3d = 0.0

        per_cam_configs = []
        cams_dict = info["cams"] if info is not None and "cams" in info else {}
        cam_keys = list(cams_dict.keys()) if cams_dict else list(AV2_RING_CAMERAS)
        for cam_name in cam_keys:
            c_info = cams_dict.get(cam_name, {})
            H_raw = int(c_info.get("height", 2048 if cam_name == "ring_front_center" else 1550))
            W_raw = int(c_info.get("width", 1550 if cam_name == "ring_front_center" else 2048))

            if H_raw > W_raw:
                # Portrait `ring_front_center` (2048x1550): scale width to match target width, crop sky top!
                base_scale = max(fW / float(W_raw), fH / float(H_raw * 0.65))
                rs = base_scale * max(scale_jitter, fW / (W_raw * base_scale))
                newW = max(fW, int(round(W_raw * rs)))
                newH = max(fH, int(round(H_raw * rs)))
                # Keep road-rich region [0.24*newH .. 0.24*newH + fH]
                top_default = int(np.clip(round(newH * 0.30), 0, max(newH - fH, 0)))
            else:
                # Landscape surround cameras (1550x2048): scale to cover (fW, fH) and crop upper sky!
                base_scale = max(fW / float(W_raw), fH / float(H_raw * 0.78))
                rs = base_scale * max(scale_jitter, max(fW / (W_raw * base_scale), fH / (H_raw * base_scale)))
                newW = max(fW, int(round(W_raw * rs)))
                newH = max(fH, int(round(H_raw * rs)))
                top_default = int(np.clip(round(newH * 0.22), 0, max(newH - fH, 0)))

            if not self.test_mode and newW > fW:
                crop_w = int(np.random.randint(0, newW - fW + 1))
            else:
                crop_w = (newW - fW) // 2
            crop_h = top_default
            per_cam_configs.append(
                {
                    "resize": (newW / float(W_raw), newH / float(H_raw)),
                    "resize_dims": (newW, newH),
                    "crop": [crop_w, crop_h, crop_w + fW, crop_h + fH],
                    "flip": flip,
                    "rotate": rotate,
                    "rotate_3d": rotate_3d,
                }
            )

        return {
            "per_cam_configs": per_cam_configs,
            "flip": flip,
            "rotate": rotate,
            "rotate_3d": rotate_3d,
        }

    def __getitem__(self, idx):
        if isinstance(idx, dict):
            raw_idx = idx["idx"]
            info = self.data_infos[raw_idx]
            aug_config = idx.get("aug_config")
            if aug_config is None or "per_cam_configs" not in aug_config:
                aug_config = self.get_augmentation(info)
            idx = raw_idx
        else:
            info = self.data_infos[idx]
            aug_config = self.get_augmentation(info)
        data = self.get_data_info(idx)
        data["aug_config"] = aug_config
        data = self.pipeline(data)
        return data

    def anno2geom(self, annos: dict) -> Dict[int, List[LineString]]:
        map_geoms = {}
        for label, anno_list in annos.items():
            lbl_int = int(label)
            map_geoms[lbl_int] = []
            for anno in anno_list:
                arr = np.asarray(anno, dtype=np.float32)
                if len(arr) >= 2:
                    map_geoms[lbl_int].append(LineString(arr))
        return map_geoms

    def get_data_info(self, index: int) -> dict:
        info = self.data_infos[index]
        sweeps = []
        for sw in info.get("sweeps", []):
            sw_copy = dict(sw)
            sw_copy["data_path"] = self._resolve_path(sw["data_path"])
            sweeps.append(sw_copy)

        input_dict = dict(
            token=info["token"],
            scene_token=info.get("scene_token", ""),
            sample_idx=index,
            map_location=info.get("map_location", "AV2"),
            pts_filename=self._resolve_path(info["lidar_path"]),
            sweeps=sweeps,
            timestamp=float(info["timestamp"]) / 1e6,
            lidar2global=np.asarray(info["lidar2global"], dtype=np.float64).copy(),
            ego_status=np.asarray(info.get("ego_status", np.zeros(10)), dtype=np.float32),
            map_infos=info["map_annos"],
            map_geoms=self.anno2geom(info["map_annos"]),
        )

        if self.modality.get("use_camera", True):
            image_paths, lidar2img_rts, lidar2cam_rts, cam_intrinsics, cam_dists = [], [], [], [], []
            for cam_name in AV2_RING_CAMERAS:
                cam_info = info["cams"][cam_name]
                image_paths.append(self._resolve_path(cam_info["data_path"]))
                lidar2cam = np.asarray(cam_info["lidar2cam"], dtype=np.float64).copy()
                K = np.asarray(cam_info["cam_intrinsic"], dtype=np.float64).copy()
                viewpad = np.eye(4, dtype=np.float64)
                viewpad[:3, :3] = K[:3, :3]
                lidar2img = viewpad @ lidar2cam
                lidar2img_rts.append(lidar2img)
                lidar2cam_rts.append(lidar2cam)
                cam_intrinsics.append(K)
                cam_dists.append(cam_info.get("cam_dist"))

            input_dict.update(
                dict(
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    lidar2cam=lidar2cam_rts,
                    cam_intrinsic=cam_intrinsics,
                    cam_dist=cam_dists,
                )
            )

        input_dict.update(self.get_ann_info(index))
        return input_dict

    def get_ann_info(self, index: int) -> dict:
        info = self.data_infos[index]
        gt_boxes = np.asarray(info["gt_boxes"], dtype=np.float32).copy()
        gt_names = np.asarray(info["gt_names"])
        num_pts = np.asarray(info.get("num_lidar_pts", np.ones(len(gt_boxes), dtype=np.int32)))
        mask = num_pts > 0 if not self.use_valid_flag else np.asarray(info["valid_flag"], dtype=bool)

        gt_boxes = gt_boxes[mask]
        gt_names = gt_names[mask]
        gt_labels = np.array(
            [self.cat2id[n] if n in self.cat2id else -1 for n in gt_names],
            dtype=np.int64,
        )
        if self.with_velocity:
            gt_vel = np.asarray(info.get("gt_velocity", np.zeros((len(mask), 2))), dtype=np.float32)[mask]
            gt_vel = np.nan_to_num(gt_vel, nan=0.0)
            gt_boxes = np.concatenate([gt_boxes[:, :7], gt_vel[:, :2]], axis=-1)

        instance_inds = np.asarray(
            info.get("instance_inds", np.arange(len(mask))), dtype=np.int64
        )[mask]
        fut_ts = int(info.get("fut_ts", 10))
        fut_trajs = np.asarray(
            info.get("gt_agent_fut_trajs", np.zeros((len(mask), fut_ts, 2))), dtype=np.float32
        )[mask]
        fut_masks = np.asarray(
            info.get("gt_agent_fut_masks", np.zeros((len(mask), fut_ts))), dtype=np.float32
        )[mask]

        return dict(
            gt_bboxes_3d=gt_boxes,
            gt_labels_3d=gt_labels,
            gt_names=gt_names,
            instance_inds=instance_inds,
            gt_agent_fut_trajs=fut_trajs,
            gt_agent_fut_masks=fut_masks,
        )
