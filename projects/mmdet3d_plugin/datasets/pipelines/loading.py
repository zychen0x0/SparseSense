import cv2
import numpy as np
import mmcv
from mmengine.fileio import FileClient
from mmengine.utils import check_file_exist
from mmdet3d.registry import TRANSFORMS


def _load_av2_feather_points(pts_filename: str) -> np.ndarray:
    """Load Argoverse 2 `.feather` LiDAR sweep and rotate to unified SparseSense frame (+X right, +Y forward, +Z up)."""
    import pyarrow.feather as feather

    tbl = feather.read_table(pts_filename, columns=["x", "y", "z", "intensity"])
    x_av2 = tbl["x"].to_numpy().astype(np.float32)
    y_av2 = tbl["y"].to_numpy().astype(np.float32)
    z_av2 = tbl["z"].to_numpy().astype(np.float32)
    inten = tbl["intensity"].to_numpy().astype(np.float32)
    dt = np.zeros_like(x_av2)
    return np.stack([-y_av2, x_av2, z_av2, inten, dt], axis=-1)


@TRANSFORMS.register_module(force=True)
class LoadMultiViewImageFromFiles(object):
    """Load multi-view surround camera images supporting both homogeneous (nuScenes) and heterogeneous (AV2) sizes."""

    def __init__(self, to_float32=False, color_type="unchanged", undistort=True):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.undistort = undistort
        self._undistort_map_cache = {}

    def _fast_undistort(self, im: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        cache_key = (w, h, K.tobytes(), dist.tobytes())
        maps = self._undistort_map_cache.get(cache_key)
        if maps is None:
            if len(self._undistort_map_cache) >= 64:
                self._undistort_map_cache.clear()
            map1, map2 = cv2.initUndistortRectifyMap(
                K, dist, None, K, (w, h), cv2.CV_16SC2
            )
            maps = (map1, map2)
            self._undistort_map_cache[cache_key] = maps
        return cv2.remap(im, maps[0], maps[1], interpolation=cv2.INTER_LINEAR)

    def __call__(self, results):
        filename = results["img_filename"]
        cam_dist = results.get("cam_dist")
        cam_intr = results.get("cam_intrinsic")
        imgs = []
        for idx, name in enumerate(filename):
            im = mmcv.imread(name, self.color_type)
            if (
                self.undistort
                and cam_dist is not None
                and cam_intr is not None
                and idx < len(cam_dist)
                and cam_dist[idx] is not None
            ):
                dist = np.asarray(cam_dist[idx], dtype=np.float64)
                if np.any(np.abs(dist) > 1e-6):
                    K = np.asarray(cam_intr[idx][:3, :3], dtype=np.float64)
                    im = self._fast_undistort(im, K, dist)
            if self.to_float32:
                im = im.astype(np.float32)
            imgs.append(im)

        results["filename"] = filename
        results["img"] = imgs
        shapes = [im.shape for im in imgs]
        if len(set(shapes)) == 1:
            stacked_shape = shapes[0] + (len(imgs),)
            results["img_shape"] = stacked_shape
            results["ori_shape"] = stacked_shape
            results["pad_shape"] = stacked_shape
        else:
            results["img_shape"] = [im.shape[:2] for im in imgs]
            results["ori_shape"] = [im.shape[:2] for im in imgs]
            results["pad_shape"] = [im.shape[:2] for im in imgs]
        results["scale_factor"] = 1.0
        num_channels = 1 if len(imgs[0].shape) < 3 else imgs[0].shape[2]
        results["img_norm_cfg"] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False,
        )
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(to_float32={self.to_float32}, color_type='{self.color_type}')"


@TRANSFORMS.register_module(force=True)
class LoadPointsFromFile(object):
    """Load LiDAR Points From `.bin`, `.npy`, or Argoverse 2 `.feather` File."""

    def __init__(
        self,
        coord_type,
        load_dim=6,
        use_dim=[0, 1, 2],
        shift_height=False,
        use_color=False,
        file_client_args=dict(backend="disk"),
    ):
        self.shift_height = shift_height
        self.use_color = use_color
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        assert max(use_dim) < load_dim, f"Expect all used dimensions < {load_dim}, got {use_dim}"
        assert coord_type in ["CAMERA", "LIDAR", "DEPTH"]

        self.coord_type = coord_type
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None

    def _load_points(self, pts_filename):
        if str(pts_filename).endswith(".feather"):
            return _load_av2_feather_points(str(pts_filename))
        if self.file_client is None:
            self.file_client = FileClient(**self.file_client_args)
        try:
            if str(pts_filename).endswith(".npy"):
                return np.load(pts_filename).astype(np.float32)
            pts_bytes = self.file_client.get(pts_filename)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
        except ConnectionError:
            check_file_exist(pts_filename)
            if pts_filename.endswith(".npy"):
                points = np.load(pts_filename)
            else:
                points = np.fromfile(pts_filename, dtype=np.float32)
        return points

    def __call__(self, results):
        pts_filename = results["pts_filename"]
        points = self._load_points(pts_filename)
        points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3], np.expand_dims(height, 1), points[:, 3:]], 1
            )

        results["points"] = points
        return results


@TRANSFORMS.register_module(force=True)
class LoadPointsFromMultiSweeps(object):
    """Load and transform multi-sweep LiDAR point clouds (`.bin`, `.npy`, or AV2 `.feather`) to keyframe LiDAR frame."""

    def __init__(
        self,
        sweeps_num=9,
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
        file_client_args=dict(backend="disk"),
        pad_empty_sweeps=False,
        remove_close=True,
        close_radius=1.0,
        test_mode=False,
    ):
        self.sweeps_num = sweeps_num
        self.load_dim = load_dim
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.pad_empty_sweeps = pad_empty_sweeps
        self.remove_close = remove_close
        self.close_radius = close_radius
        self.test_mode = test_mode

    def _load_points(self, pts_filename):
        if str(pts_filename).endswith(".feather"):
            return _load_av2_feather_points(str(pts_filename)).reshape(-1, self.load_dim)
        if self.file_client is None:
            self.file_client = FileClient(**self.file_client_args)
        try:
            if str(pts_filename).endswith(".npy"):
                return np.load(pts_filename).astype(np.float32).reshape(-1, self.load_dim)
            pts_bytes = self.file_client.get(pts_filename)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
        except ConnectionError:
            check_file_exist(pts_filename)
            if pts_filename.endswith(".npy"):
                points = np.load(pts_filename)
            else:
                points = np.fromfile(pts_filename, dtype=np.float32)
        return points.reshape(-1, self.load_dim).copy()

    def _remove_close(self, points):
        x_filt = np.abs(points[:, 0]) < self.close_radius
        y_filt = np.abs(points[:, 1]) < self.close_radius
        return points[np.logical_not(np.logical_and(x_filt, y_filt))]

    def __call__(self, results):
        points = results["points"].copy()
        if points.shape[1] < 5:
            dt_col = np.zeros((points.shape[0], 1), dtype=points.dtype)
            points = np.concatenate([points, dt_col], axis=1)
        else:
            points[:, 4] = 0.0
        if self.remove_close:
            points = self._remove_close(points)

        sweeps = results.get("sweeps", [])
        ts = float(results["timestamp"])
        sweep_points_list = [points]

        if len(sweeps) == 0:
            if self.pad_empty_sweeps and self.sweeps_num > 0:
                for _ in range(self.sweeps_num):
                    sweep_points_list.append(points.copy())
        elif self.sweeps_num > 0:
            if len(sweeps) <= self.sweeps_num:
                choices = np.arange(len(sweeps))
            elif self.test_mode:
                choices = np.arange(self.sweeps_num)
            else:
                choices = np.random.choice(len(sweeps), self.sweeps_num, replace=False)
            for idx in choices:
                sweep = sweeps[idx]
                pts_sweep = self._load_points(sweep["data_path"])
                if self.remove_close:
                    pts_sweep = self._remove_close(pts_sweep)
                pts_sweep[:, :3] = (
                    pts_sweep[:, :3] @ sweep["sensor2lidar_rotation"].T
                    + sweep["sensor2lidar_translation"]
                )
                sweep_ts = float(sweep["timestamp"]) / 1e6
                dt = ts - sweep_ts
                if pts_sweep.shape[1] < 5:
                    dt_col = np.full((pts_sweep.shape[0], 1), dt, dtype=pts_sweep.dtype)
                    pts_sweep = np.concatenate([pts_sweep, dt_col], axis=1)
                else:
                    pts_sweep[:, 4] = dt
                sweep_points_list.append(pts_sweep)

        merged = np.concatenate(sweep_points_list, axis=0).astype(np.float32)
        results["points"] = merged[:, self.use_dim]
        return results
