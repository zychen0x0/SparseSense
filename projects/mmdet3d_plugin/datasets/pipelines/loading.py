import numpy as np
import mmcv
from mmengine.fileio import FileClient
from mmengine.utils import check_file_exist
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module(force=True)
class LoadMultiViewImageFromFiles(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool, optional): Whether to convert the img to float32.
            Defaults to False.
        color_type (str, optional): Color type of the file.
            Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type="unchanged"):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data.
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filename = results["img_filename"]
        # img is of shape (h, w, c, num_views)
        img = np.stack(
            [mmcv.imread(name, self.color_type) for name in filename], axis=-1
        )
        if self.to_float32:
            img = img.astype(np.float32)
        results["filename"] = filename
        # unravel to list, see `DefaultFormatBundle` in formatting.py
        # which will transpose each image separately and then stack into array
        results["img"] = [img[..., i] for i in range(img.shape[-1])]
        results["img_shape"] = img.shape
        results["ori_shape"] = img.shape
        # Set initial values for default meta_keys
        results["pad_shape"] = img.shape
        results["scale_factor"] = 1.0
        num_channels = 1 if len(img.shape) < 3 else img.shape[2]
        results["img_norm_cfg"] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False,
        )
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f"(to_float32={self.to_float32}, "
        repr_str += f"color_type='{self.color_type}')"
        return repr_str


@TRANSFORMS.register_module(force=True)
class LoadPointsFromFile(object):
    """Load Points From File.

    Load points from file.

    Args:
        coord_type (str): The type of coordinates of points cloud.
            Available options includes:
            - 'LIDAR': Points in LiDAR coordinates.
            - 'DEPTH': Points in depth coordinates, usually for indoor dataset.
            - 'CAMERA': Points in camera coordinates.
        load_dim (int, optional): The dimension of the loaded points.
            Defaults to 6.
        use_dim (list[int], optional): Which dimensions of the points to use.
            Defaults to [0, 1, 2]. For KITTI dataset, set use_dim=4
            or use_dim=[0, 1, 2, 3] to use the intensity dimension.
        shift_height (bool, optional): Whether to use shifted height.
            Defaults to False.
        use_color (bool, optional): Whether to use color features.
            Defaults to False.
        file_client_args (dict, optional): Config dict of file clients,
            refer to
            https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
            for more details. Defaults to dict(backend='disk').
    """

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
        assert (
            max(use_dim) < load_dim
        ), f"Expect all used dimensions < {load_dim}, got {use_dim}"
        assert coord_type in ["CAMERA", "LIDAR", "DEPTH"]

        self.coord_type = coord_type
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None

    def _load_points(self, pts_filename):
        """Private function to load point clouds data.

        Args:
            pts_filename (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
        if self.file_client is None:
            self.file_client = FileClient(**self.file_client_args)
        try:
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
        """Call function to load points data from file.

        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the point clouds data.
                Added key and value are described below.

                - points (:obj:`BasePoints`): Point clouds data.
        """
        pts_filename = results["pts_filename"]
        points = self._load_points(pts_filename)
        points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3], np.expand_dims(height, 1), points[:, 3:]], 1
            )
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(
                    color=[
                        points.shape[1] - 3,
                        points.shape[1] - 2,
                        points.shape[1] - 1,
                    ]
                )
            )

        results["points"] = points
        return results


@TRANSFORMS.register_module(force=True)
class LoadPointsFromMultiSweeps(object):
    """Load and transform multi-sweep LiDAR point clouds to keyframe LiDAR frame.

    Args:
        sweeps_num (int): Number of historical sweeps to accumulate (excluding keyframe).
        load_dim (int): Feature dimension of each stored point cloud file.
        use_dim (list[int] | int): Dimensions kept after setting dim 4 to delta-t.
        file_client_args (dict): File client configuration for loading `.pcd.bin`.
        pad_empty_sweeps (bool): Whether to repeat keyframe points when sweeps are empty.
        remove_close (bool): Whether to drop close-range ego vehicle self-hits.
        close_radius (float): XY radius threshold in meters for `remove_close`.
        test_mode (bool): If False, randomly subsample sweeps during training.
    """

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
        if self.file_client is None:
            self.file_client = FileClient(**self.file_client_args)
        try:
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
        # Pad or replace dim-4 (ring index) with delta time = 0.0 for keyframe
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
                choices = np.random.choice(
                    len(sweeps), self.sweeps_num, replace=False
                )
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
                    dt_col = np.full(
                        (pts_sweep.shape[0], 1), dt, dtype=pts_sweep.dtype
                    )
                    pts_sweep = np.concatenate([pts_sweep, dt_col], axis=1)
                else:
                    pts_sweep[:, 4] = dt
                sweep_points_list.append(pts_sweep)

        merged = np.concatenate(sweep_points_list, axis=0).astype(np.float32)
        results["points"] = merged[:, self.use_dim]
        return results
