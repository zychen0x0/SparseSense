from typing import List, Tuple, Union, Dict

import numpy as np
from shapely.geometry import LineString
from numpy.typing import NDArray

from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module(force=True)
class VectorizeMap(object):
    """Generate 2D (`coords_dim=2`) or True-3D (`coords_dim=3`) vectorized map point sets."""

    def __init__(
        self,
        roi_size: Union[Tuple, List],
        normalize: bool,
        coords_dim: int = 2,
        simplify: bool = False,
        sample_num: int = -1,
        sample_dist: float = -1,
        permute: bool = False,
    ):
        self.coords_dim = coords_dim
        self.sample_num = sample_num
        self.sample_dist = sample_dist
        self.roi_size = np.array(roi_size, dtype=np.float32)
        self.normalize = normalize
        self.simplify = simplify
        self.permute = permute

        if sample_dist > 0:
            assert sample_num < 0 and not simplify
            self.sample_fn = self.interp_fixed_dist
        elif sample_num > 0:
            assert sample_dist < 0 and not simplify
            self.sample_fn = self.interp_fixed_num
        else:
            assert simplify

    def interp_fixed_num(self, line: LineString) -> NDArray:
        if line.length < 1e-6:
            pt = np.asarray(line.coords, dtype=np.float32)[0:1]
            return np.repeat(pt, self.sample_num, axis=0)
        distances = np.linspace(0, line.length, self.sample_num)
        sampled_points = np.array(
            [list(line.interpolate(distance).coords) for distance in distances],
            dtype=np.float32,
        ).squeeze(axis=1)
        return sampled_points

    def interp_fixed_dist(self, line: LineString) -> NDArray:
        distances = list(np.arange(self.sample_dist, line.length, self.sample_dist))
        distances = [0] + distances + [line.length]
        sampled_points = np.array(
            [list(line.interpolate(distance).coords) for distance in distances],
            dtype=np.float32,
        ).squeeze(axis=1)
        return sampled_points

    def get_vectorized_lines(self, map_geoms: Dict) -> Dict:
        vectors = {}
        for label, geom_list in map_geoms.items():
            vectors[label] = []
            for geom in geom_list:
                if isinstance(geom, np.ndarray):
                    if len(geom) < 2:
                        continue
                    geom = LineString(geom)
                if geom.geom_type == "LineString":
                    if self.simplify:
                        line = geom.simplify(0.2, preserve_topology=True)
                        line = np.array(line.coords, dtype=np.float32)
                    else:
                        line = self.sample_fn(geom)
                    if line.shape[-1] < self.coords_dim:
                        pad_z = np.zeros((len(line), self.coords_dim - line.shape[-1]), dtype=np.float32)
                        line = np.concatenate([line, pad_z], axis=-1)
                    line = line[:, : self.coords_dim]

                    if self.normalize:
                        line = self.normalize_line(line)
                    if self.permute:
                        line = self.permute_line(line)
                    vectors[label].append(line)
                elif geom.geom_type == "Polygon":
                    continue
                else:
                    raise ValueError("map geoms must be either LineString or Polygon!")
        return vectors

    def normalize_line(self, line: NDArray) -> NDArray:
        c_dim = line.shape[-1]
        if c_dim == 3:
            z_span = float(self.roi_size[2]) if len(self.roi_size) >= 3 else 12.0
            dims = np.array([self.roi_size[0], self.roi_size[1], z_span], dtype=np.float32)
        else:
            dims = np.array([self.roi_size[0], self.roi_size[1]], dtype=np.float32)
        origin = -0.5 * dims
        line = (line - origin) / (dims + 1e-5)
        return line

    def permute_line(self, line: np.ndarray, padding=1e5):
        is_closed = np.allclose(line[0], line[-1], atol=1e-3)
        num_points = len(line)
        permute_num = num_points - 1
        permute_lines_list = []
        if is_closed:
            pts_to_permute = line[:-1, :]
            for shift_i in range(permute_num):
                permute_lines_list.append(np.roll(pts_to_permute, shift_i, axis=0))
            flip_pts_to_permute = np.flip(pts_to_permute, axis=0)
            for shift_i in range(permute_num):
                permute_lines_list.append(np.roll(flip_pts_to_permute, shift_i, axis=0))
        else:
            permute_lines_list.append(line)
            permute_lines_list.append(np.flip(line, axis=0))

        permute_lines_array = np.stack(permute_lines_list, axis=0)

        if is_closed:
            tmp = np.zeros((permute_num * 2, num_points, self.coords_dim), dtype=np.float32)
            tmp[:, :-1, :] = permute_lines_array
            tmp[:, -1, :] = permute_lines_array[:, 0, :]
            permute_lines_array = tmp
        else:
            pad_arr = np.full([permute_num * 2 - 2, num_points, self.coords_dim], padding, dtype=np.float32)
            permute_lines_array = np.concatenate((permute_lines_array, pad_arr), axis=0)

        return permute_lines_array

    def __call__(self, input_dict):
        if "map_geoms" not in input_dict:
            return input_dict
        map_geoms = input_dict["map_geoms"]
        vectors = self.get_vectorized_lines(map_geoms)

        if self.permute:
            gt_map_labels, gt_map_pts = [], []
            for label, vecs in vectors.items():
                for vec in vecs:
                    gt_map_labels.append(label)
                    gt_map_pts.append(vec)
            input_dict["gt_map_labels"] = np.array(gt_map_labels, dtype=np.int64)
            if len(gt_map_pts) == 0:
                input_dict["gt_map_pts"] = np.zeros(
                    (0, 2 * (self.sample_num - 1), self.sample_num, self.coords_dim),
                    dtype=np.float32,
                )
            else:
                input_dict["gt_map_pts"] = np.array(gt_map_pts, dtype=np.float32).reshape(
                    -1, 2 * (self.sample_num - 1), self.sample_num, self.coords_dim
                )
        else:
            input_dict["vectors"] = vectors

        return input_dict

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(simplify={self.simplify}, "
            f"sample_num={self.sample_num}, sample_dist={self.sample_dist}, "
            f"roi_size={self.roi_size}, coords_dim={self.coords_dim})"
        )
