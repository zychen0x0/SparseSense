"""Argoverse 2 Sensor -> SparseSense True-3D (`coords_dim=3`) Unified Converter & 3D K-Means Anchor Generator.

Converts native Argoverse 2 Sensor `.feather` + `log_map_archive_*.json` scenarios into:
  - `av2_infos_{train,val}.pkl`:
      * 7 Ring Cameras with exact timestamp-compensated 6-DoF `lidar2cam`, `cam_intrinsic`, `cam_dist`
      * Multi-sweep 64-beam-equivalent `.feather` LiDAR sweeps with 6-DoF `sensor2lidar`
      * 10-class 3D object cuboids `[x, y, z, w, l, h, yaw]`, ego-frame `[vx, vy]`, continuous `instance_inds`
      * True-3D (`coords_dim=3`) `(x, y, z)` map polylines (`0: ped_crossing`, `1: divider`, `2: boundary`)
      * Future 12-step (@ 2Hz = 6.0s) agent motion trajectory deltas & masks
  - 3D K-Means anchors (`kmeans_av2_det_900.npy`, `kmeans_av2_map3d_100.npy` `[100, 20, 3]`, `kmeans_av2_motion_6.npy`)

All geometric quantities use SparseSense's unified right-handed metric frame:
  `+X` = ego right (`-Y_av2`), `+Y` = ego forward (`+X_av2`), `+Z` = up (`+Z_av2`, `z=0` at ground).
"""

import argparse
import concurrent.futures
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mmengine
import numpy as np
import pyarrow.feather as feather
from av2.map.map_api import ArgoverseStaticMap
from scipy.spatial.transform import Rotation
from sklearn.cluster import MiniBatchKMeans

RING_CAMERAS = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)

AV2_RAW_TO_10CLS = {
    "REGULAR_VEHICLE": "regular_vehicle",
    "LARGE_VEHICLE": "large_vehicle",
    "BOX_TRUCK": "truck",
    "TRUCK": "truck",
    "TRUCK_CAB": "truck",
    "BUS": "bus",
    "SCHOOL_BUS": "bus",
    "ARTICULATED_BUS": "bus",
    "VEHICULAR_TRAILER": "vehicular_trailer",
    "PEDESTRIAN": "pedestrian",
    "STROLLER": "pedestrian",
    "WHEELCHAIR": "pedestrian",
    "BICYCLIST": "bicyclist",
    "BICYCLE": "bicyclist",
    "WHEELED_RIDER": "bicyclist",
    "MOTORCYCLIST": "motorcyclist",
    "MOTORCYCLE": "motorcyclist",
    "CONSTRUCTION_CONE": "construction_cone",
    "CONSTRUCTION_BARREL": "construction_cone",
    "BOLLARD": "bollard",
    "SIGN": "bollard",
    "STOP_SIGN": "bollard",
}

AV2_10_CLASSES = (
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

# Orthogonal rigid rotation from SparseSense frame (+X right, +Y fwd, +Z up) -> AV2 ego (+X fwd, +Y left, +Z up):
# x_av2 = +y_ss, y_av2 = -x_ss, z_av2 = +z_ss
T_AV2_FROM_SS = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
T_SS_FROM_AV2 = np.linalg.inv(T_AV2_FROM_SS)


def _se3(qw, qx, qy, qz, tx, ty, tz) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [tx, ty, tz]
    return T


def _resample_3d(pts: np.ndarray, n: int = 20) -> np.ndarray:
    if len(pts) < 2:
        return np.repeat(pts[:1, :3], n, axis=0).astype(np.float32)
    seg = np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 1e-5:
        return np.repeat(pts[:1, :3], n, axis=0).astype(np.float32)
    t = np.linspace(0.0, cum[-1], n)
    out = np.stack([np.interp(t, cum, pts[:, d]) for d in range(3)], axis=-1)
    return out.astype(np.float32)


def _sanitize_3d_polyline(pts: np.ndarray, fallback_z: float = 0.0, min_pts: int = 2) -> Optional[np.ndarray]:
    """Clean rare NaN/Inf vertices in AV2 `log_map_archive_*.json` without losing valid 3D elevation."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < min_pts:
        return None
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.full(len(arr), fallback_z, dtype=np.float64)])
    else:
        arr = arr[:, :3].copy()
    xy_ok = np.isfinite(arr[:, :2]).all(axis=-1)
    if not np.all(xy_ok):
        arr = arr[xy_ok]
    if len(arr) < min_pts:
        return None
    z_ok = np.isfinite(arr[:, 2])
    if not np.all(z_ok):
        if np.any(z_ok):
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=-1))])
            arr[:, 2] = np.interp(s, s[z_ok], arr[z_ok, 2])
        else:
            arr[:, 2] = fallback_z
    return arr


def _clip_polyline_3d_to_roi(
    xyz_ss: np.ndarray, roi_size: Tuple[float, float, float] = (30.0, 60.0, 12.0)
) -> List[np.ndarray]:
    """Densify gently and split 3D polyline into contiguous in-ROI segments `[-rx/2, rx/2] x [-ry/2, ry/2]`."""
    finite_m = np.isfinite(xyz_ss[:, :3]).all(axis=-1)
    if not np.all(finite_m):
        xyz_ss = xyz_ss[finite_m]
    if len(xyz_ss) < 2:
        return []
    # Densify at 0.5m step so ROI boundary clipping is clean in 3D without losing elevation Z!
    seg_len = float(np.linalg.norm(np.diff(xyz_ss[:, :2], axis=0), axis=-1).sum())
    if not np.isfinite(seg_len) or seg_len < 1e-4:
        return []
    n_dense = max(len(xyz_ss), int(np.ceil(seg_len / 0.5)) + 1)
    dense = _resample_3d(xyz_ss, min(n_dense, 400))

    hx, hy, hz = 0.5 * roi_size[0], 0.5 * roi_size[1], 0.5 * roi_size[2]
    inside = (
        (np.abs(dense[:, 0]) <= hx)
        & (np.abs(dense[:, 1]) <= hy)
        & (np.abs(dense[:, 2]) <= hz)
    )
    if not np.any(inside):
        return []
    idx = np.where(inside)[0]
    splits = np.where(np.diff(idx) > 1)[0] + 1
    out = []
    for chunk in np.split(idx, splits):
        if len(chunk) >= 2:
            sub = dense[chunk]
            if np.linalg.norm(np.diff(sub[:, :2], axis=0), axis=-1).sum() >= 1.0:
                out.append(sub.astype(np.float32))
    return out


def convert_single_scenario(
    scene_dir: Path,
    frame_stride: int = 1,
    max_sweeps: int = 5,
    fut_ts: int = 12,
    fut_dt: float = 0.5,
    roi_size: Tuple[float, float, float] = (30.0, 60.0, 12.0),
    global_track_map: Optional[Dict[str, int]] = None,
    av2_root: Optional[Path] = None,
    scene_idx: int = 0,
) -> List[dict]:
    if global_track_map is None:
        global_track_map = {}

    def _portable_path(p: Path) -> str:
        if av2_root is not None:
            try:
                return p.relative_to(av2_root).as_posix()
            except ValueError:
                pass
        return p.as_posix()

    id_base = int(scene_idx + 1) * 100_000

    scene_id = scene_dir.name
    pose_df = feather.read_table(scene_dir / "city_SE3_egovehicle.feather").to_pydict()
    pose_ts = np.asarray(pose_df["timestamp_ns"], dtype=np.int64)
    p_ord = np.argsort(pose_ts)
    pose_ts = pose_ts[p_ord]
    pose_mats = np.stack(
        [
            _se3(
                pose_df["qw"][i],
                pose_df["qx"][i],
                pose_df["qy"][i],
                pose_df["qz"][i],
                pose_df["tx_m"][i],
                pose_df["ty_m"][i],
                pose_df["tz_m"][i],
            )
            for i in p_ord
        ],
        axis=0,
    )

    def get_city_SE3_ego(ts_ns: int) -> np.ndarray:
        idx = int(np.searchsorted(pose_ts, ts_ns))
        if idx <= 0:
            return pose_mats[0]
        if idx >= len(pose_ts):
            return pose_mats[-1]
        return pose_mats[idx] if abs(pose_ts[idx] - ts_ns) < abs(pose_ts[idx - 1] - ts_ns) else pose_mats[idx - 1]

    ext_df = feather.read_table(scene_dir / "calibration" / "egovehicle_SE3_sensor.feather").to_pydict()
    ego_SE3_sensor = {
        ext_df["sensor_name"][i]: _se3(
            ext_df["qw"][i],
            ext_df["qx"][i],
            ext_df["qy"][i],
            ext_df["qz"][i],
            ext_df["tx_m"][i],
            ext_df["ty_m"][i],
            ext_df["tz_m"][i],
        )
        for i in range(len(ext_df["sensor_name"]))
    }

    int_df = feather.read_table(scene_dir / "calibration" / "intrinsics.feather").to_pydict()
    cam_K, cam_dist, cam_hw = {}, {}, {}
    for i, name in enumerate(int_df["sensor_name"]):
        cam_K[name] = np.array(
            [
                [int_df["fx_px"][i], 0.0, int_df["cx_px"][i]],
                [0.0, int_df["fy_px"][i], int_df["cy_px"][i]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cam_dist[name] = np.array(
            [int_df["k1"][i], int_df["k2"][i], 0.0, 0.0, int_df["k3"][i]], dtype=np.float64
        )
        cam_hw[name] = (int(int_df["height_px"][i]), int(int_df["width_px"][i]))

    # Extract City-frame True 3D map vectors once per scenario
    map_files = list((scene_dir / "map").glob("log_map_archive_*.json"))
    city_name = (
        map_files[0].stem.split("____")[-1].split("_city")[0]
        if map_files and "____" in map_files[0].stem
        else "AV2"
    )
    avm = ArgoverseStaticMap.from_json(map_files[0])
    fallback_city_z = float(np.nanmedian(pose_mats[:, 2, 3])) if len(pose_mats) > 0 else 0.0
    city_map_3d: Dict[int, List[np.ndarray]] = {0: [], 1: [], 2: []}
    for pc in avm.get_scenario_ped_crossings():
        poly = _sanitize_3d_polyline(pc.polygon, fallback_z=fallback_city_z, min_pts=3)
        if poly is not None:
            if np.linalg.norm(poly[0] - poly[-1]) > 0.05:
                poly = np.vstack([poly, poly[0:1]])
            city_map_3d[0].append(poly)
    for da in avm.get_scenario_vector_drivable_areas():
        b = _sanitize_3d_polyline(da.xyz, fallback_z=fallback_city_z, min_pts=2)
        if b is not None:
            city_map_3d[2].append(b)
    for ls in avm.get_scenario_lane_segments():
        if ls.is_intersection:
            continue
        for bnd, mtype_obj in (
            (ls.left_lane_boundary, getattr(ls, "left_mark_type", "")),
            (ls.right_lane_boundary, getattr(ls, "right_mark_type", "")),
        ):
            mtype = str(mtype_obj)
            if "NONE" in mtype or "UNKNOWN" in mtype:
                continue
            xyz = _sanitize_3d_polyline(bnd.xyz, fallback_z=fallback_city_z, min_pts=2)
            if xyz is not None:
                city_map_3d[1].append(xyz)

    lidar_files = sorted((scene_dir / "sensors" / "lidar").glob("*.feather"), key=lambda p: int(p.stem))
    lidar_ts_all = np.array([int(p.stem) for p in lidar_files], dtype=np.int64)

    cam_files = {}
    for cam in RING_CAMERAS:
        cf = sorted((scene_dir / "sensors" / "cameras" / cam).glob("*.jpg"), key=lambda p: int(p.stem))
        cam_files[cam] = (np.array([int(p.stem) for p in cf], dtype=np.int64), cf)

    # Index 3D object annotations & build city-frame trajectories for velocity & future 6s GT
    annos_by_ts: Dict[int, list] = {}
    track_city_traj: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    anno_path = scene_dir / "annotations.feather"
    if anno_path.exists():
        adf = feather.read_table(anno_path).to_pydict()
        raw_tracks: Dict[str, List[Tuple[int, np.ndarray]]] = {}
        for i in range(len(adf["timestamp_ns"])):
            cat_raw = adf["category"][i]
            if cat_raw not in AV2_RAW_TO_10CLS:
                continue
            ts = int(adf["timestamp_ns"][i])
            uid = f"{scene_id}_{adf['track_uuid'][i]}"
            if uid not in global_track_map:
                global_track_map[uid] = id_base + len(global_track_map) + 1
            T_c_e = get_city_SE3_ego(ts)
            pos_av2 = np.array([adf["tx_m"][i], adf["ty_m"][i], adf["tz_m"][i]], dtype=np.float64)
            if not np.all(np.isfinite(pos_av2)):
                continue
            pos_city = T_c_e[:3, :3] @ pos_av2 + T_c_e[:3, 3]
            yaw_av2 = float(
                Rotation.from_quat([adf["qx"][i], adf["qy"][i], adf["qz"][i], adf["qw"][i]]).as_euler("zyx")[0]
            )
            raw_npts = adf["num_interior_pts"][i]
            npts_i = int(raw_npts) if (raw_npts is not None and np.isfinite(raw_npts)) else 0
            annos_by_ts.setdefault(ts, []).append(
                {
                    "uid": uid,
                    "inst_id": global_track_map[uid],
                    "name": AV2_RAW_TO_10CLS[cat_raw],
                    "pos_av2": pos_av2,
                    "pos_city": pos_city,
                    "lwh": (float(adf["length_m"][i]), float(adf["width_m"][i]), float(adf["height_m"][i])),
                    "yaw_av2": yaw_av2,
                    "num_pts": npts_i,
                }
            )
            raw_tracks.setdefault(uid, []).append((ts, pos_city))
        for uid, seq in raw_tracks.items():
            seq.sort(key=lambda x: x[0])
            track_city_traj[uid] = (
                np.array([x[0] for x in seq], dtype=np.int64),
                np.stack([x[1] for x in seq], axis=0),
            )

    infos = []
    for f_idx in range(0, len(lidar_files), frame_stride):
        ts_ns = int(lidar_ts_all[f_idx])
        ts_us = int(ts_ns // 1000)  # microseconds (same unit as nuScenes `timestamp`)
        T_city_ego_cur = get_city_SE3_ego(ts_ns)
        # lidar2global maps SparseSense ego-LiDAR frame -> City 3D frame:
        lidar2global = T_city_ego_cur @ T_AV2_FROM_SS
        global2lidar = np.linalg.inv(lidar2global)

        # Historical sweeps (excluding keyframe)
        sweeps = []
        for s_k in range(f_idx - 1, max(-1, f_idx - 1 - max_sweeps), -1):
            T_city_ego_sw = get_city_SE3_ego(int(lidar_ts_all[s_k]))
            # Sweep points loaded by _load_av2_feather_points are in SWEEP's SparseSense frame:
            T_cur_from_sw = global2lidar @ (T_city_ego_sw @ T_AV2_FROM_SS)
            sweeps.append(
                {
                    "data_path": _portable_path(lidar_files[s_k]),
                    "timestamp": int(lidar_ts_all[s_k] // 1000),
                    "sensor2lidar_rotation": T_cur_from_sw[:3, :3].astype(np.float32),
                    "sensor2lidar_translation": T_cur_from_sw[:3, 3].astype(np.float32),
                }
            )

        # 7 Ring Cameras with exact timestamp-compensated `lidar2cam`
        cams = {}
        missing_cam = False
        for cam in RING_CAMERAS:
            c_ts_arr, c_paths = cam_files[cam]
            if len(c_paths) == 0:
                missing_cam = True
                break
            c_i = int(np.argmin(np.abs(c_ts_arr - ts_ns)))
            c_ts = int(c_ts_arr[c_i])
            T_city_cam = get_city_SE3_ego(c_ts) @ ego_SE3_sensor[cam]
            T_cam_from_ss_cur = np.linalg.inv(T_city_cam) @ lidar2global
            H_c, W_c = cam_hw[cam]
            cams[cam] = {
                "data_path": _portable_path(c_paths[c_i]),
                "timestamp": int(c_ts // 1000),
                "lidar2cam": T_cam_from_ss_cur.astype(np.float64),
                "cam_intrinsic": cam_K[cam].astype(np.float64),
                "cam_dist": cam_dist[cam].astype(np.float64),
                "height": H_c,
                "width": W_c,
            }
        if missing_cam:
            continue

        # True-3D Map vectors in current SparseSense frame (+X right, +Y forward, +Z up)
        map_annos: Dict[int, List[np.ndarray]] = {0: [], 1: [], 2: []}
        for cls_id, polys_city in city_map_3d.items():
            for p_city in polys_city:
                # Fast coarse XY bounding box check in city frame (~80m radius)
                if np.min(np.linalg.norm(p_city[:, :2] - lidar2global[:2, 3][None, :], axis=-1)) > 75.0:
                    continue
                p_ss = p_city @ global2lidar[:3, :3].T + global2lidar[:3, 3]
                if cls_id == 0:
                    # Closed pedestrian crossing polygon: keep whole contour if centroid in ROI
                    c_xy = p_ss.mean(axis=0)
                    if abs(c_xy[0]) <= 0.5 * roi_size[0] and abs(c_xy[1]) <= 0.5 * roi_size[1]:
                        map_annos[0].append(p_ss.astype(np.float32))
                else:
                    map_annos[cls_id].extend(_clip_polyline_3d_to_roi(p_ss, roi_size=roi_size))

        # 3D Dynamic Objects + Velocity + Future `fut_ts` Trajectory Deltas
        recs = annos_by_ts.get(ts_ns, [])
        gt_boxes, gt_names, gt_vel, num_pts_list, inst_inds = [], [], [], [], []
        fut_trajs, fut_masks = [], []
        for r in recs:
            px, py, pz = r["pos_av2"]
            L, W, H = r["lwh"]
            # SparseSense box: [-py, +px, +pz, W, L, H, +yaw_av2]
            gt_boxes.append([-py, px, pz, W, L, H, r["yaw_av2"]])
            gt_names.append(r["name"])
            num_pts_list.append(r["num_pts"])
            inst_inds.append(r["inst_id"])

            t_arr, p_city_arr = track_city_traj[r["uid"]]
            cur_k = int(np.searchsorted(t_arr, ts_ns))
            # Estimate instantaneous velocity in current SparseSense XY frame
            if len(t_arr) >= 2:
                k0 = max(0, cur_k - 1)
                k1 = min(len(t_arr) - 1, cur_k + 1)
                dt_s = max((t_arr[k1] - t_arr[k0]) * 1e-9, 1e-3)
                v_city = (p_city_arr[k1] - p_city_arr[k0]) / dt_s
                v_ss = global2lidar[:3, :3] @ v_city
                gt_vel.append([float(v_ss[0]), float(v_ss[1])])
            else:
                gt_vel.append([0.0, 0.0])

            # Future trajectory deltas at step `fut_dt` (e.g. 0.5s x 12 = 6.0s)
            deltas = np.zeros((fut_ts, 2), dtype=np.float32)
            fmask = np.zeros((fut_ts,), dtype=np.float32)
            prev_xy = np.array([-py, px], dtype=np.float64)
            for step_i in range(1, fut_ts + 1):
                target_ns = ts_ns + int(round(step_i * fut_dt * 1e9))
                s_idx = int(np.searchsorted(t_arr, target_ns))
                best_idx = -1
                for cand in (s_idx - 1, s_idx):
                    if 0 <= cand < len(t_arr) and abs(t_arr[cand] - target_ns) <= int(0.18e9):
                        best_idx = cand
                        break
                if best_idx < 0:
                    break
                fut_ss = global2lidar[:3, :3] @ p_city_arr[best_idx] + global2lidar[:3, 3]
                deltas[step_i - 1] = (fut_ss[:2] - prev_xy).astype(np.float32)
                fmask[step_i - 1] = 1.0
                prev_xy = fut_ss[:2]

            fut_trajs.append(deltas)
            fut_masks.append(fmask)

        n_obj = len(gt_boxes)
        infos.append(
            {
                "token": f"{scene_id}_{ts_ns}",
                "scene_token": scene_id,
                "timestamp": ts_us,
                "map_location": city_name,
                "lidar_path": _portable_path(lidar_files[f_idx]),
                "lidar2global": lidar2global.astype(np.float64),
                "sweeps": sweeps,
                "cams": cams,
                "map_annos": map_annos,
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float32).reshape(n_obj, 7),
                "gt_names": np.asarray(gt_names, dtype=object),
                "gt_velocity": np.asarray(gt_vel, dtype=np.float32).reshape(n_obj, 2),
                "num_lidar_pts": np.asarray(num_pts_list, dtype=np.int32),
                "valid_flag": np.asarray(num_pts_list, dtype=np.int32) > 0,
                "instance_inds": np.asarray(inst_inds, dtype=np.int64),
                "fut_ts": fut_ts,
                "gt_agent_fut_trajs": np.asarray(fut_trajs, dtype=np.float32).reshape(n_obj, fut_ts, 2),
                "gt_agent_fut_masks": np.asarray(fut_masks, dtype=np.float32).reshape(n_obj, fut_ts),
                "ego_status": np.zeros(10, dtype=np.float32),
            }
        )
    return infos


def generate_av2_3d_kmeans_anchors(
    infos: List[dict],
    out_dir: Path,
    num_det: int = 900,
    num_map: int = 100,
    num_sample: int = 20,
    fut_mode: int = 6,
    fut_ts: int = 12,
):
    """Generate 3D Detection (`[N_det, 11]`), True-3D Map (`[N_map, 20, 3]`), and Motion (`[10, 6, 12, 2]`) anchors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. 3D Detection Anchors: [X, Y, Z, ln(W), ln(L), ln(H), sin(yaw), cos(yaw), vx, vy, vz]
    all_boxes = [info["gt_boxes"] for info in infos if len(info["gt_boxes"]) > 0]
    if all_boxes:
        boxes = np.concatenate(all_boxes, axis=0)
    else:
        boxes = np.zeros((10, 7), dtype=np.float32)
        boxes[:, 3:6] = [1.9, 4.6, 1.6]

    centers = boxes[:, :3]
    while len(centers) < num_det:
        jitter = rng.normal(0.0, [2.5, 4.0, 0.25], size=centers.shape).astype(np.float32)
        centers = np.concatenate([centers, centers + jitter], axis=0)

    km_det = MiniBatchKMeans(n_clusters=num_det, random_state=42, batch_size=2048, n_init=3)
    km_det.fit(centers)
    det_xyz = km_det.cluster_centers_.astype(np.float32)
    med_w = float(np.log(np.clip(np.median(boxes[:, 3]), 0.4, 5.0)))
    med_l = float(np.log(np.clip(np.median(boxes[:, 4]), 0.4, 12.0)))
    med_h = float(np.log(np.clip(np.median(boxes[:, 5]), 0.5, 4.5)))

    det_anchors = np.zeros((num_det, 11), dtype=np.float32)
    det_anchors[:, :3] = det_xyz
    det_anchors[:, 3:6] = [med_w, med_l, med_h]
    det_anchors[:, 7] = 1.0  # cos(yaw=0) = 1.0
    np.save(out_dir / f"kmeans_av2_det_{num_det}.npy", det_anchors)

    # 2. True-3D Map Anchors (`coords_dim=3`!): shape `(num_map, num_sample, 3)`
    polys_3d = []
    for info in infos:
        for _, vecs in info["map_annos"].items():
            for v in vecs:
                if len(v) >= 2:
                    polys_3d.append(_resample_3d(v, num_sample).reshape(-1))
    if not polys_3d:
        xs = np.linspace(-10.0, 10.0, 10)
        for x0 in xs:
            line = np.column_stack([np.full(num_sample, x0), np.linspace(-25.0, 25.0, num_sample), np.zeros(num_sample)])
            polys_3d.append(line.astype(np.float32).reshape(-1))
    poly_mat = np.stack(polys_3d, axis=0)
    while len(poly_mat) < num_map:
        noise = rng.normal(0.0, 0.8, size=poly_mat.shape).astype(np.float32)
        poly_mat = np.concatenate([poly_mat, poly_mat + noise], axis=0)

    km_map = MiniBatchKMeans(n_clusters=num_map, random_state=42, batch_size=1024, n_init=3)
    km_map.fit(poly_mat)
    map_anchors = km_map.cluster_centers_.reshape(num_map, num_sample, 3).astype(np.float32)
    np.save(out_dir / f"kmeans_av2_map3d_{num_map}.npy", map_anchors)

    # 3. Per-Class Multi-Modal Motion Anchors: `(10, fut_mode, fut_ts, 2)` in local agent frame
    motion_anchors = np.zeros((len(AV2_10_CLASSES), fut_mode, fut_ts, 2), dtype=np.float32)
    base_speeds = [8.0, 7.0, 6.5, 7.0, 6.0, 1.3, 4.2, 7.5, 0.0, 0.0]
    fan_angles = np.linspace(-0.38, 0.38, fut_mode)
    t_steps = np.arange(1, fut_ts + 1, dtype=np.float32) * 0.5
    for c_i, spd in enumerate(base_speeds):
        for m_i, ang in enumerate(fan_angles):
            # In SparseSense local agent frame (+Y forward along heading yaw=0, +X right)
            s_dist = spd * t_steps
            motion_anchors[c_i, m_i, :, 0] = s_dist * np.sin(ang) * (t_steps / max(t_steps[-1], 1.0)) * 0.5
            motion_anchors[c_i, m_i, :, 1] = s_dist * np.cos(ang)
    np.save(out_dir / f"kmeans_av2_motion_{fut_mode}.npy", motion_anchors)

    return {
        "det": out_dir / f"kmeans_av2_det_{num_det}.npy",
        "map3d": out_dir / f"kmeans_av2_map3d_{num_map}.npy",
        "motion": out_dir / f"kmeans_av2_motion_{fut_mode}.npy",
    }


def _convert_scene_worker(task: Tuple[int, Path, Path, int]) -> List[dict]:
    s_idx, sc_dir, av2_root, stride = task
    return convert_single_scenario(
        sc_dir,
        frame_stride=stride,
        av2_root=av2_root,
        scene_idx=s_idx,
    )


def main():
    parser = argparse.ArgumentParser(description="Convert Argoverse 2 Sensor dataset to SparseSense True-3D format.")
    parser.add_argument("--av2-root", type=str, required=True, help="Root directory containing train/ and/or val/")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for .pkl and kmeans/")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--frame-stride", type=int, default=2, help="1=10Hz full, 2=5Hz standard fast training")
    parser.add_argument("--max-scenes", type=int, default=-1, help="Optional scene cap for mini debugging")
    parser.add_argument("--num-det-anchors", type=int, default=900)
    parser.add_argument("--num-map-anchors", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    av2_root = Path(args.av2_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_or_fallback_infos = []
    for split in args.splits:
        sp_dir = av2_root / split
        if not sp_dir.exists():
            print(f"[Skip] Split directory not found: {sp_dir}")
            continue
        scenes = sorted([p for p in sp_dir.iterdir() if p.is_dir() and (p / "city_SE3_egovehicle.feather").exists()])
        if args.max_scenes > 0:
            scenes = scenes[: args.max_scenes]
        n_workers = max(1, min(int(args.workers), len(scenes))) if scenes else 1
        print(f"[{split}] Converting {len(scenes)} scenarios (stride={args.frame_stride}, workers={n_workers})...", flush=True)

        all_infos = []
        tasks = [(idx, sc, av2_root, args.frame_stride) for idx, sc in enumerate(scenes)]
        if n_workers == 1 or len(tasks) <= 2:
            for idx, t in enumerate(tasks):
                all_infos.extend(_convert_scene_worker(t))
                if (idx + 1) % 10 == 0 or idx == len(tasks) - 1:
                    print(f"  [{split}] {idx + 1}/{len(tasks)} scenes -> {len(all_infos)} frames", flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                for idx, sc_infos in enumerate(pool.map(_convert_scene_worker, tasks, chunksize=2)):
                    all_infos.extend(sc_infos)
                    if (idx + 1) % 20 == 0 or idx == len(tasks) - 1:
                        print(f"  [{split}] {idx + 1}/{len(tasks)} scenes -> {len(all_infos)} frames", flush=True)

        pkl_path = out_dir / f"av2_infos_{split}.pkl"
        mmengine.dump(
            {"infos": all_infos, "metadata": {"version": f"av2-sensor-{split}", "coords_dim": 3}},
            str(pkl_path),
        )
        print(f"Saved {pkl_path} ({len(all_infos)} frames)")
        if split == "train" or not train_or_fallback_infos:
            train_or_fallback_infos = all_infos

    if train_or_fallback_infos:
        anchor_paths = generate_av2_3d_kmeans_anchors(
            train_or_fallback_infos,
            out_dir / "kmeans",
            num_det=args.num_det_anchors,
            num_map=args.num_map_anchors,
        )
        print("Generated 3D K-Means anchors:", {k: str(v) for k, v in anchor_paths.items()})


if __name__ == "__main__":
    main()
