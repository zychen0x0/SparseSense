"""Headless 1080p Tri-Panel FSD-Style 3D Reality & Vector Perception Renderer for SparseSense.

Generates 1920x1080 high-definition frames and H.264 MP4 demo videos combining:
  - Left Panel:   6 Surround-View Cameras with 3D Boxes + LiDAR-Grounded Curves + Trajectories HUD
  - Center Panel: Tesla FSD-Style 3D Ego-Chase Perspective View (Camera-RGB-Colorized 10-Sweep
                  LiDAR Reality Surface + Trimesh 3D Ego Car + Glowing 3D Lane/Curb/Crosswalk
                  Ribbons + Translucent 3D Agent Prisms + 6s Multi-Modal Trajectory Ribbons, 2x SSAA)
  - Right Panel:  Orthogonal 2D BEV Academic View (Zero Perspective Distortion for Thesis Figures)

Supports BOTH:
  1. `--use-gt` mode on `nuScenes` / `nuScenes-mini` (zero GPU required, runs purely on CPU);
  2. `--result-path results.pkl` mode for visualizing trained `SparseSense` model predictions.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import imageio_ffmpeg
import mmengine
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners

CLASS_NAMES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

# BGR colors tailored for dark FSD UI & crisp BEV
CLASS_COLOR_BGR = {
    0: (255, 195, 45),   # car: electric sky-blue
    1: (45, 175, 255),   # truck: warm amber
    2: (60, 140, 255),   # construction_vehicle: deep orange
    3: (50, 210, 255),   # bus: gold
    4: (80, 160, 240),   # trailer: bronze
    5: (155, 165, 180),  # barrier: steel grey
    6: (245, 115, 215),  # motorcycle: magenta-violet
    7: (230, 130, 190),  # bicycle: lavender
    8: (135, 245, 110),  # pedestrian: bright emerald
    9: (45, 115, 255),   # traffic_cone: safety orange
}

MAP_COLOR_BGR = {
    0: (90, 220, 255),   # ped_crossing: warm gold-white
    1: (255, 235, 120),  # divider: glowing ice-cyan
    2: (95, 105, 255),   # boundary: vibrant coral-red
}


def get_lidar2img(cam_info: dict) -> np.ndarray:
    lidar2cam_r = np.linalg.inv(cam_info["sensor2lidar_rotation"])
    lidar2cam_t = cam_info["sensor2lidar_translation"] @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4, dtype=np.float64)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t
    intrinsic = cam_info["cam_intrinsic"]
    viewpad = np.eye(4, dtype=np.float64)
    viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
    return (viewpad @ lidar2cam_rt.T).astype(np.float64)


def load_multisweep_colorized_lidar(
    info: dict, cam_imgs: Dict[str, np.ndarray], cam_l2i: Dict[str, np.ndarray], max_sweeps: int = 9
) -> Tuple[np.ndarray, np.ndarray]:
    """Load 10-sweep LiDAR point cloud and back-project 6 surround camera RGB onto every 3D point."""
    pts = np.fromfile(info["lidar_path"], dtype=np.float32).reshape(-1, 5).copy()
    pts[:, 4] = 0.0
    ego_mask = ~((np.abs(pts[:, 0]) < 1.15) & (np.abs(pts[:, 1]) < 2.15))
    chunks = [pts[ego_mask]]
    ts = info["timestamp"] / 1e6
    for sw in info.get("sweeps", [])[:max_sweeps]:
        if not os.path.exists(sw["data_path"]):
            continue
        sp = np.fromfile(sw["data_path"], dtype=np.float32).reshape(-1, 5).copy()
        sm = ~((np.abs(sp[:, 0]) < 1.15) & (np.abs(sp[:, 1]) < 2.15))
        sp = sp[sm]
        sp[:, :3] = sp[:, :3] @ sw["sensor2lidar_rotation"].T + sw["sensor2lidar_translation"]
        sp[:, 4] = ts - sw["timestamp"] / 1e6
        chunks.append(sp)

    merged = np.concatenate(chunks, axis=0)
    in_roi = (
        (merged[:, 0] >= -28.0)
        & (merged[:, 0] <= 28.0)
        & (merged[:, 1] >= -14.0)
        & (merged[:, 1] <= 56.0)
        & (merged[:, 2] >= -3.5)
        & (merged[:, 2] <= 4.5)
    )
    merged = merged[in_roi]
    # Subsample gently if >95k points to keep CPU rendering fast (~0.25s/frame) while dense on ground
    if len(merged) > 95000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(merged), 95000, replace=False)
        merged = merged[idx]

    n_pts = len(merged)
    # Default fallback color from LiDAR intensity (cool slate-blue tint)
    inten = np.clip(merged[:, 3] / 60.0, 0.15, 1.0)
    bgr_accum = np.zeros((n_pts, 3), dtype=np.float32)
    weight_accum = np.zeros((n_pts, 1), dtype=np.float32)

    pts_h = np.hstack([merged[:, :3], np.ones((n_pts, 1), dtype=np.float32)])
    for cam_name, img in cam_imgs.items():
        H, W = img.shape[:2]
        l2i = cam_l2i[cam_name]
        proj = pts_h @ l2i.T
        z = proj[:, 2]
        valid = z > 0.4
        if not np.any(valid):
            continue
        v_idx = np.where(valid)[0]
        u = (proj[v_idx, 0] / z[v_idx]).astype(np.int32)
        v = (proj[v_idx, 1] / z[v_idx]).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        v_idx = v_idx[in_img]
        u, v = u[in_img], v[in_img]
        if len(v_idx) == 0:
            continue
        # Center-weighted blending across overlapping camera frustums
        cx_w = 1.0 - 0.5 * np.abs((u - 0.5 * W) / (0.5 * W))
        sampled_bgr = img[v, u].astype(np.float32)
        bgr_accum[v_idx] += sampled_bgr * cx_w[:, None]
        weight_accum[v_idx, 0] += cx_w

    has_rgb = weight_accum[:, 0] > 1e-3
    colors_bgr = np.zeros((n_pts, 3), dtype=np.uint8)
    if np.any(has_rgb):
        rgb_norm = bgr_accum[has_rgb] / weight_accum[has_rgb]
        # Slight gamma lift so dark road asphalt & markings stay vivid on dark UI
        rgb_lifted = np.clip((rgb_norm / 255.0) ** 0.85 * 245.0, 0, 255)
        colors_bgr[has_rgb] = rgb_lifted.astype(np.uint8)
    if np.any(~has_rgb):
        fb = inten[~has_rgb]
        colors_bgr[~has_rgb] = np.stack([fb * 115, fb * 95, fb * 80], axis=-1).astype(np.uint8)

    return merged, colors_bgr


def build_ground_grid(
    points: np.ndarray,
    x_range: Tuple[float, float] = (-30.0, 30.0),
    y_range: Tuple[float, float] = (-20.0, 58.0),
    res: float = 0.5,
    default_z: float = -1.84,
):
    nx = int(round((x_range[1] - x_range[0]) / res))
    ny = int(round((y_range[1] - y_range[0]) / res))
    m = (
        (points[:, 0] >= x_range[0])
        & (points[:, 0] < x_range[1])
        & (points[:, 1] >= y_range[0])
        & (points[:, 1] < y_range[1])
        & (points[:, 2] >= -3.2)
        & (points[:, 2] <= -0.7)
    )
    gp = points[m]
    grid = np.full((ny, nx), np.nan, dtype=np.float32)
    if len(gp) > 0:
        ix = np.clip(((gp[:, 0] - x_range[0]) / res).astype(np.int32), 0, nx - 1)
        iy = np.clip(((gp[:, 1] - y_range[0]) / res).astype(np.int32), 0, ny - 1)
        flat = iy * nx + ix
        order = np.argsort(gp[:, 2])
        u_cells, first_idx = np.unique(flat[order], return_index=True)
        grid.reshape(-1)[u_cells] = gp[order[first_idx], 2]

    valid = ~np.isnan(grid)
    if valid.any():
        w = valid.astype(np.float32)
        num = gaussian_filter(np.where(valid, grid, 0.0), sigma=2.5)
        den = gaussian_filter(w, sigma=2.5)
        interp = np.where(den > 1e-3, num / np.maximum(den, 1e-3), default_z)
        grid = gaussian_filter(interp, sigma=1.1)
    else:
        grid = np.full((ny, nx), default_z, dtype=np.float32)
    return grid, x_range, y_range, res


def query_z(xy: np.ndarray, grid: np.ndarray, xr, yr, res: float) -> np.ndarray:
    ny, nx = grid.shape
    ix = np.clip(((xy[:, 0] - xr[0]) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - yr[0]) / res).astype(np.int32), 0, ny - 1)
    return grid[iy, ix]


def build_ego_car_trimesh(ground_z: float = -1.84) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]]:
    """Construct a sleek multi-part 3D ego vehicle model using `trimesh` primitives."""
    parts = []
    # Lower sculpted body (width 1.88m along X, length 4.56m along Y, height 0.68m)
    lower = trimesh.creation.box(extents=[1.88, 4.56, 0.66])
    lower.apply_translation([0.0, 0.0, ground_z + 0.30 + 0.33])
    parts.append((np.asarray(lower.vertices), np.asarray(lower.faces), (218, 205, 192)))

    # Streamlined cabin greenhouse (slightly narrower & sloped via vertex tapering)
    cabin = trimesh.creation.box(extents=[1.54, 2.25, 0.54])
    verts = np.asarray(cabin.vertices).copy()
    # Taper top vertices inward for realistic aerodynamic roofline & sloped windshield/rear glass
    top_m = verts[:, 2] > 0
    verts[top_m, 0] *= 0.82
    verts[top_m & (verts[:, 1] > 0), 1] *= 0.72
    verts[top_m & (verts[:, 1] < 0), 1] *= 0.80
    verts += np.array([0.0, -0.15, ground_z + 0.96 + 0.25])
    parts.append((verts, np.asarray(cabin.faces), (95, 82, 72)))

    # Roof sensor pod (LiDAR + surround camera suite)
    pod = trimesh.creation.cylinder(radius=0.22, height=0.14, sections=16)
    pod.apply_translation([0.0, -0.05, ground_z + 1.54])
    parts.append((np.asarray(pod.vertices), np.asarray(pod.faces), (245, 220, 130)))

    # 4 wheels (cylinders oriented along X axis)
    rot_wheel = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
    for wx in (-0.90, 0.90):
        for wy in (-1.38, 1.42):
            wheel = trimesh.creation.cylinder(radius=0.34, height=0.24, sections=14)
            wheel.apply_transform(rot_wheel)
            wheel.apply_translation([wx, wy, ground_z + 0.34])
            parts.append((np.asarray(wheel.vertices), np.asarray(wheel.faces), (48, 50, 56)))

    # Glowing red FSD-style full-width taillight bar
    tail = trimesh.creation.box(extents=[1.62, 0.08, 0.10])
    tail.apply_translation([0.0, -2.27, ground_z + 0.78])
    parts.append((np.asarray(tail.vertices), np.asarray(tail.faces), (75, 70, 255)))

    return parts


class PerspectiveCamera3D:
    """Pinhole chase camera in nuScenes LiDAR frame (+X right, +Y forward, +Z up)."""

    def __init__(
        self,
        width: int,
        height: int,
        cam_pos=(0.0, -8.8, 5.1),
        look_at=(0.0, 13.5, -1.55),
        fov_deg: float = 55.0,
    ):
        self.w = width
        self.h = height
        self.pos = np.asarray(cam_pos, dtype=np.float64)
        target = np.asarray(look_at, dtype=np.float64)
        fwd = target - self.pos
        self.fwd = fwd / np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(self.fwd, world_up)
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.fwd)
        self.fy = 0.5 * height / np.tan(np.deg2rad(fov_deg) * 0.5)
        self.fx = self.fy
        self.cx = 0.5 * width
        self.cy = 0.5 * height

    def world_to_cam(self, pts3d: np.ndarray) -> np.ndarray:
        rel = pts3d - self.pos[None, :]
        x_r = rel @ self.right
        y_u = rel @ self.up
        z_d = rel @ self.fwd
        return np.stack([x_r, y_u, z_d], axis=-1)

    def cam_to_px(self, cam_pts: np.ndarray) -> np.ndarray:
        z = np.maximum(cam_pts[:, 2], 1e-4)
        u = self.cx + self.fx * (cam_pts[:, 0] / z)
        v = self.cy - self.fy * (cam_pts[:, 1] / z)
        return np.stack([u, v], axis=-1)

    def project_clipped_segment(
        self, p0: np.ndarray, p1: np.ndarray, near: float = 0.6
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        c = self.world_to_cam(np.stack([p0, p1], axis=0))
        c0, c1 = c[0], c[1]
        if c0[2] < near and c1[2] < near:
            return None
        if c0[2] < near:
            t = (near - c0[2]) / (c1[2] - c0[2] + 1e-8)
            c0 = c0 + t * (c1 - c0)
        elif c1[2] < near:
            t = (near - c1[2]) / (c0[2] - c1[2] + 1e-8)
            c1 = c1 + t * (c0 - c1)
        uv = self.cam_to_px(np.stack([c0, c1], axis=0))
        return uv[0], uv[1], 0.5 * (c0[2] + c1[2])

    def project_clipped_polygon(
        self, poly3d: np.ndarray, near: float = 0.6
    ) -> Optional[Tuple[np.ndarray, float]]:
        cam_pts = self.world_to_cam(poly3d)
        # Sutherland-Hodgman clip against z >= near
        clipped = []
        n = len(cam_pts)
        for i in range(n):
            cur = cam_pts[i]
            prv = cam_pts[i - 1]
            cur_in = cur[2] >= near
            prv_in = prv[2] >= near
            if cur_in and prv_in:
                clipped.append(cur)
            elif prv_in and not cur_in:
                t = (near - prv[2]) / (cur[2] - prv[2] + 1e-8)
                clipped.append(prv + t * (cur - prv))
            elif not prv_in and cur_in:
                t = (near - prv[2]) / (cur[2] - prv[2] + 1e-8)
                clipped.append(prv + t * (cur - prv))
                clipped.append(cur)
        if len(clipped) < 3:
            return None
        c_arr = np.asarray(clipped, dtype=np.float64)
        uv = self.cam_to_px(c_arr)
        return uv, float(np.mean(c_arr[:, 2]))


def densify_xy(poly: np.ndarray, step: float = 0.35) -> np.ndarray:
    segs = np.diff(poly[:, :2], axis=0)
    lens = np.hypot(segs[:, 0], segs[:, 1])
    out = [poly[0, :2]]
    for i, L in enumerate(lens):
        n = max(1, int(np.ceil(L / step)))
        for k in range(1, n + 1):
            t = k / float(n)
            out.append(poly[i, :2] * (1.0 - t) + poly[i + 1, :2] * t)
    return np.asarray(out, dtype=np.float32)


def make_ribbon_quads_3d(
    xyz: np.ndarray, half_widths: np.ndarray
) -> List[np.ndarray]:
    if len(xyz) < 2:
        return []
    tangents = np.zeros_like(xyz[:, :2])
    tangents[1:-1] = xyz[2:, :2] - xyz[:-2, :2]
    tangents[0] = xyz[1, :2] - xyz[0, :2]
    tangents[-1] = xyz[-1, :2] - xyz[-2, :2]
    norms = np.maximum(np.hypot(tangents[:, 0], tangents[:, 1]), 1e-5)
    normals = np.stack([-tangents[:, 1] / norms, tangents[:, 0] / norms], axis=-1)

    left = np.column_stack([xyz[:, :2] - normals * half_widths[:, None], xyz[:, 2]])
    right = np.column_stack([xyz[:, :2] + normals * half_widths[:, None], xyz[:, 2]])
    quads = []
    for i in range(len(xyz) - 1):
        quads.append(np.stack([left[i], right[i], right[i + 1], left[i + 1]], axis=0))
    return quads


def extract_scene_primitives(info: dict, result: Optional[dict] = None) -> dict:
    """Unified adapter returning boxes, track_ids, map vectors, and multimodal trajectories."""
    if result is not None:
        scores = np.asarray(result["scores_3d"])
        keep = scores >= 0.30
        boxes = np.asarray(result["boxes_3d"])[keep]
        labels = np.asarray(result["labels_3d"])[keep]
        ids = (
            np.asarray(result["instance_ids"])[keep]
            if "instance_ids" in result
            else np.arange(len(boxes))
        )
        map_items = []
        if "vectors" in result:
            for m_i, sc in enumerate(result["scores"]):
                if sc >= 0.30 and len(result["vectors"][m_i]) >= 2:
                    map_items.append(
                        (int(result["labels"][m_i]), np.asarray(result["vectors"][m_i])[:, :2])
                    )
        trajs_list = []
        if "trajs_3d" in result:
            raw_t = np.asarray(result["trajs_3d"])[keep]
            raw_s = np.asarray(result["trajs_score"])[keep]
            for b_i in range(len(boxes)):
                order = np.argsort(raw_s[b_i])[::-1][:3]
                probs = np.exp(raw_s[b_i][order] - raw_s[b_i][order[0]])
                modes = []
                for m_k, p_w in zip(order, probs):
                    xy = np.vstack([boxes[b_i, :2], raw_t[b_i, m_k, :, :2]])
                    modes.append((xy, float(p_w)))
                trajs_list.append(modes)
        else:
            trajs_list = [[] for _ in range(len(boxes))]
        return {"boxes": boxes, "labels": labels, "ids": ids, "map": map_items, "trajs": trajs_list}

    # Ground-truth preview mode on nuScenes / nuScenes-mini
    valid = info["num_lidar_pts"] > 0
    gt_boxes = info["gt_boxes"][valid].copy()
    gt_vel = info["gt_velocity"][valid].copy()
    gt_vel[np.isnan(gt_vel)] = 0.0
    gt_names = info["gt_names"][valid]
    labels = np.array(
        [CLASS_NAMES.index(n) if n in CLASS_NAMES else -1 for n in gt_names], dtype=np.int64
    )
    keep = labels >= 0
    gt_boxes = np.hstack([gt_boxes[keep], gt_vel[keep]])
    labels = labels[keep]
    ids = (
        np.asarray(info["instance_inds"], dtype=np.int64)[valid][keep]
        if "instance_inds" in info
        else np.arange(len(gt_boxes))
    )
    fut_trajs = info.get("gt_agent_fut_trajs", np.zeros((len(valid), 12, 2)))[valid][keep]
    fut_masks = info.get("gt_agent_fut_masks", np.zeros((len(valid), 12)))[valid][keep]

    map_items = []
    for cls_id, vecs in info["map_annos"].items():
        for v in vecs:
            arr = np.asarray(v, dtype=np.float32)
            if len(arr) >= 2:
                map_items.append((int(cls_id), arr[:, :2]))

    trajs_list = []
    for i in range(len(gt_boxes)):
        m = fut_masks[i].astype(bool)
        speed = float(np.hypot(gt_boxes[i, 7], gt_boxes[i, 8]))
        if m.sum() >= 2 and speed > 0.45:
            deltas = fut_trajs[i][m]
            primary = np.vstack([gt_boxes[i, :2], gt_boxes[i, :2] + np.cumsum(deltas, axis=0)])
            modes = [(primary, 1.0)]
            # Synthesize 2 plausible kinematic lateral-fan hypotheses around GT trajectory to preview
            # SparseSense's multi-modal 6s motion ribbon rendering style cleanly
            if len(primary) >= 6 and labels[i] in (0, 1, 2, 3, 6, 7):
                rel = primary - primary[0:1]
                for ang, w_p in ((0.11, 0.42), (-0.11, 0.35)):
                    ca, sa = np.cos(ang), np.sin(ang)
                    rot_m = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
                    t_frac = np.linspace(0.0, 1.0, len(rel))[:, None] ** 1.4
                    branch = primary[0:1] + (rel * (1.0 - t_frac) + (rel @ rot_m.T) * t_frac)
                    modes.append((branch, w_p))
            trajs_list.append(modes)
        else:
            trajs_list.append([])

    return {"boxes": gt_boxes, "labels": labels, "ids": ids, "map": map_items, "trajs": trajs_list}


def render_3d_fsd_reality_panel(
    panel_w: int,
    panel_h: int,
    pts_lidar: np.ndarray,
    pts_bgr: np.ndarray,
    z_grid: np.ndarray,
    xr,
    yr,
    res: float,
    prims: dict,
    ego_parts: list,
) -> np.ndarray:
    """Render Center Main Panel at 2x SSAA for crisp anti-aliased FSD-style 3D perspective."""
    ss = 2
    W, H = panel_w * ss, panel_h * ss
    cam = PerspectiveCamera3D(W, H)

    # 1. Atmospheric Sky & Road Horizon Gradient
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    horizon_pt = cam.project_clipped_segment(
        np.array([-5.0, 120.0, -1.5]), np.array([5.0, 120.0, -1.5])
    )
    v_hor = int(np.clip(horizon_pt[0][1] if horizon_pt is not None else H * 0.28, 80, H // 2))

    # Sky gradient: deep space navy -> slate horizon glow
    ys_sky = np.linspace(0.0, 1.0, v_hor)[:, None]
    sky_col = (
        np.array([22, 16, 12])[None, :] * (1.0 - ys_sky)
        + np.array([52, 38, 28])[None, :] * ys_sky
    ).astype(np.uint8)
    canvas[:v_hor] = sky_col[:, None, :]

    # Ground gradient: horizon mist -> deep obsidian road slate
    ys_gnd = np.linspace(0.0, 1.0, H - v_hor)[:, None]
    gnd_col = (
        np.array([44, 35, 28])[None, :] * (1.0 - ys_gnd ** 0.65)
        + np.array([22, 20, 18])[None, :] * (ys_gnd ** 0.65)
    ).astype(np.uint8)
    canvas[v_hor:] = gnd_col[:, None, :]

    # Subtle 3D metric perspective ground grid (every 5m)
    grid_z = float(np.median(z_grid)) - 0.03
    for gx in range(-25, 26, 5):
        for gy0 in range(-10, 55, 5):
            seg = cam.project_clipped_segment(
                np.array([gx, gy0, grid_z]), np.array([gx, gy0 + 5.0, grid_z])
            )
            if seg is not None:
                u0, u1, dm = seg
                fade = float(np.exp(-dm / 38.0))
                col = tuple(int(26 + 26 * fade) for _ in (0, 1, 2))
                cv2.line(
                    canvas,
                    (int(u0[0]), int(u0[1])),
                    (int(u1[0]), int(u1[1])),
                    (col[0] + 10, col[1] + 6, col[2]),
                    1,
                    cv2.LINE_AA,
                )
    for gy in range(-5, 56, 5):
        for gx0 in range(-25, 25, 5):
            seg = cam.project_clipped_segment(
                np.array([gx0, gy, grid_z]), np.array([gx0 + 5.0, gy, grid_z])
            )
            if seg is not None:
                u0, u1, dm = seg
                fade = float(np.exp(-dm / 38.0))
                v_c = int(26 + 24 * fade)
                cv2.line(
                    canvas,
                    (int(u0[0]), int(u0[1])),
                    (int(u1[0]), int(u1[1])),
                    (v_c + 10, v_c + 6, v_c),
                    1,
                    cv2.LINE_AA,
                )

    # 2. Physical Camera-RGB-Colorized 10-Sweep LiDAR Reality Surface Splatting
    cam_pts = cam.world_to_cam(pts_lidar[:, :3])
    front_m = (cam_pts[:, 2] > 0.8) & (cam_pts[:, 2] < 64.0)
    if np.any(front_m):
        cp_v = cam_pts[front_m]
        bgr_v = pts_bgr[front_m]
        uv = cam.cam_to_px(cp_v)
        u_i = np.round(uv[:, 0]).astype(np.int32)
        v_i = np.round(uv[:, 1]).astype(np.int32)
        inside = (u_i >= 2) & (u_i < W - 2) & (v_i >= v_hor - 40) & (v_i < H - 2)
        u_i, v_i, d_v, bgr_v = u_i[inside], v_i[inside], cp_v[inside, 2], bgr_v[inside]

        # Sort far-to-near so foreground points naturally occlude background points!
        order = np.argsort(d_v)[::-1]
        u_i, v_i, d_v, bgr_v = u_i[order], v_i[order], d_v[order], bgr_v[order]

        # Distance-fog blend toward dark horizon for clean depth cue
        fog = np.clip(np.exp(-d_v / 48.0), 0.25, 1.0)[:, None]
        bgr_fog = (bgr_v.astype(np.float32) * fog + np.array([[36, 30, 24]]) * (1.0 - fog)).astype(
            np.uint8
        )

        # Vectorized multi-radius splat (near points 3x3, mid/far points 2x2)
        near_p = d_v < 22.0
        for dy in (-1, 0):
            for dx in (-1, 0):
                canvas[v_i + dy, u_i + dx] = bgr_fog
        u_n, v_n, c_n = u_i[near_p], v_i[near_p], bgr_fog[near_p]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                canvas[v_n + dy, u_n + dx] = c_n

    # Ego headlight subtle road illumination cone ahead of ego car
    hl_poly_3d = np.array(
        [[-0.75, 2.2, grid_z + 0.02], [0.75, 2.2, grid_z + 0.02], [3.6, 16.0, grid_z + 0.02], [-3.6, 16.0, grid_z + 0.02]]
    )
    hl_proj = cam.project_clipped_polygon(hl_poly_3d)
    if hl_proj is not None:
        hl_mask = np.zeros_like(canvas)
        cv2.fillPoly(hl_mask, [hl_proj[0].astype(np.int32)], (42, 40, 34), cv2.LINE_AA)
        canvas = cv2.add(canvas, cv2.GaussianBlur(hl_mask, (0, 0), sigmaX=18))

    # 3. 3D Ground-Anchored Vector Map Ribbons + Soft Bloom Layer
    glow_layer = np.zeros_like(canvas)
    for cls_id, xy_raw in prims["map"]:
        xy = densify_xy(xy_raw, step=0.40)
        in_view = (np.abs(xy[:, 0]) <= 26.0) & (xy[:, 1] >= -12.0) & (xy[:, 1] <= 55.0)
        if not np.any(in_view):
            continue
        z_base = query_z(xy, z_grid, xr, yr, res)
        col = MAP_COLOR_BGR[cls_id]

        if cls_id == 0:
            # Crosswalk: render crisp 3D translucent polygon outline + interior zebra bars!
            xyz = np.column_stack([xy, z_base + 0.04])
            hw = np.full(len(xyz), 0.12, dtype=np.float32)
            for quad in make_ribbon_quads_3d(xyz, hw):
                pr = cam.project_clipped_polygon(quad)
                if pr is not None:
                    ipts = pr[0].astype(np.int32)
                    cv2.fillConvexPoly(canvas, ipts, col, cv2.LINE_AA)
                    cv2.fillConvexPoly(glow_layer, ipts, col, cv2.LINE_AA)
            # Zebra stripes across bounding box of crosswalk
            if len(xy) >= 4:
                min_xy, max_xy = xy.min(axis=0), xy.max(axis=0)
                span = max_xy - min_xy
                if np.hypot(span[0], span[1]) < 18.0:
                    # Principal axis of crosswalk
                    centered = xy - xy.mean(axis=0)
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    u_long, u_short = vt[0], vt[1]
                    proj_l = centered @ u_long
                    proj_s = centered @ u_short
                    l_min, l_max = float(proj_l.min()), float(proj_l.max())
                    s_half = max(0.35, float(np.percentile(np.abs(proj_s), 90)) * 0.78)
                    mean_c = xy.mean(axis=0)
                    for s_pos in np.arange(l_min + 0.45, l_max - 0.35, 0.90):
                        p_a = mean_c + s_pos * u_long - s_half * u_short
                        p_b = mean_c + s_pos * u_long + s_half * u_short
                        za = float(query_z(p_a[None], z_grid, xr, yr, res)[0]) + 0.04
                        zb = float(query_z(p_b[None], z_grid, xr, yr, res)[0]) + 0.04
                        bar_xyz = np.array([[p_a[0], p_a[1], za], [p_b[0], p_b[1], zb]], dtype=np.float32)
                        for quad in make_ribbon_quads_3d(bar_xyz, np.array([0.18, 0.18], dtype=np.float32)):
                            pr = cam.project_clipped_polygon(quad)
                            if pr is not None:
                                overlay = canvas.copy()
                                cv2.fillConvexPoly(overlay, pr[0].astype(np.int32), (190, 238, 255), cv2.LINE_AA)
                                canvas = cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0)

        elif cls_id == 2:
            # Road curb boundary: 3D vertical curb face (14cm height) + bright coral top ribbon!
            xyz_bot = np.column_stack([xy, z_base])
            xyz_top = np.column_stack([xy, z_base + 0.14])
            for i in range(len(xy) - 1):
                wall = np.stack([xyz_bot[i], xyz_bot[i + 1], xyz_top[i + 1], xyz_top[i]], axis=0)
                pr = cam.project_clipped_polygon(wall)
                if pr is not None:
                    cv2.fillConvexPoly(canvas, pr[0].astype(np.int32), (55, 62, 165), cv2.LINE_AA)
            for quad in make_ribbon_quads_3d(xyz_top, np.full(len(xy), 0.10, dtype=np.float32)):
                pr = cam.project_clipped_polygon(quad)
                if pr is not None:
                    ipts = pr[0].astype(np.int32)
                    cv2.fillConvexPoly(canvas, ipts, col, cv2.LINE_AA)
                    cv2.fillConvexPoly(glow_layer, ipts, col, cv2.LINE_AA)

        else:
            # Lane divider: glowing cyan-white 3D ribbon on road surface
            xyz = np.column_stack([xy, z_base + 0.04])
            for quad in make_ribbon_quads_3d(xyz, np.full(len(xy), 0.11, dtype=np.float32)):
                pr = cam.project_clipped_polygon(quad)
                if pr is not None:
                    ipts = pr[0].astype(np.int32)
                    cv2.fillConvexPoly(canvas, ipts, col, cv2.LINE_AA)
                    cv2.fillConvexPoly(glow_layer, ipts, col, cv2.LINE_AA)

    # Apply soft FSD bloom glow around road vectors
    glow_blur = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=9)
    canvas = cv2.addWeighted(canvas, 1.0, glow_blur, 0.42, 0)

    # 4. Future 6s Multi-Modal Motion Trajectory Ribbons (on ground, under 3D vehicle boxes)
    traj_overlay = canvas.copy()
    for b_idx, modes in enumerate(prims["trajs"]):
        if not modes:
            continue
        cls_id = int(prims["labels"][b_idx])
        base_col = CLASS_COLOR_BGR.get(cls_id, (120, 255, 160))
        # Draw secondary modes first, primary mode last
        for m_rank in range(len(modes) - 1, -1, -1):
            xy_traj, prob_w = modes[m_rank]
            if len(xy_traj) < 2:
                continue
            dense_t = densify_xy(xy_traj, step=0.45)
            zt = query_z(dense_t, z_grid, xr, yr, res) + (0.09 if m_rank == 0 else 0.06)
            xyz_t = np.column_stack([dense_t, zt])
            frac = np.linspace(0.0, 1.0, len(xyz_t), dtype=np.float32)
            hw = (0.34 * (1.0 - 0.55 * frac)) * (1.0 if m_rank == 0 else 0.55)
            quads = make_ribbon_quads_3d(xyz_t, hw)
            t_col = (
                (150, 255, 120) if m_rank == 0 else (235, 175, 95)
            ) if cls_id != 8 else base_col
            for q_i, quad in enumerate(quads):
                pr = cam.project_clipped_polygon(quad)
                if pr is None:
                    continue
                alpha = float(np.clip((0.58 if m_rank == 0 else 0.24) * (1.0 - 0.55 * (q_i / max(len(quads), 1))), 0.08, 0.65))
                tmp = canvas.copy()
                cv2.fillConvexPoly(tmp, pr[0].astype(np.int32), t_col, cv2.LINE_AA)
                canvas = cv2.addWeighted(tmp, alpha, canvas, 1.0 - alpha, 0)

            # Draw crisp centerline + endpoint arrowhead on primary mode
            if m_rank == 0:
                for s_i in range(len(xyz_t) - 1):
                    seg = cam.project_clipped_segment(xyz_t[s_i], xyz_t[s_i + 1])
                    if seg is not None:
                        cv2.line(
                            canvas,
                            (int(seg[0][0]), int(seg[0][1])),
                            (int(seg[1][0]), int(seg[1][1])),
                            (215, 255, 195),
                            3,
                            cv2.LINE_AA,
                        )

    # 5. Depth-Sorted 3D Polygon Painter Queue (Ego Trimesh + Surrounding 3D Agent Prisms)
    # Each renderable item: (depth, kind, payload)
    render_queue = []
    light_dir = np.array([-0.35, -0.45, 0.82], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    # Add Ego Vehicle Trimesh triangles
    for verts, faces, base_bgr in ego_parts:
        for f in faces:
            tri = verts[f]
            n_vec = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n_len = np.linalg.norm(n_vec)
            if n_len < 1e-8:
                continue
            n_vec /= n_len
            # Backface culling on closed convex trimesh components for clean roof/cabin shading
            if float(np.dot(n_vec, cam.pos - tri.mean(axis=0))) <= 0.0:
                continue
            pr = cam.project_clipped_polygon(tri, near=0.5)
            if pr is None:
                continue
            shade = 0.52 + 0.48 * max(0.0, float(np.dot(n_vec, light_dir)))
            shaded_bgr = tuple(int(np.clip(c * shade, 0, 255)) for c in base_bgr)
            render_queue.append((pr[1], "ego_tri", (pr[0], shaded_bgr)))

    # Add Surrounding 3D Dynamic Agents
    boxes = prims["boxes"]
    labels = prims["labels"]
    ids = prims["ids"]
    label_badges = []

    if len(boxes) > 0:
        dist_ego = np.hypot(boxes[:, 0], boxes[:, 1])
        vis_mask = (dist_ego <= 52.0) & (boxes[:, 1] >= -12.0)
        vis_indices = np.where(vis_mask)[0]
        if len(vis_indices) > 0:
            corners_all = box3d_to_corners(boxes[vis_indices])
            # box3d_to_corners vertex order:
            # 0:(-x,-y,-z), 1:(-x,-y,+z), 2:(-x,+y,+z), 3:(-x,+y,-z),
            # 4:(+x,-y,-z), 5:(+x,-y,+z), 6:(+x,+y,+z), 7:(+x,+y,-z)
            # Notice +y is forward (vertices 2,3,6,7 are front bumper face!)
            box_faces = [
                ([0, 3, 7, 4], 0.30, False),  # bottom
                ([0, 1, 5, 4], 0.34, False),  # rear
                ([0, 1, 2, 3], 0.36, False),  # left
                ([4, 5, 6, 7], 0.36, False),  # right
                ([1, 2, 6, 5], 0.44, False),  # roof
                ([3, 2, 6, 7], 0.56, True),   # front face (highlighted!)
            ]
            box_edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for local_k, orig_i in enumerate(vis_indices):
                c8 = corners_all[local_k]
                cls_id = int(labels[orig_i])
                col = CLASS_COLOR_BGR.get(cls_id, (255, 195, 45))
                center_cam = cam.world_to_cam(c8.mean(axis=0, keepdims=True))[0]
                if center_cam[2] < 1.0:
                    continue
                render_queue.append((float(center_cam[2]), "agent_box", (c8, col, box_faces, box_edges)))

                # Prepare floating tracking badge for nearby notable agents
                spd = float(np.hypot(boxes[orig_i, 7], boxes[orig_i, 8])) if boxes.shape[1] >= 9 else 0.0
                if center_cam[2] < 34.0 and cls_id in (0, 1, 2, 3, 6, 7, 8):
                    top_pt = c8[[1, 2, 5, 6]].mean(axis=0) + np.array([0.0, 0.0, 0.35])
                    tc = cam.world_to_cam(top_pt[None])[0]
                    if tc[2] > 1.2:
                        t_uv = cam.cam_to_px(tc[None])[0]
                        cls_short = CLASS_NAMES[cls_id][:4].upper()
                        txt = f"#{int(ids[orig_i]) % 1000} {cls_short}" + (f" {spd:.1f}m/s" if spd > 0.5 else "")
                        label_badges.append((tc[2], t_uv, txt, col))

    # Sort back-to-front (largest depth first)
    render_queue.sort(key=lambda x: x[0], reverse=True)

    for _, kind, payload in render_queue:
        if kind == "ego_tri":
            uv_poly, shaded_bgr = payload
            ipts = uv_poly.astype(np.int32)
            cv2.fillConvexPoly(canvas, ipts, shaded_bgr, cv2.LINE_AA)
            cv2.polylines(canvas, [ipts], True, tuple(max(c - 22, 0) for c in shaded_bgr), 1, cv2.LINE_AA)
        else:
            c8, col, box_faces, box_edges = payload
            # Ground contact shadow
            shadow_3d = c8[[0, 3, 7, 4]].copy()
            pr_sh = cam.project_clipped_polygon(shadow_3d)
            if pr_sh is not None:
                sh_tmp = canvas.copy()
                cv2.fillConvexPoly(sh_tmp, pr_sh[0].astype(np.int32), (10, 10, 12), cv2.LINE_AA)
                canvas = cv2.addWeighted(sh_tmp, 0.35, canvas, 0.65, 0)

            # Sort the 6 faces of this box back-to-front
            f_scored = []
            for f_idx, alpha_f, is_front in box_faces:
                pr_f = cam.project_clipped_polygon(c8[f_idx])
                if pr_f is not None:
                    f_scored.append((pr_f[1], pr_f[0], alpha_f, is_front))
            f_scored.sort(key=lambda x: x[0], reverse=True)

            for _, uv_f, alpha_f, is_front in f_scored:
                tmp = canvas.copy()
                face_col = (
                    tuple(min(255, int(c * 1.15 + 25)) for c in col) if is_front else col
                )
                cv2.fillConvexPoly(tmp, uv_f.astype(np.int32), face_col, cv2.LINE_AA)
                canvas = cv2.addWeighted(tmp, alpha_f * 0.62, canvas, 1.0 - alpha_f * 0.62, 0)

            # Crisp 3D wireframe edges
            edge_col = tuple(min(255, c + 45) for c in col)
            for e0, e1 in box_edges:
                seg = cam.project_clipped_segment(c8[e0], c8[e1])
                if seg is not None:
                    cv2.line(
                        canvas,
                        (int(seg[0][0]), int(seg[0][1])),
                        (int(seg[1][0]), int(seg[1][1])),
                        edge_col,
                        3,
                        cv2.LINE_AA,
                    )
            # Extra bright front-bumper bottom bar to indicate heading unmistakably
            seg_front = cam.project_clipped_segment(c8[3], c8[7])
            if seg_front is not None:
                cv2.line(
                    canvas,
                    (int(seg_front[0][0]), int(seg_front[0][1])),
                    (int(seg_front[1][0]), int(seg_front[1][1])),
                    (245, 255, 255),
                    5,
                    cv2.LINE_AA,
                )

    # Downsample 2x SSAA -> target resolution BEFORE drawing razor-sharp HUD text badges!
    out = cv2.resize(canvas, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # Draw non-overlapping floating agent badges (nearest priority)
    label_badges.sort(key=lambda x: x[0])
    occupied = []
    for _, uv_ss, txt, col in label_badges[:12]:
        bx = int(uv_ss[0] / ss)
        by = int(uv_ss[1] / ss)
        if not (55 <= bx <= panel_w - 95 and 48 <= by <= panel_h - 30):
            continue
        if any(abs(bx - ox) < 78 and abs(by - oy) < 24 for ox, oy in occupied):
            continue
        occupied.append((bx, by))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        x0, y0 = bx - tw // 2 - 6, by - th - 6
        x1, y1 = bx + tw // 2 + 6, by + 4
        sub = out[max(0, y0) : min(panel_h, y1), max(0, x0) : min(panel_w, x1)]
        if sub.size > 0:
            dark = np.full_like(sub, (18, 22, 30))
            out[max(0, y0) : min(panel_h, y1), max(0, x0) : min(panel_w, x1)] = cv2.addWeighted(
                sub, 0.30, dark, 0.70, 0
            )
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
        cv2.putText(out, txt, (x0 + 6, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 248, 255), 1, cv2.LINE_AA)

    # Panel title overlay
    cv2.rectangle(out, (12, 10), (532, 42), (16, 20, 28), -1)
    cv2.rectangle(out, (12, 10), (532, 42), (75, 95, 130), 1)
    cv2.circle(out, (28, 26), 5, (120, 245, 160), -1, cv2.LINE_AA)
    cv2.putText(
        out,
        "3D Ego-Centric Reality & Vector Space (RGB-LiDAR + 3D Curves)",
        (42, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 246, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def render_left_6cam_hud(
    panel_w: int,
    panel_h: int,
    cam_imgs: Dict[str, np.ndarray],
    cam_l2i: Dict[str, np.ndarray],
    z_grid: np.ndarray,
    xr,
    yr,
    res: float,
    prims: dict,
) -> np.ndarray:
    """Render 6 surround-view camera HUD with projected 3D curves, 3D boxes, and 6s trajectories."""
    panel = np.full((panel_h, panel_w, 3), (14, 17, 24), dtype=np.uint8)
    cv2.putText(
        panel,
        "6-Camera Surround 3D Reprojection HUD",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )

    boxes = prims["boxes"]
    labels = prims["labels"]
    keep_b = np.hypot(boxes[:, 0], boxes[:, 1]) <= 48.0 if len(boxes) > 0 else np.array([], dtype=bool)
    boxes_sub = boxes[keep_b] if len(boxes) > 0 else boxes
    labels_sub = labels[keep_b] if len(boxes) > 0 else labels
    corners_sub = box3d_to_corners(boxes_sub) if len(boxes_sub) > 0 else np.zeros((0, 8, 3))
    edges_idx = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

    rendered_cams = {}
    for cam_name, raw in cam_imgs.items():
        img = raw.copy()
        H, W = img.shape[:2]
        l2i = cam_l2i[cam_name]

        # 1) Project 3D ground-anchored map curves
        for cls_id, xy_raw in prims["map"]:
            xy = densify_xy(xy_raw, step=0.45)
            z_m = query_z(xy, z_grid, xr, yr, res) + (0.08 if cls_id == 2 else 0.03)
            pts3 = np.column_stack([xy, z_m])
            col = MAP_COLOR_BGR[cls_id]
            for k in range(len(pts3) - 1):
                h0 = l2i @ np.array([pts3[k, 0], pts3[k, 1], pts3[k, 2], 1.0])
                h1 = l2i @ np.array([pts3[k + 1, 0], pts3[k + 1, 1], pts3[k + 1, 2], 1.0])
                if h0[2] < 0.4 and h1[2] < 0.4:
                    continue
                if h0[2] < 0.4:
                    t = (0.4 - h0[2]) / (h1[2] - h0[2] + 1e-8)
                    h0 = h0 + t * (h1 - h0)
                elif h1[2] < 0.4:
                    t = (0.4 - h1[2]) / (h0[2] - h1[2] + 1e-8)
                    h1 = h1 + t * (h0 - h1)
                uv0 = h0[:2] / h0[2]
                uv1 = h1[:2] / h1[2]
                if (-200 <= uv0[0] <= W + 200 and -200 <= uv0[1] <= H + 200):
                    cv2.line(
                        img,
                        (int(uv0[0]), int(uv0[1])),
                        (int(uv1[0]), int(uv1[1])),
                        col,
                        4,
                        cv2.LINE_AA,
                    )

        # 2) Project primary future trajectories
        for modes in prims["trajs"]:
            if not modes:
                continue
            xy_t = densify_xy(modes[0][0], step=0.5)
            zt = query_z(xy_t, z_grid, xr, yr, res) + 0.08
            pts3 = np.column_stack([xy_t, zt])
            ph = (l2i @ np.hstack([pts3, np.ones((len(pts3), 1))]).T).T
            vis = ph[:, 2] > 0.5
            if vis.sum() >= 2:
                uv = (ph[vis, :2] / ph[vis, 2:3]).astype(np.int32)
                cv2.polylines(img, [uv], False, (140, 255, 130), 5, cv2.LINE_AA)

        # 3) Project 3D bounding boxes
        for b_k, c8 in enumerate(corners_sub):
            ph = (l2i @ np.hstack([c8, np.ones((8, 1))]).T).T
            if np.all(ph[:, 2] > 0.45):
                uv = (ph[:, :2] / ph[:, 2:3]).astype(np.int32)
                if np.any((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)):
                    col = CLASS_COLOR_BGR.get(int(labels_sub[b_k]), (255, 195, 45))
                    for a, b in edges_idx:
                        cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, 3, cv2.LINE_AA)
                    # Highlight front face
                    front_uv = uv[[3, 2, 6, 7]]
                    cv2.polylines(img, [front_uv], True, (240, 255, 255), 3, cv2.LINE_AA)

        rendered_cams[cam_name] = img

    def place_tile(cam_name: str, x: int, y: int, w: int, h: int):
        tile = cv2.resize(rendered_cams[cam_name], (w, h), interpolation=cv2.INTER_AREA)
        label = cam_name.replace("CAM_", "")
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(tile, (6, 6), (tw + 18, 26), (16, 20, 28), -1)
        cv2.putText(tile, label, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 255), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (w - 1, h - 1), (45, 56, 78), 1)
        panel[y : y + h, x : x + w] = tile

    # Exact zero-stretch 16:9 hierarchy:
    # Hero CAM_FRONT (560 x 315), FL/FR (276 x 155), BL/BR (276 x 155), Hero CAM_BACK (560 x 315)
    place_tile("CAM_FRONT", 10, 38, 560, 315)
    place_tile("CAM_FRONT_LEFT", 10, 361, 276, 155)
    place_tile("CAM_FRONT_RIGHT", 294, 361, 276, 155)
    place_tile("CAM_BACK_LEFT", 10, 524, 276, 155)
    place_tile("CAM_BACK_RIGHT", 294, 524, 276, 155)
    place_tile("CAM_BACK", 10, 687, 560, 315)
    return panel


def render_right_2d_bev_panel(
    panel_w: int,
    panel_h: int,
    prims: dict,
    frame_idx: int,
    total_frames: int,
    scene_loc: str,
    mode_label: str,
) -> np.ndarray:
    """Render clean orthogonal 2D BEV comparison window + live scene telemetry card."""
    panel = np.full((panel_h, panel_w, 3), (14, 17, 24), dtype=np.uint8)
    cv2.putText(
        panel,
        "Orthogonal 2D BEV (Zero-Distortion Metric View)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )

    bev_w = panel_w - 24
    bev_h = 816  # Exact 1:1.96 metric aspect for x in [-16, 16], y in [-31.4, 31.4]
    bev = np.full((bev_h, bev_w, 3), (24, 29, 38), dtype=np.uint8)

    x_span, y_span = 32.0, 62.8  # uniform meter-to-pixel scale!
    scale = bev_w / x_span  # pixels per meter

    def xy_to_px(xy: np.ndarray) -> np.ndarray:
        u = np.round(0.5 * bev_w + xy[:, 0] * scale).astype(np.int32)
        v = np.round(0.5 * bev_h - xy[:, 1] * scale).astype(np.int32)
        return np.column_stack([u, v])

    # Concentric metric range rings (10m, 20m, 30m) + crosshairs
    c_uv = (bev_w // 2, bev_h // 2)
    for r_m in (10, 20, 30):
        cv2.circle(bev, c_uv, int(round(r_m * scale)), (42, 50, 64), 1, cv2.LINE_AA)
        cv2.putText(
            bev,
            f"{r_m}m",
            (c_uv[0] + 4, max(14, c_uv[1] - int(round(r_m * scale)) + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (110, 125, 148),
            1,
            cv2.LINE_AA,
        )
    cv2.line(bev, (0, c_uv[1]), (bev_w, c_uv[1]), (38, 45, 58), 1)
    cv2.line(bev, (c_uv[0], 0), (c_uv[0], bev_h), (38, 45, 58), 1)

    # Map vectors
    for cls_id, xy in prims["map"]:
        px = xy_to_px(xy)
        cv2.polylines(bev, [px], False, MAP_COLOR_BGR[cls_id], 2, cv2.LINE_AA)

    # Trajectories
    for modes in prims["trajs"]:
        for m_rank in range(len(modes) - 1, -1, -1):
            px = xy_to_px(modes[m_rank][0])
            tcol = (135, 255, 130) if m_rank == 0 else (180, 140, 85)
            cv2.polylines(bev, [px], False, tcol, 2 if m_rank == 0 else 1, cv2.LINE_AA)

    # 3D boxes in BEV
    boxes = prims["boxes"]
    labels = prims["labels"]
    if len(boxes) > 0:
        in_bev = (np.abs(boxes[:, 0]) <= 16.5) & (np.abs(boxes[:, 1]) <= 32.0)
        b_sub = boxes[in_bev]
        l_sub = labels[in_bev]
        if len(b_sub) > 0:
            c_all = box3d_to_corners(b_sub)[:, [0, 3, 7, 4], :2]
            for k, rect_xy in enumerate(c_all):
                col = CLASS_COLOR_BGR.get(int(l_sub[k]), (255, 195, 45))
                px = xy_to_px(rect_xy)
                tmp = bev.copy()
                cv2.fillConvexPoly(tmp, px, col, cv2.LINE_AA)
                bev = cv2.addWeighted(tmp, 0.32, bev, 0.68, 0)
                cv2.polylines(bev, [px], True, col, 2, cv2.LINE_AA)
                # Heading tick
                f_mid = 0.5 * (rect_xy[1] + rect_xy[2])
                c_mid = rect_xy.mean(axis=0)
                h_px = xy_to_px(np.stack([c_mid, f_mid]))
                cv2.line(bev, tuple(h_px[0]), tuple(h_px[1]), (245, 255, 255), 2, cv2.LINE_AA)

    # Ego vehicle in BEV
    ego_xy = np.array([[-0.94, -2.28], [-0.94, 2.28], [0.94, 2.28], [0.94, -2.28]])
    ego_px = xy_to_px(ego_xy)
    cv2.fillConvexPoly(bev, ego_px, (235, 240, 250), cv2.LINE_AA)
    cv2.polylines(bev, [ego_px], True, (110, 245, 160), 2, cv2.LINE_AA)
    cv2.rectangle(bev, (0, 0), (bev_w - 1, bev_h - 1), (55, 68, 92), 1)
    panel[38 : 38 + bev_h, 12 : 12 + bev_w] = bev

    # Telemetry & Thesis Summary Card at bottom right
    card_y = 38 + bev_h + 10
    card_h = panel_h - card_y - 12
    card = np.full((card_h, bev_w, 3), (20, 25, 34), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (bev_w - 1, card_h - 1), (52, 64, 88), 1)

    n_moving = sum(1 for m in prims["trajs"] if len(m) > 0)
    lines = [
        (f"Scene: {scene_loc}  |  Frame: {frame_idx + 1:02d}/{total_frames:02d}", (238, 244, 255)),
        (f"3D Objects: {len(boxes):2d}  |  Map Curves: {len(prims['map']):2d}  |  6s Pred Agents: {n_moving:2d}", (165, 215, 255)),
        ("Sensors: 6x Surround RGB + 10-Sweep LiDAR Ground Z", (145, 230, 175)),
        (f"Source: {mode_label} (Planning-Free)", (170, 180, 200)),
    ]
    for li, (txt, tcol) in enumerate(lines):
        cv2.putText(
            card,
            txt,
            (12, 26 + li * 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            tcol,
            1,
            cv2.LINE_AA,
        )
    panel[card_y : card_y + card_h, 12 : 12 + bev_w] = card
    return panel


def render_top_header(width: int, height: int) -> np.ndarray:
    hdr = np.full((height, width, 3), (12, 15, 22), dtype=np.uint8)
    cv2.line(hdr, (0, height - 1), (width, height - 1), (48, 60, 86), 1)
    cv2.putText(
        hdr,
        "SparseSense",
        (16, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 215, 95),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        hdr,
        "Multimodal Sparse 3D Detection, Tracking, Online Curve Mapping & Motion Prediction",
        (188, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (215, 225, 242),
        1,
        cv2.LINE_AA,
    )

    legend_items = [
        ("Car", CLASS_COLOR_BGR[0]),
        ("Truck/Bus", CLASS_COLOR_BGR[1]),
        ("Pedestrian", CLASS_COLOR_BGR[8]),
        ("Divider", MAP_COLOR_BGR[1]),
        ("Curb", MAP_COLOR_BGR[2]),
        ("Crosswalk", MAP_COLOR_BGR[0]),
        ("6s Traj", (140, 255, 130)),
    ]
    lx = width - 665
    for name, col in legend_items:
        cv2.circle(hdr, (lx, 26), 6, col, -1, cv2.LINE_AA)
        cv2.putText(hdr, name, (lx + 11, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 232, 245), 1, cv2.LINE_AA)
        lx += 24 + len(name) * 8
    return hdr


def encode_h264_mp4(frames_dir: Path, out_mp4: Path, fps: int = 8):
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.jpg"),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description="SparseSense 1080p FSD-Style 3D Reality Renderer")
    parser.add_argument("--ann-file", default="data/infos/mini/nuscenes_infos_val.pkl")
    parser.add_argument("--result-path", default=None, help="Optional SparseSense prediction .pkl")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=40)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--out-dir", default="vis_sparsesense/fsd_reality_demo")
    parser.add_argument("--video-name", default="sparsesense_fsd_reality_demo_1080p.mp4")
    args = parser.parse_args()

    data = mmengine.load(args.ann_file)
    infos = sorted(data["infos"], key=lambda x: x["timestamp"])
    preds = mmengine.load(args.result_path) if args.result_path else None

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    ego_parts = build_ego_car_trimesh(ground_z=-1.84)
    header = render_top_header(1920, 48)
    end_idx = min(args.end, len(infos))
    total_f = end_idx - args.start
    mode_label = "SparseSense Prediction" if preds is not None else "nuScenes-mini 3D Reality Preview"

    cam_names = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
        "CAM_BACK",
    ]

    for local_f, idx in enumerate(range(args.start, end_idx)):
        info = infos[idx]
        res_item = preds[idx]["img_bbox"] if preds is not None else None

        cam_imgs = {cn: cv2.imread(info["cams"][cn]["data_path"]) for cn in cam_names}
        cam_l2i = {cn: get_lidar2img(info["cams"][cn]) for cn in cam_names}

        pts_lidar, pts_bgr = load_multisweep_colorized_lidar(info, cam_imgs, cam_l2i, max_sweeps=9)
        z_grid, xr, yr, res = build_ground_grid(pts_lidar)
        prims = extract_scene_primitives(info, res_item)

        left_p = render_left_6cam_hud(580, 1032, cam_imgs, cam_l2i, z_grid, xr, yr, res, prims)
        center_p = render_3d_fsd_reality_panel(
            890, 1032, pts_lidar, pts_bgr, z_grid, xr, yr, res, prims, ego_parts
        )
        right_p = render_right_2d_bev_panel(
            450, 1032, prims, local_f, total_f, info.get("map_location", "nuscenes"), mode_label
        )

        body = np.hstack([left_p, center_p, right_p])
        # Subtle vertical dividers between the 3 panels
        cv2.line(body, (580, 0), (580, 1032), (52, 64, 88), 2)
        cv2.line(body, (1470, 0), (1470, 1032), (52, 64, 88), 2)
        frame_1080p = np.vstack([header, body])

        out_jpg = frames_dir / f"frame_{local_f:04d}.jpg"
        cv2.imwrite(str(out_jpg), frame_1080p, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if (local_f + 1) % 10 == 0 or local_f == 0 or local_f == total_f - 1:
            print(f"[{local_f + 1:02d}/{total_f:02d}] Rendered 1080p frame -> {out_jpg}")

    out_mp4 = out_dir / args.video_name
    encode_h264_mp4(frames_dir, out_mp4, fps=args.fps)
    print(f"Encoded 1080p H.264 MP4 video -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
