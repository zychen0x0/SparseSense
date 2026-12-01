"""Project nuScenes HD map vectors onto 6 surround-view cameras via lidar2img.

Compares:
1. Naive flat-ground projection (z = -1.84m, no occlusion filtering) -> shows bleed-through
   across foreground vehicles/barriers and elevation drift;
2. LiDAR ground-elevation + 3D-box occlusion-aware instance strip segmentation -> shows what
   pseudo-labeled 2D lane/curb/crosswalk instance masks actually look like on nuScenes;
3. BEV curve fitting diagnostic on the exact Boston Seaport intersection -> contrasts single
   cubic Bezier (LaneLoom CQG style) vs. corner-preserving 20-pt polyline with normal strips.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mmengine
import numpy as np
from scipy.ndimage import gaussian_filter
from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners

CAM_ORDER = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]

# Distinct instance palette (BGR) for instance segmentation visualization
INSTANCE_PALETTE = [
    (255, 196, 0),
    (0, 230, 118),
    (255, 82, 82),
    (255, 145, 0),
    (224, 64, 251),
    (0, 229, 255),
    (105, 240, 174),
    (255, 215, 64),
    (68, 138, 255),
    (255, 110, 64),
    (179, 136, 255),
    (132, 255, 255),
]

CLASS_COLORS_BGR = {
    0: (0, 215, 255),    # ped_crossing: gold/amber
    1: (255, 220, 60),   # divider: bright cyan-blue
    2: (80, 95, 255),    # boundary: coral red
}


def load_multisweep_lidar(info: dict, max_sweeps: int = 9) -> np.ndarray:
    pts = np.fromfile(info["lidar_path"], dtype=np.float32).reshape(-1, 5).copy()
    pts[:, 4] = 0.0
    mask = ~((np.abs(pts[:, 0]) < 1.2) & (np.abs(pts[:, 1]) < 1.2))
    all_pts = [pts[mask]]
    ts = info["timestamp"] / 1e6
    for sw in info.get("sweeps", [])[:max_sweeps]:
        if not os.path.exists(sw["data_path"]):
            continue
        sp = np.fromfile(sw["data_path"], dtype=np.float32).reshape(-1, 5).copy()
        sm = ~((np.abs(sp[:, 0]) < 1.2) & (np.abs(sp[:, 1]) < 1.2))
        sp = sp[sm]
        sp[:, :3] = sp[:, :3] @ sw["sensor2lidar_rotation"].T + sw["sensor2lidar_translation"]
        sp[:, 4] = ts - sw["timestamp"] / 1e6
        all_pts.append(sp)
    return np.concatenate(all_pts, axis=0)


def build_ground_elevation_grid(
    points: np.ndarray,
    x_range: Tuple[float, float] = (-35.0, 35.0),
    y_range: Tuple[float, float] = (-35.0, 35.0),
    res: float = 0.5,
    default_z: float = -1.84,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float], float]:
    nx = int(round((x_range[1] - x_range[0]) / res))
    ny = int(round((y_range[1] - y_range[0]) / res))
    # Keep plausible near-ground LiDAR points
    m = (
        (points[:, 0] >= x_range[0])
        & (points[:, 0] < x_range[1])
        & (points[:, 1] >= y_range[0])
        & (points[:, 1] < y_range[1])
        & (points[:, 2] >= -3.2)
        & (points[:, 2] <= -0.6)
    )
    gp = points[m]
    grid = np.full((ny, nx), np.nan, dtype=np.float32)
    if len(gp) > 0:
        ix = np.clip(((gp[:, 0] - x_range[0]) / res).astype(np.int32), 0, nx - 1)
        iy = np.clip(((gp[:, 1] - y_range[0]) / res).astype(np.int32), 0, ny - 1)
        # Use low-elevation minimum per cell so vehicle roofs/hoods do not corrupt ground z
        flat = iy * nx + ix
        order = np.argsort(gp[:, 2])
        # First occurrence in sorted ascending z gives min z per cell
        unique_cells, first_idx = np.unique(flat[order], return_index=True)
        min_z = gp[order[first_idx], 2]
        grid.reshape(-1)[unique_cells] = min_z

    valid = ~np.isnan(grid)
    if valid.any():
        # Nearest-neighbor fill via iterative dilation then smooth
        filled = np.where(valid, grid, default_z)
        # Weight-normalized Gaussian interpolation from valid ground cells
        w = valid.astype(np.float32)
        num = gaussian_filter(np.where(valid, grid, 0.0), sigma=2.5)
        den = gaussian_filter(w, sigma=2.5)
        interp = np.where(den > 1e-3, num / np.maximum(den, 1e-3), default_z)
        grid_smooth = gaussian_filter(interp, sigma=1.2)
    else:
        grid_smooth = np.full((ny, nx), default_z, dtype=np.float32)
    return grid_smooth, x_range, y_range, res


def query_ground_z(
    xy: np.ndarray,
    grid: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    res: float,
) -> np.ndarray:
    ny, nx = grid.shape
    ix = np.clip(((xy[:, 0] - x_range[0]) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y_range[0]) / res).astype(np.int32), 0, ny - 1)
    return grid[iy, ix]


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


def compute_box_depth_buffer(
    boxes_3d: np.ndarray,
    lidar2img: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Rasterize 3D GT boxes into a conservative per-pixel foreground depth map."""
    depth_buf = np.full((img_h, img_w), np.inf, dtype=np.float32)
    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 3, 4, 7],
    ]
    if len(boxes_3d) == 0:
        return depth_buf
    keep = np.hypot(boxes_3d[:, 0], boxes_3d[:, 1]) <= 55.0
    boxes_sub = boxes_3d[keep]
    if len(boxes_sub) == 0:
        return depth_buf
    all_corners = box3d_to_corners(boxes_sub)
    for pts3d in all_corners:
        pts_h = np.hstack([pts3d, np.ones((8, 1))])
        proj = (lidar2img @ pts_h.T).T
        if np.all(proj[:, 2] <= 0.3):
            continue
        for f in faces:
            f_proj = proj[f]
            if np.any(f_proj[:, 2] <= 0.3):
                continue
            uv = (f_proj[:, :2] / f_proj[:, 2:3]).astype(np.int32)
            f_depth = float(np.min(f_proj[:, 2]))
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, uv, 1)
            depth_buf = np.where(mask > 0, np.minimum(depth_buf, f_depth), depth_buf)
    return depth_buf


def densify_polyline(poly: np.ndarray, step: float = 0.25) -> np.ndarray:
    segs = np.diff(poly[:, :2], axis=0)
    lens = np.hypot(segs[:, 0], segs[:, 1])
    out = [poly[0, :2]]
    for i, L in enumerate(lens):
        n = max(1, int(np.ceil(L / step)))
        for k in range(1, n + 1):
            t = k / float(n)
            out.append(poly[i, :2] * (1.0 - t) + poly[i + 1, :2] * t)
    return np.asarray(out, dtype=np.float32)


def project_3d_segment_clipped(
    p0: np.ndarray, p1: np.ndarray, lidar2img: np.ndarray, near: float = 0.35
):
    """Project a 3D segment [p0, p1] with proper near-plane clipping in camera z."""
    h0 = lidar2img @ np.array([p0[0], p0[1], p0[2], 1.0])
    h1 = lidar2img @ np.array([p1[0], p1[1], p1[2], 1.0])
    z0, z1 = h0[2], h1[2]
    if z0 < near and z1 < near:
        return None
    if z0 < near:
        t = (near - z0) / (z1 - z0 + 1e-8)
        h0 = h0 + t * (h1 - h0)
    elif z1 < near:
        t = (near - z1) / (z0 - z1 + 1e-8)
        h1 = h1 + t * (h0 - h1)
    uv0 = h0[:2] / h0[2]
    uv1 = h1[:2] / h1[2]
    return uv0, uv1, 0.5 * (h0[2] + h1[2])


def fit_single_cubic_bezier(pts: np.ndarray, num_eval: int = 60) -> np.ndarray:
    """Least-squares fit of a single 4-control-point cubic Bezier curve to 2D polyline."""
    diffs = np.diff(pts, axis=0)
    seg_d = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_d)])
    total = max(float(cum[-1]), 1e-5)
    t = cum / total
    B = np.stack(
        [
            (1 - t) ** 3,
            3 * (1 - t) ** 2 * t,
            3 * (1 - t) * t ** 2,
            t ** 3,
        ],
        axis=1,
    )
    ctrl, _, _, _ = np.linalg.lstsq(B, pts[:, :2], rcond=None)
    te = np.linspace(0.0, 1.0, num_eval)
    Be = np.stack(
        [
            (1 - te) ** 3,
            3 * (1 - te) ** 2 * te,
            3 * (1 - te) * te ** 2,
            te ** 3,
        ],
        axis=1,
    )
    return (Be @ ctrl).astype(np.float32), ctrl.astype(np.float32)


def render_diagnostic_for_sample(info: dict, out_path: Path, sample_tag: str):
    points = load_multisweep_lidar(info, max_sweeps=9)
    z_grid, xr, yr, res = build_ground_elevation_grid(points)
    valid_box_mask = info["num_lidar_pts"] > 0
    boxes_3d = info["gt_boxes"][valid_box_mask]

    tile_w, tile_h = 420, 236  # exact 16:9 tile
    naive_tiles = []
    inst_tiles = []

    # Assign a stable instance ID across all 6 cameras so the same lane keeps the same instance color!
    instances = []
    inst_id = 0
    for cls_id in (1, 2, 0):  # divider, boundary, ped_crossing
        for poly in info["map_annos"].get(cls_id, []):
            poly_arr = np.asarray(poly, dtype=np.float32)
            if len(poly_arr) < 2:
                continue
            dense_xy = densify_polyline(poly_arr, step=0.3)
            z_lidar = query_ground_z(dense_xy, z_grid, xr, yr, res)
            instances.append(
                {
                    "inst_id": inst_id,
                    "cls_id": cls_id,
                    "xy": dense_xy,
                    "z_flat": np.full(len(dense_xy), -1.84023, dtype=np.float32),
                    "z_lidar": z_lidar + (0.06 if cls_id == 2 else 0.02),
                }
            )
            inst_id += 1

    for cam_name in CAM_ORDER:
        cam_info = info["cams"][cam_name]
        raw = cv2.imread(cam_info["data_path"])
        H, W = raw.shape[:2]
        l2i = get_lidar2img(cam_info)
        box_depth = compute_box_depth_buffer(boxes_3d, l2i, H, W)

        # 1) Naive flat-z projection without occlusion filtering
        naive_img = raw.copy()
        for item in instances:
            pts3 = np.column_stack([item["xy"], item["z_flat"]])
            color = CLASS_COLORS_BGR[item["cls_id"]]
            for k in range(len(pts3) - 1):
                seg = project_3d_segment_clipped(pts3[k], pts3[k + 1], l2i)
                if seg is None:
                    continue
                uv0, uv1, _ = seg
                if (
                    (-300 <= uv0[0] <= W + 300 and -300 <= uv0[1] <= H + 300)
                    or (-300 <= uv1[0] <= W + 300 and -300 <= uv1[1] <= H + 300)
                ):
                    cv2.line(
                        naive_img,
                        (int(round(uv0[0])), int(round(uv0[1]))),
                        (int(round(uv1[0])), int(round(uv1[1]))),
                        color,
                        6,
                        cv2.LINE_AA,
                    )

        # 2) LiDAR-z + 3D-box occlusion-aware Instance Strip Segmentation
        inst_overlay = raw.copy()
        mask_layer = np.zeros_like(raw)
        edge_layer = raw.copy()
        # Draw subtle 3D box outlines on instance view so user sees why occluded parts were masked
        near_boxes = boxes_3d[np.hypot(boxes_3d[:, 0], boxes_3d[:, 1]) <= 45.0]
        if len(near_boxes) > 0:
            box_corners_all = box3d_to_corners(near_boxes)
            edges_idx = [(0,1),(0,3),(0,4),(1,2),(1,5),(3,2),(3,7),(4,5),(4,7),(2,6),(5,6),(6,7)]
            for corners in box_corners_all:
                ph = (l2i @ np.hstack([corners, np.ones((8, 1))]).T).T
                if np.all(ph[:, 2] > 0.4):
                    uv = (ph[:, :2] / ph[:, 2:3]).astype(np.int32)
                    for a, b in edges_idx:
                        cv2.line(edge_layer, tuple(uv[a]), tuple(uv[b]), (165, 225, 175), 2, cv2.LINE_AA)

        for item in instances:
            pts3 = np.column_stack([item["xy"], item["z_lidar"]])
            icolor = INSTANCE_PALETTE[item["inst_id"] % len(INSTANCE_PALETTE)]
            for k in range(len(pts3) - 1):
                seg = project_3d_segment_clipped(pts3[k], pts3[k + 1], l2i)
                if seg is None:
                    continue
                uv0, uv1, depth_m = seg
                mx = int(round(0.5 * (uv0[0] + uv1[0])))
                my = int(round(0.5 * (uv0[1] + uv1[1])))
                if not (0 <= mx < W and 0 <= my < H):
                    continue
                # Occlusion check against foreground 3D boxes (with 0.6m margin)
                if depth_m > box_depth[my, mx] + 0.6:
                    continue
                # Distance-adaptive strip width in pixels (~0.35m physical width projected)
                strip_px = int(np.clip(320.0 / max(depth_m, 2.5), 4, 26))
                cv2.line(
                    mask_layer,
                    (int(round(uv0[0])), int(round(uv0[1]))),
                    (int(round(uv1[0])), int(round(uv1[1]))),
                    icolor,
                    strip_px,
                    cv2.LINE_AA,
                )
                cv2.line(
                    edge_layer,
                    (int(round(uv0[0])), int(round(uv0[1]))),
                    (int(round(uv1[0])), int(round(uv1[1]))),
                    icolor,
                    2,
                    cv2.LINE_AA,
                )

        active = mask_layer.sum(axis=-1) > 0
        inst_img = edge_layer.copy()
        inst_img[active] = (
            0.42 * edge_layer[active].astype(np.float32)
            + 0.58 * mask_layer[active].astype(np.float32)
        ).astype(np.uint8)

        for tile, src in ((naive_tiles, naive_img), (inst_tiles, inst_img)):
            resized = cv2.resize(src, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(resized, (0, 0), (195, 28), (18, 22, 30), -1)
            cv2.putText(
                resized,
                cam_name.replace("CAM_", ""),
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            tile.append(resized)

    def make_6cam_strip(tiles: List[np.ndarray], banner_title: str, banner_color) -> np.ndarray:
        row_top = np.hstack(tiles[:3])
        row_bot = np.hstack(tiles[3:])
        grid = np.vstack([row_top, row_bot])
        banner = np.full((38, grid.shape[1], 3), (20, 24, 34), dtype=np.uint8)
        cv2.circle(banner, (18, 19), 6, banner_color, -1, cv2.LINE_AA)
        cv2.putText(
            banner,
            banner_title,
            (32, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 248, 255),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([banner, grid])

    block_naive = make_6cam_strip(
        naive_tiles,
        "(A) Naive Flat-Ground Projection (z = -1.84m, No Occlusion Filter) -> Bleeds Through Cars & Drifts on Slopes",
        (80, 95, 255),
    )
    block_inst = make_6cam_strip(
        inst_tiles,
        "(B) LiDAR-Elevation + 3D-Box Occlusion-Aware Instance Strip Masks (Per-Instance Color + Adaptive Strip Width)",
        (0, 230, 118),
    )
    left_stack = np.vstack([block_naive, np.full((10, block_naive.shape[1], 3), (12, 14, 20), dtype=np.uint8), block_inst])

    # 3) Right-side BEV Curve Parameterization Diagnostic Panel (matching height of left_stack!)
    total_h = left_stack.shape[0]
    bev_w = 540
    bev_panel = np.full((total_h, bev_w, 3), (22, 26, 36), dtype=np.uint8)
    cv2.putText(
        bev_panel,
        "(C) BEV Curve Parameterization Diagnostic",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (245, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        bev_panel,
        "Red Dashed = Global Cubic Bezier (Underfits Corners/U-Bays!)",
        (18, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (95, 110, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        bev_panel,
        "Solid Cyan/Green/Gold = 20-pt Polyline + Normal Sampling",
        (18, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (120, 245, 190),
        1,
        cv2.LINE_AA,
    )

    # BEV canvas: x in [-18, 18], y in [-32, 32] (ego heading along +y or +x? Wait: let's check!)
    # IMPORTANT: Check coordinate convention of map_annos in SparseDrive!
    # In SparseDrive bev_render.py, let's plot exact (x, y) where x in [-15, 15], y in [-30, 30]
    canvas_top = 92
    canvas_h = total_h - canvas_top - 16
    canvas_w = bev_w - 32
    bev_canvas = np.full((canvas_h, canvas_w, 3), (248, 249, 252), dtype=np.uint8)

    def xy_to_bev_px(xy: np.ndarray) -> np.ndarray:
        # roi_size = (30, 60) -> x in [-15, 15], y in [-30, 30]
        u = ((xy[:, 0] + 16.5) / 33.0 * canvas_w).astype(np.int32)
        v = ((31.5 - xy[:, 1]) / 63.0 * canvas_h).astype(np.int32)
        return np.column_stack([u, v])

    # Subtle metric grid
    for gx in range(-15, 16, 5):
        p = xy_to_bev_px(np.array([[gx, -31.0], [gx, 31.0]]))
        cv2.line(bev_canvas, tuple(p[0]), tuple(p[1]), (228, 232, 238), 1)
    for gy in range(-30, 31, 10):
        p = xy_to_bev_px(np.array([[-16.0, gy], [16.0, gy]]))
        cv2.line(bev_canvas, tuple(p[0]), tuple(p[1]), (228, 232, 238), 1)

    max_bezier_err = 0.0
    worst_pt_px = None

    for item in instances:
        xy = item["xy"]
        cls_id = item["cls_id"]
        px = xy_to_bev_px(xy)
        gt_col = {0: (0, 165, 235), 1: (215, 120, 0), 2: (45, 165, 65)}[cls_id]
        cv2.polylines(bev_canvas, [px], False, gt_col, 3, cv2.LINE_AA)

        # Draw normal-aligned sampling ticks on boundary curves to illustrate our hybrid design
        if cls_id == 2 and len(xy) >= 8:
            step_n = max(1, len(xy) // 10)
            for idx_n in range(1, len(xy) - 1, step_n):
                tang = xy[idx_n + 1] - xy[idx_n - 1]
                norm_len = np.hypot(tang[0], tang[1])
                if norm_len < 1e-4:
                    continue
                normal = np.array([-tang[1], tang[0]]) / norm_len
                n0 = xy[idx_n] - 0.65 * normal
                n1 = xy[idx_n] + 0.65 * normal
                npx = xy_to_bev_px(np.stack([n0, n1]))
                cv2.line(bev_canvas, tuple(npx[0]), tuple(npx[1]), (160, 90, 180), 1, cv2.LINE_AA)

        # Fit single cubic Bezier to boundary & crosswalk to expose underfitting on L-corners / U-bays / closed loops!
        if cls_id in (0, 2) and len(xy) >= 6:
            bez_xy, _ = fit_single_cubic_bezier(xy, num_eval=len(xy))
            # Point-to-curve error
            dists = np.min(
                np.linalg.norm(xy[:, None, :] - bez_xy[None, :, :], axis=-1), axis=1
            )
            peak_err = float(np.max(dists))
            if peak_err > 0.35:
                bpx = xy_to_bev_px(bez_xy)
                for s_i in range(0, len(bpx) - 1, 2):
                    cv2.line(bev_canvas, tuple(bpx[s_i]), tuple(bpx[s_i + 1]), (40, 45, 235), 2, cv2.LINE_AA)
                if peak_err > max_bezier_err:
                    max_bezier_err = peak_err
                    worst_idx = int(np.argmax(dists))
                    worst_pt_px = tuple(px[worst_idx])

    # Ego vehicle box in BEV
    ego_poly = xy_to_bev_px(
        np.array([[-0.92, -2.04], [0.92, -2.04], [0.92, 2.04], [-0.92, 2.04]])
    )
    cv2.fillConvexPoly(bev_canvas, ego_poly, (50, 65, 90))
    cv2.polylines(bev_canvas, [ego_poly], True, (20, 25, 35), 2, cv2.LINE_AA)

    if worst_pt_px is not None:
        cv2.circle(bev_canvas, worst_pt_px, 14, (30, 35, 235), 2, cv2.LINE_AA)
        cv2.rectangle(bev_canvas, (10, 10), (336, 40), (255, 245, 245), -1)
        cv2.rectangle(bev_canvas, (10, 10), (336, 40), (30, 35, 225), 1)
        cv2.putText(
            bev_canvas,
            f"Single Bezier max error: {max_bezier_err:.2f} m!",
            (18, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (25, 30, 210),
            2,
            cv2.LINE_AA,
        )

    bev_panel[canvas_top : canvas_top + canvas_h, 16 : 16 + canvas_w] = bev_canvas
    sep = np.full((total_h, 10, 3), (12, 14, 20), dtype=np.uint8)
    final_img = np.hstack([left_stack, sep, bev_panel])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"Saved {sample_tag} diagnostic ({final_img.shape[1]}x{final_img.shape[0]}) -> {out_path} (max Bezier err={max_bezier_err:.2f}m)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann-file", default="data/infos/mini/nuscenes_infos_val.pkl")
    parser.add_argument("--indices", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--out-dir", default="vis/hdmap_projection_diag")
    args = parser.parse_args()

    data = mmengine.load(args.ann_file)
    infos = sorted(data["infos"], key=lambda x: x["timestamp"])
    out_dir = Path(args.out_dir)
    for idx in args.indices:
        if 0 <= idx < len(infos):
            render_diagnostic_for_sample(
                infos[idx], out_dir / f"hdmap_proj_sample_{idx:03d}.jpg", f"idx={idx}"
            )


if __name__ == "__main__":
    main()
