"""Render 1080p Tri-Panel FSD-Style True-3D Model-Prediction Demo Videos on Argoverse 2 val.

Runs sequential streaming inference of SparseSense (Stage 1 or Stage 2 checkpoint) on the top
representative 3D validation scenes (Overpass/Bridge, Steep Grade, Complex Intersection) and renders:
  - Left:   7 Ring Cameras with 6-DoF motion-compensated predicted 3D Map & 3D Cuboids + Future Trajs
  - Center: 2x SSAA FSD 3D Ego-Chase Reality Space (RGB-Colorized 64-Beam LiDAR + Predicted True-3D
            `(x, y, z)` Map Ribbons + Predicted 3D Cuboids + Multi-Modal 3D Future Trajectories)
  - Right:  Metric True-3D BEV + Live Predicted Z-Span & Telemetry
"""

import argparse
import glob
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
cv2.setNumThreads(0)
import imageio_ffmpeg
import mmengine
import numpy as np
import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner

import projects.mmdet3d_plugin  # noqa: F401
from tools.visualization.av2_reality_and_proj_render import (
    AV2SceneReader,
    build_ego_car_trimesh,
    compute_map_lidar_z_audit,
    render_7cam_left_panel,
    render_av2_3d_center_panel,
    render_av2_bev_panel,
    save_7cam_diagnostic_sheet,
)

CLS10_TO_BGR = {
    0: (255, 195, 45),   # regular_vehicle (sky-blue)
    1: (45, 175, 255),   # large_vehicle (amber)
    2: (50, 210, 255),   # bus (gold)
    3: (45, 175, 255),   # truck (amber)
    4: (80, 160, 240),   # vehicular_trailer
    5: (135, 245, 110),  # pedestrian (emerald)
    6: (230, 130, 190),  # bicyclist (magenta)
    7: (245, 115, 215),  # motorcyclist (pink)
    8: (45, 115, 255),   # construction_cone (safety orange)
    9: (155, 165, 180),  # bollard (silver)
}


def resolve_checkpoint(pattern: str) -> str:
    if osp.isfile(pattern):
        return pattern
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matched: {pattern}")
    return matches[-1]


def select_representative_scenes(infos: List[dict], val_dir: Path, num_scenes: int = 3) -> List[Tuple[str, str, List[dict]]]:
    """Select DEMO-01 (Overpass/Max dZ), DEMO-02 (Steep Grade + Rich Traffic), DEMO-03 (VRU Intersection)."""
    by_scene: Dict[str, List[dict]] = {}
    for info in infos:
        sc = str(info.get("scene_token", ""))
        if sc and (val_dir / sc / "city_SE3_egovehicle.feather").exists():
            by_scene.setdefault(sc, []).append(info)

    for sc in by_scene:
        by_scene[sc].sort(key=lambda e: int(e["timestamp"]))

    stats = []
    for sc, sc_infos in by_scene.items():
        if len(sc_infos) < 20:
            continue
        mid_slice = sc_infos[len(sc_infos) // 5 : (4 * len(sc_infos)) // 5 : 3]
        z_spans, n_veh, n_vru, n_ped_cross = [], [], [], []
        for inf in mid_slice:
            zs_all = []
            map_a = inf.get("map_annos", {})
            n_ped_cross.append(len(map_a.get(0, map_a.get("0", []))))
            for k_cls in (0, 1, 2, "0", "1", "2"):
                for poly in map_a.get(k_cls, []):
                    arr = np.asarray(poly, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] >= 3 and len(arr) > 0:
                        zs_all.append(arr[:, 2])
            if zs_all:
                zc = np.concatenate(zs_all)
                z_spans.append(float(np.percentile(zc, 98) - np.percentile(zc, 2)))
            names = [str(x) for x in inf.get("gt_names", [])]
            n_veh.append(sum(1 for x in names if x in ("regular_vehicle", "large_vehicle", "bus", "truck")))
            n_vru.append(sum(1 for x in names if x in ("pedestrian", "bicyclist", "motorcyclist")))

        max_dz = float(np.max(z_spans)) if z_spans else 0.0
        med_dz = float(np.median(z_spans)) if z_spans else 0.0
        avg_veh = float(np.mean(n_veh)) if n_veh else 0.0
        avg_vru = float(np.mean(n_vru)) if n_vru else 0.0
        avg_pc = float(np.mean(n_ped_cross)) if n_ped_cross else 0.0
        stats.append({
            "sc": sc,
            "max_dz": max_dz,
            "med_dz": med_dz,
            "avg_veh": avg_veh,
            "avg_vru": avg_vru,
            "avg_pc": avg_pc,
        })

    chosen: List[Tuple[str, str, List[dict]]] = []
    used = set()

    # DEMO-01: Highest 3D elevation span (multi-level bridge / overpass) with active vehicles
    s1 = sorted(stats, key=lambda d: d["max_dz"] * 3.0 + min(d["avg_veh"], 20.0) * 0.25, reverse=True)
    if s1:
        sc1 = s1[0]["sc"]
        used.add(sc1)
        chosen.append(("demo01_overpass_3d", sc1, by_scene[sc1]))

    # DEMO-02: Steep sustained road grade + dense moving vehicles
    rem = [d for d in stats if d["sc"] not in used]
    s2 = sorted(rem, key=lambda d: d["med_dz"] * 2.5 + d["avg_veh"] * 0.5, reverse=True)
    if s2 and len(chosen) < num_scenes:
        sc2 = s2[0]["sc"]
        used.add(sc2)
        chosen.append(("demo02_grade_traffic", sc2, by_scene[sc2]))

    # DEMO-03: Complex urban crosswalk + VRU + multi-agent interaction
    rem = [d for d in stats if d["sc"] not in used]
    s3 = sorted(rem, key=lambda d: d["avg_vru"] * 1.8 + d["avg_pc"] * 1.2 + d["avg_veh"] * 0.3, reverse=True)
    if s3 and len(chosen) < num_scenes:
        sc3 = s3[0]["sc"]
        used.add(sc3)
        chosen.append(("demo03_urban_interaction", sc3, by_scene[sc3]))

    return chosen[:num_scenes]


def lift_traj_xy_to_3d(traj_xy: np.ndarray, z_start: float, map_pts_3d: np.ndarray) -> np.ndarray:
    """Attach smooth 3D road elevation to predicted `(T, 2)` trajectory using predicted 3D map vertices."""
    T = len(traj_xy)
    z_out = np.full(T, z_start, dtype=np.float32)
    if len(map_pts_3d) < 4:
        return np.column_stack([traj_xy, z_out]).astype(np.float32)

    d0 = np.sum((map_pts_3d[:, :2] - traj_xy[0:1, :2]) ** 2, axis=-1)
    near0 = map_pts_3d[d0 < 6.0 ** 2]
    z_ref = float(np.median(near0[:, 2])) if len(near0) >= 2 else z_start

    for t in range(1, T):
        dt = np.sum((map_pts_3d[:, :2] - traj_xy[t : t + 1, :2]) ** 2, axis=-1)
        neart = map_pts_3d[dt < 6.0 ** 2]
        if len(neart) >= 2:
            dz = float(np.median(neart[:, 2])) - z_ref
            z_out[t] = 0.45 * z_out[t - 1] + 0.55 * (z_start + np.clip(dz, -4.0, 4.0))
        else:
            z_out[t] = z_out[t - 1]
    return np.column_stack([traj_xy, z_out]).astype(np.float32)


def inject_predictions_into_frame(
    fr: dict,
    pred: dict,
    rd: AV2SceneReader,
    det_thr: float = 0.28,
    map_thr: float = 0.32,
) -> dict:
    """Replace GT boxes/map/trajs in `AV2SceneReader` frame dict with real SparseSense predictions."""
    ts_lidar = fr["ts_lidar"]
    T_city_ego = rd.get_city_SE3_ego(ts_lidar)

    # 1. Predicted True-3D Map Vectors (`coords_dim=3` in render frame: +X right, +Y fwd, +Z up)
    vecs = pred.get("vectors", [])
    m_scores = pred.get("scores", np.zeros(0, dtype=np.float32))
    m_labels = pred.get("labels", np.zeros(0, dtype=np.int64))
    if hasattr(m_scores, "cpu"):
        m_scores = m_scores.detach().cpu().numpy()
    if hasattr(m_labels, "cpu"):
        m_labels = m_labels.detach().cpu().numpy()

    map_3d_render = []
    map_3d_city_local = []
    road_xyz_list = []
    for idx, v in enumerate(vecs):
        if idx >= len(m_scores) or float(m_scores[idx]) < map_thr:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        if arr.shape[1] == 2:
            arr = np.column_stack([arr, np.full(len(arr), -0.34, dtype=np.float32)])
        cls_id = int(m_labels[idx])
        xyz_av2 = np.column_stack([arr[:, 1], -arr[:, 0], arr[:, 2]]).astype(np.float64)
        xyz_city = xyz_av2 @ T_city_ego[:3, :3].T + T_city_ego[:3, 3]
        map_3d_render.append((cls_id, arr[:, :3]))
        map_3d_city_local.append((cls_id, xyz_city, xyz_av2))
        if cls_id in (0, 1):
            road_xyz_list.append(arr[:, :3])

    road_pts_3d = np.concatenate(road_xyz_list, axis=0) if road_xyz_list else np.zeros((0, 3), dtype=np.float32)

    # 2. Predicted 3D Object Cuboids (`[X, Y, Z, W, L, H, yaw, ...]`)
    boxes_raw = pred.get("boxes_3d")
    if hasattr(boxes_raw, "tensor"):
        boxes_raw = boxes_raw.tensor.detach().cpu().numpy()
    elif hasattr(boxes_raw, "cpu"):
        boxes_raw = boxes_raw.detach().cpu().numpy()
    boxes_raw = np.asarray(boxes_raw, dtype=np.float32) if boxes_raw is not None else np.zeros((0, 9), dtype=np.float32)

    scores_3d = pred.get("scores_3d", np.zeros(0, dtype=np.float32))
    labels_3d = pred.get("labels_3d", np.zeros(0, dtype=np.int64))
    if hasattr(scores_3d, "cpu"):
        scores_3d = scores_3d.detach().cpu().numpy()
    if hasattr(labels_3d, "cpu"):
        labels_3d = labels_3d.detach().cpu().numpy()

    keep = scores_3d >= det_thr if len(scores_3d) else np.zeros(0, dtype=bool)
    keep_idx = np.where(keep)[0]

    boxes_render = boxes_raw[keep_idx, :7] if len(keep_idx) else np.zeros((0, 7), dtype=np.float32)
    labels_kept = labels_3d[keep_idx].astype(np.int64) if len(keep_idx) else np.zeros(0, dtype=np.int64)
    colors_kept = [CLS10_TO_BGR.get(int(c), (220, 200, 80)) for c in labels_kept]

    # 3. Predicted Multi-Modal Future Trajectories (`trajs_3d`: `(N, M, T, 2)`)
    trajs_3d_render = []
    has_motion = "trajs_3d" in pred and pred["trajs_3d"] is not None
    if has_motion:
        t3d = pred["trajs_3d"]
        tsc = pred.get("trajs_score", np.ones((len(boxes_raw), 6), dtype=np.float32))
        if hasattr(t3d, "cpu"):
            t3d = t3d.detach().cpu().numpy()
        if hasattr(tsc, "cpu"):
            tsc = tsc.detach().cpu().numpy()

        for bi in keep_idx:
            cls_i = int(labels_3d[bi])
            if cls_i in (8, 9) or bi >= len(t3d):
                trajs_3d_render.append([])
                continue
            bx, by, bz, bw, bl, bh, _ = boxes_raw[bi, :7]
            z_tire = float(bz - 0.5 * bh + 0.08)
            m_order = np.argsort(tsc[bi])[::-1][:3]
            best_xy = t3d[bi, m_order[0], :, :2]
            disp = float(np.linalg.norm(best_xy[-1] - np.array([bx, by], dtype=np.float32)))
            if disp < 1.25:
                trajs_3d_render.append([])
                continue
            modes_list = []
            for rank, m_i in enumerate(m_order):
                prob = float(tsc[bi, m_i])
                if rank > 0 and prob < 0.12:
                    continue
                xy_full = np.vstack([[[bx, by]], t3d[bi, m_i, :, :2]]).astype(np.float32)
                xyz_full = lift_traj_xy_to_3d(xy_full, z_tire, road_pts_3d)
                modes_list.append((xyz_full, prob))
            trajs_3d_render.append(modes_list)
    else:
        trajs_3d_render = [[] for _ in range(len(boxes_render))]

    fr["map_3d_render"] = map_3d_render
    fr["map_3d_city_local"] = map_3d_city_local
    fr["boxes_render"] = boxes_render
    fr["labels"] = labels_kept
    fr["box_colors"] = colors_kept
    fr["trajs_3d_render"] = trajs_3d_render
    return fr


def main():
    parser = argparse.ArgumentParser(description="Render 1080p SparseSense True-3D Prediction Demo Videos")
    parser.add_argument("config", help="Config file path (e.g. sparsesense_av2_3d_stage2_pro6000.py)")
    parser.add_argument("checkpoint", help="Checkpoint path or glob pattern")
    parser.add_argument("--out-dir", default="work_dirs/demo_videos_1080p", help="Output video directory")
    parser.add_argument("--num-scenes", type=int, default=3, help="Number of demo scenes to render")
    parser.add_argument("--fps", type=int, default=8, help="Output MP4 FPS (AV2 val keyframes are 5Hz)")
    parser.add_argument("--det-thr", type=float, default=0.28)
    parser.add_argument("--map-thr", type=float, default=0.32)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_path = resolve_checkpoint(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DemoRender] Using checkpoint: {ckpt_path}")

    cfg = Config.fromfile(args.config)
    val_pkl = cfg.test_dataloader.dataset.ann_file
    data_root = Path(cfg.test_dataloader.dataset.data_root)
    val_dir = data_root / "val"

    raw_data = mmengine.load(val_pkl)
    selected = select_representative_scenes(raw_data["infos"], val_dir, num_scenes=args.num_scenes)
    assert len(selected) > 0, f"No valid scenes found under {val_dir}"

    subset_infos = []
    for tag, sc_id, sc_infos in selected:
        print(f"[DemoRender] Selected {tag}: scene={sc_id} ({len(sc_infos)} frames)")
        subset_infos.extend(sc_infos)

    tmp_ann = out_dir / "_demo_subset_infos.pkl"
    mmengine.dump({"infos": subset_infos, "metadata": raw_data.get("metadata", {})}, str(tmp_ann))

    cfg.launcher = "none"
    cfg.load_from = ckpt_path
    cfg.work_dir = str(out_dir / "_runner_tmp")
    cfg.test_dataloader.dataset.ann_file = str(tmp_ann)
    cfg.test_dataloader.num_workers = 4
    cfg.test_evaluator = dict(
        type="AV2SparseSenseMetric",
        ann_file=str(tmp_ann),
        with_det=True,
        with_track=True,
        with_map=True,
        with_motion=bool(cfg.model.head.task_config.get("with_motion", False)),
        work_dir=cfg.work_dir,
    )

    preds_by_token: Dict[str, dict] = {}
    preds_ordered: List[dict] = []

    class _CollectHook(Hook):
        def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if outputs:
                for s in outputs:
                    p = s.get("img_bbox", s)
                    tok = s.get("token")
                    if tok is not None:
                        preds_by_token[str(tok)] = p
                    preds_ordered.append(p)

    runner = Runner.from_cfg(cfg)
    runner.register_hook(_CollectHook())
    runner.test()

    # Release GPU memory before CPU multi-panel video composition
    del runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ego_parts = build_ego_car_trimesh(ground_z=0.0)
    cursor = 0
    for tag, sc_id, sc_infos in selected:
        rd = AV2SceneReader(val_dir / sc_id)
        mp4_path = out_dir / f"sparsesense_{tag}_{rd.city_name}_{sc_id[:8]}_1080p.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(mp4_path),
            size=(1920, 1080),
            fps=args.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
        )
        writer.send(None)

        total_f = len(sc_infos)
        for k, inf in enumerate(sc_infos):
            tok = str(inf.get("token", ""))
            pred = preds_by_token.get(tok)
            if pred is None and cursor < len(preds_ordered):
                pred = preds_ordered[cursor]
            cursor += 1
            if pred is None:
                continue

            ts_target = int(inf["timestamp"])
            f_idx = int(np.argmin(np.abs(rd.lidar_ts - ts_target)))
            fr = rd.load_frame(f_idx, max_sweeps=5)
            fr = inject_predictions_into_frame(fr, pred, rd, det_thr=args.det_thr, map_thr=args.map_thr)
            zs = compute_map_lidar_z_audit(fr)

            frame_1080 = np.full((1080, 1920, 3), (14, 12, 10), dtype=np.uint8)
            cv2.rectangle(frame_1080, (0, 0), (1920, 38), (22, 18, 15), -1)
            cv2.putText(frame_1080, "SparseSense (Model Pred)", (16, 26), cv2.FONT_HERSHEY_DUPLEX, 0.62, (120, 245, 145), 1, cv2.LINE_AA)
            cv2.putText(
                frame_1080,
                f"Argoverse 2 val ({rd.city_name}) | 7-Cam + 64-Beam LiDAR Online True-3D Mapping (coords_dim=3) + 3D Det/Track + Motion",
                (295, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (225, 220, 212),
                1,
                cv2.LINE_AA,
            )

            left_p = render_7cam_left_panel(560, 1040, fr)
            center_p = render_av2_3d_center_panel(920, 1040, fr, ego_parts)
            right_p = render_av2_bev_panel(440, 1040, fr, rd.scene_id, rd.city_name, k, total_f, zs)

            frame_1080[40:, 0:560] = left_p
            frame_1080[40:, 560:1480] = center_p
            frame_1080[40:, 1480:1920] = right_p

            writer.send(cv2.cvtColor(frame_1080, cv2.COLOR_BGR2RGB))

            if k in (0, total_f // 2, total_f - 1):
                cv2.imwrite(str(out_dir / f"{tag}_frame_{k:03d}.jpg"), frame_1080, [cv2.IMWRITE_JPEG_QUALITY, 93])
            if k == total_f // 2:
                save_7cam_diagnostic_sheet(out_dir / f"{tag}_7cam_proj_diag.jpg", fr, rd.scene_id, rd.city_name, zs)

        writer.close()
        print(f"[DemoRender] Saved 1080p MP4: {mp4_path}")


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork", force=True)
    main()
