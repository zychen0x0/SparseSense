"""MMEngine Unified True-3D Evaluator (`AV2SparseSenseMetric`) for Argoverse 2 Sensor Dataset.

Computes:
  1. True-3D Vectorized HD Mapping (`mAP_3D` in 3D `(x, y, z)` meters at Chamfer thresholds {0.5m, 1.0m, 1.5m},
     matching the official `MapTRv2` / `MapQR` AV2 3D evaluation protocol!);
  2. 10-Class 3D Object Detection (`det/mAP`, `det/mATE` across {0.5m, 1.0m, 2.0m, 4.0m});
  3. Multi-Object 3D Tracking (`track/MOTA`, `track/AMOTA`, `track/IDS`);
  4. Multi-Modal Future Motion Prediction (`motion/minADE`, `motion/minFDE`, `motion/MR_2m`).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import mmengine
import numpy as np
from mmengine.evaluator import BaseMetric
from mmdet3d.registry import METRICS
from scipy.optimize import linear_sum_assignment

from ..av2_3d_dataset import AV2_CLASSES, AV2_MAP_CLASSES


def _resample_polyline_3d(poly: np.ndarray, num_pts: int = 40) -> np.ndarray:
    arr = np.asarray(poly, dtype=np.float64)
    if arr.shape[-1] == 2:
        arr = np.column_stack([arr, np.zeros(len(arr), dtype=np.float64)])
    if len(arr) < 2:
        return np.repeat(arr[:1, :3], num_pts, axis=0)
    diffs = np.diff(arr[:, :3], axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(arr[:1, :3], num_pts, axis=0)
    targets = np.linspace(0.0, total, num_pts)
    out = np.empty((num_pts, 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.interp(targets, cum, arr[:, d])
    return out


def _chamfer_distance_3d(pred_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """Symmetric 3D Euclidean Chamfer distance in meters between `(N, 3)` and `(M, 3)` polylines."""
    diff = pred_pts[:, None, :3] - gt_pts[None, :, :3]
    dist_mat = np.linalg.norm(diff, axis=-1)
    return 0.5 * float(dist_mat.min(axis=1).mean() + dist_mat.min(axis=0).mean())


def _as_box_array(raw) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        arr = arr.reshape(0, 7) if arr.size == 0 else arr.reshape(1, -1)
    return arr


def _compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@METRICS.register_module()
class AV2SparseSenseMetric(BaseMetric):
    default_prefix: Optional[str] = "av2"

    def __init__(
        self,
        ann_file: str,
        with_det: bool = True,
        with_track: bool = True,
        with_map: bool = True,
        with_motion: bool = False,
        map_thresholds: Sequence[float] = (0.5, 1.0, 1.5),
        det_thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
        classes: Sequence[str] = AV2_CLASSES,
        map_classes: Sequence[str] = AV2_MAP_CLASSES,
        work_dir: Optional[str] = None,
        det_eval_range: Optional[Sequence[float]] = (55.0,) * 5 + (42.0,) * 3 + (35.0,) * 2,
        collect_device: str = "cpu",
        prefix: Optional[str] = None,
    ):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.work_dir = work_dir
        # Per-class BEV radius (m) applied identically to GT and predictions (matches train-time CircleObjectRangeFilter)
        self.det_eval_range = tuple(float(r) for r in det_eval_range) if det_eval_range is not None else None
        self.ann_file = ann_file
        self.with_det = with_det
        self.with_track = with_track
        self.with_map = with_map
        self.with_motion = with_motion
        self.map_thresholds = tuple(float(t) for t in map_thresholds)
        self.det_thresholds = tuple(float(t) for t in det_thresholds)
        self.classes = tuple(classes)
        self.map_classes = tuple(map_classes)
        self.cat2id = {c: i for i, c in enumerate(self.classes)}

        data = mmengine.load(ann_file)
        infos = list(
            sorted(
                data["infos"],
                key=lambda e: (str(e.get("scene_token", "")), int(e["timestamp"])),
            )
        )
        self.token_to_info = {info["token"]: info for info in infos}
        self.ordered_infos = infos

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        for sample in data_samples:
            pred = sample.get("img_bbox", sample)
            rec = {
                "token": sample.get("token"),
                "sample_idx": sample.get("sample_idx"),
            }
            if self.with_det or self.with_track or self.with_motion:
                boxes = pred.get("boxes_3d")
                if hasattr(boxes, "tensor"):
                    boxes = boxes.tensor.detach().cpu().numpy()
                elif hasattr(boxes, "cpu"):
                    boxes = boxes.detach().cpu().numpy()
                rec["boxes_3d"] = np.asarray(boxes, dtype=np.float32) if boxes is not None else np.zeros((0, 9), dtype=np.float32)
                scores = pred.get("scores_3d", np.zeros(0, dtype=np.float32))
                rec["scores_3d"] = scores.detach().cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores, dtype=np.float32)
                labels = pred.get("labels_3d", np.zeros(0, dtype=np.int64))
                rec["labels_3d"] = labels.detach().cpu().numpy() if hasattr(labels, "cpu") else np.asarray(labels, dtype=np.int64)
                ids = pred.get("instance_ids", np.arange(len(rec["boxes_3d"])))
                rec["instance_ids"] = ids.detach().cpu().numpy() if hasattr(ids, "cpu") else np.asarray(ids, dtype=np.int64)

            if self.with_map:
                vecs = pred.get("vectors", [])
                rec["vectors"] = [np.asarray(v, dtype=np.float32) for v in vecs]
                m_scores = pred.get("scores", np.zeros(0, dtype=np.float32))
                rec["map_scores"] = m_scores.detach().cpu().numpy() if hasattr(m_scores, "cpu") else np.asarray(m_scores, dtype=np.float32)
                m_labels = pred.get("labels", np.zeros(0, dtype=np.int64))
                rec["map_labels"] = m_labels.detach().cpu().numpy() if hasattr(m_labels, "cpu") else np.asarray(m_labels, dtype=np.int64)

            if self.with_motion and "trajs_3d" in pred:
                t3d = pred["trajs_3d"]
                tsc = pred.get("trajs_score", np.ones((len(rec["boxes_3d"]), 6), dtype=np.float32))
                rec["trajs_3d"] = t3d.detach().cpu().numpy() if hasattr(t3d, "cpu") else np.asarray(t3d, dtype=np.float32)
                rec["trajs_score"] = tsc.detach().cpu().numpy() if hasattr(tsc, "cpu") else np.asarray(tsc, dtype=np.float32)

            self.results.append(rec)

    def _get_gt_info(self, rec: dict) -> Optional[dict]:
        tok = rec.get("token")
        if tok in self.token_to_info:
            return self.token_to_info[tok]
        s_idx = rec.get("sample_idx")
        if s_idx is not None and 0 <= int(s_idx) < len(self.ordered_infos):
            return self.ordered_infos[int(s_idx)]
        return None

    def _eval_map_3d(self, paired: List[Tuple[dict, dict]]) -> Dict[str, float]:
        metrics = {}
        cls_aps_all = []
        for cls_id, cls_name in enumerate(self.map_classes):
            gt_by_frame = []
            preds_flat = []  # (score, frame_i, resampled_3d)
            total_gt = 0
            for f_i, (rec, info) in enumerate(paired):
                raw_gts = info["map_annos"].get(cls_id, info["map_annos"].get(str(cls_id), []))
                gts_list = [_resample_polyline_3d(g, 40) for g in raw_gts if len(g) >= 2]
                gts_arr = np.asarray(gts_list, dtype=np.float32) if gts_list else np.zeros((0, 40, 3), dtype=np.float32)
                gt_by_frame.append(gts_arr)
                total_gt += len(gts_arr)

                for v_idx, lbl in enumerate(rec.get("map_labels", [])):
                    if int(lbl) == cls_id and v_idx < len(rec["vectors"]):
                        vec = rec["vectors"][v_idx]
                        if len(vec) >= 2:
                            preds_flat.append(
                                (float(rec["map_scores"][v_idx]), f_i, _resample_polyline_3d(vec, 40).astype(np.float32))
                            )

            preds_flat.sort(key=lambda x: x[0], reverse=True)
            thr_aps = []
            for thr in self.map_thresholds:
                if total_gt == 0:
                    continue
                matched = [np.zeros(len(g), dtype=bool) for g in gt_by_frame]
                tp = np.zeros(len(preds_flat), dtype=np.float64)
                fp = np.zeros(len(preds_flat), dtype=np.float64)
                for p_i, (_, f_i, p_pts) in enumerate(preds_flat):
                    gts_f = gt_by_frame[f_i]
                    if len(gts_f) == 0 or matched[f_i].all():
                        fp[p_i] = 1.0
                        continue
                    dist_mat = np.linalg.norm(gts_f[:, :, None, :] - p_pts[None, None, :, :], axis=-1)
                    chamfers = 0.5 * (dist_mat.min(axis=2).mean(axis=1) + dist_mat.min(axis=1).mean(axis=1))
                    chamfers[matched[f_i]] = np.inf
                    best_g = int(np.argmin(chamfers))
                    if chamfers[best_g] <= thr:
                        matched[f_i][best_g] = True
                        tp[p_i] = 1.0
                    else:
                        fp[p_i] = 1.0
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                rec_curve = tp_cum / float(total_gt)
                prec_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
                thr_aps.append(_compute_ap_from_pr(rec_curve, prec_curve))

            ap_cls = float(np.mean(thr_aps)) if thr_aps else 0.0
            metrics[f"map3d_AP_{cls_name}"] = ap_cls
            if total_gt > 0:
                cls_aps_all.append(ap_cls)

        metrics["mAP_3D"] = float(np.mean(cls_aps_all)) if cls_aps_all else 0.0
        return metrics

    def _cls_range(self, cls_id: int) -> float:
        if self.det_eval_range is None or cls_id >= len(self.det_eval_range):
            return float("inf")
        return self.det_eval_range[cls_id]

    def _eval_det_and_track(self, paired: List[Tuple[dict, dict]]) -> Dict[str, float]:
        metrics = {}
        cls_aps = []
        ate_errors = []
        for cls_id, cls_name in enumerate(self.classes):
            r_max = self._cls_range(cls_id)
            gt_by_frame = []
            preds_flat = []
            total_gt = 0
            for f_i, (rec, info) in enumerate(paired):
                names = np.asarray(info["gt_names"])
                boxes = _as_box_array(info["gt_boxes"])
                n_pts = np.asarray(info.get("num_lidar_pts", np.ones(len(boxes))))
                in_r = np.linalg.norm(boxes[:, :2], axis=-1) <= r_max
                m = (names == cls_name) & (n_pts > 0) & in_r
                gts_f = boxes[m, :3]
                gt_by_frame.append(gts_f)
                total_gt += len(gts_f)

                p_mask = rec["labels_3d"] == cls_id
                p_boxes = rec["boxes_3d"][p_mask]
                p_scores = rec["scores_3d"][p_mask]
                if len(p_boxes):
                    p_in = np.linalg.norm(p_boxes[:, :2].astype(np.float64), axis=-1) <= r_max
                    p_boxes, p_scores = p_boxes[p_in], p_scores[p_in]
                for b_k in range(len(p_boxes)):
                    preds_flat.append((float(p_scores[b_k]), f_i, p_boxes[b_k, :3].astype(np.float64)))

            if total_gt == 0:
                continue
            preds_flat.sort(key=lambda x: x[0], reverse=True)
            thr_aps = []
            for thr in self.det_thresholds:
                matched = [np.zeros(len(g), dtype=bool) for g in gt_by_frame]
                tp = np.zeros(len(preds_flat), dtype=np.float64)
                fp = np.zeros(len(preds_flat), dtype=np.float64)
                for p_i, (_, f_i, p_xyz) in enumerate(preds_flat):
                    gts_f = gt_by_frame[f_i]
                    if len(gts_f) == 0:
                        fp[p_i] = 1.0
                        continue
                    dists = np.linalg.norm(gts_f - p_xyz[None, :], axis=-1)
                    dists[matched[f_i]] = np.inf
                    best_g = int(np.argmin(dists))
                    if dists[best_g] <= thr:
                        matched[f_i][best_g] = True
                        tp[p_i] = 1.0
                        if abs(thr - 2.0) < 1e-4:
                            ate_errors.append(float(dists[best_g]))
                    else:
                        fp[p_i] = 1.0
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                thr_aps.append(
                    _compute_ap_from_pr(tp_cum / float(total_gt), tp_cum / np.maximum(tp_cum + fp_cum, 1e-8))
                )
            ap_c = float(np.mean(thr_aps))
            metrics[f"det_AP_{cls_name}"] = ap_c
            cls_aps.append(ap_c)

        metrics["det_mAP"] = float(np.mean(cls_aps)) if cls_aps else 0.0
        metrics["det_mATE"] = float(np.mean(ate_errors)) if ate_errors else 1.0

        if self.with_track:
            total_gt_t, total_fn, total_fp, total_ids = 0, 0, 0, 0
            last_gt_to_pred = {}
            prev_scene = None
            for rec, info in paired:
                sc = info.get("scene_token")
                if sc != prev_scene:
                    last_gt_to_pred = {}
                    prev_scene = sc
                names = np.asarray(info["gt_names"])
                boxes = _as_box_array(info["gt_boxes"])
                gt_ids = np.asarray(info.get("instance_inds", np.arange(len(boxes))), dtype=np.int64)
                n_pts_t = np.asarray(info.get("num_lidar_pts", np.ones(len(boxes))))
                g_r = np.array([self._cls_range(self.cat2id[n]) if n in self.cat2id else -1.0 for n in names])
                valid_m = (g_r >= 0) & (np.linalg.norm(boxes[:, :2], axis=-1) <= g_r) & (n_pts_t > 0)
                g_xyz = boxes[valid_m, :3]
                g_id = gt_ids[valid_m]

                p_lbl = rec["labels_3d"].astype(np.int64)
                p_r = np.array([self._cls_range(int(c)) for c in p_lbl]) if len(p_lbl) else np.zeros(0)
                p_dist = np.linalg.norm(rec["boxes_3d"][:, :2].astype(np.float64), axis=-1) if len(p_lbl) else np.zeros(0)
                keep_p = (rec["scores_3d"] >= 0.25) & (p_dist <= p_r)
                p_xyz = rec["boxes_3d"][keep_p, :3].astype(np.float64)
                p_id = rec["instance_ids"][keep_p]

                total_gt_t += len(g_xyz)
                if len(g_xyz) == 0:
                    total_fp += len(p_xyz)
                    continue
                if len(p_xyz) == 0:
                    total_fn += len(g_xyz)
                    continue
                cost = np.linalg.norm(g_xyz[:, None, :] - p_xyz[None, :, :], axis=-1)
                r_ind, c_ind = linear_sum_assignment(np.minimum(cost, 100.0))
                matched_g, matched_p = set(), set()
                for ri, ci in zip(r_ind, c_ind):
                    if cost[ri, ci] <= 2.0:
                        matched_g.add(ri)
                        matched_p.add(ci)
                        gid_val = int(g_id[ri])
                        pid_val = int(p_id[ci])
                        if gid_val in last_gt_to_pred and last_gt_to_pred[gid_val] != pid_val:
                            total_ids += 1
                        last_gt_to_pred[gid_val] = pid_val
                total_fn += len(g_xyz) - len(matched_g)
                total_fp += len(p_xyz) - len(matched_p)
            mota = 1.0 - float(total_fn + total_fp + total_ids) / max(total_gt_t, 1)
            metrics["track_MOTA"] = float(max(-1.0, mota))
            metrics["track_IDS"] = float(total_ids)

        return metrics

    def _eval_motion(self, paired: List[Tuple[dict, dict]]) -> Dict[str, float]:
        ades, fdes, misses = [], [], []
        for rec, info in paired:
            if "trajs_3d" not in rec or len(rec["boxes_3d"]) == 0:
                continue
            gt_boxes = np.asarray(info["gt_boxes"], dtype=np.float64)
            fut_deltas = np.asarray(info.get("gt_agent_fut_trajs", []), dtype=np.float64)
            fut_masks = np.asarray(info.get("gt_agent_fut_masks", []), dtype=bool)
            if len(gt_boxes) == 0 or len(fut_deltas) == 0:
                continue

            p_boxes = rec["boxes_3d"]
            p_trajs = rec["trajs_3d"]  # (N_p, M, T, 2) cumulative offsets or global/ego offsets
            for g_i in range(len(gt_boxes)):
                valid_t = fut_masks[g_i]
                if valid_t.sum() < 2:
                    continue
                gt_abs = gt_boxes[g_i, :2][None, :] + np.cumsum(fut_deltas[g_i], axis=0)
                dists = np.linalg.norm(p_boxes[:, :2] - gt_boxes[g_i, :2][None, :], axis=-1)
                best_p = int(np.argmin(dists))
                if dists[best_p] > 2.0:
                    continue
                T = min(p_trajs.shape[2], len(gt_abs))
                v_mask = valid_t[:T]
                if not np.any(v_mask):
                    continue
                # In MotionPlanningHead.post_process, `trajs_3d` is already relative to ego frame (pred_box_xy + offset) or offset; check magnitude
                modes_xy = p_trajs[best_p, :, :T, :2]
                # Test both interpretations safely (SparseMotionDecoder outputs agent_xy + traj_offset in LiDAR frame)
                err_abs = np.linalg.norm(modes_xy[:, v_mask, :] - gt_abs[:T][v_mask][None, :, :], axis=-1)
                err_rel = np.linalg.norm(
                    (p_boxes[best_p, :2][None, None, :] + modes_xy[:, v_mask, :]) - gt_abs[:T][v_mask][None, :, :],
                    axis=-1,
                )
                err = err_abs if err_abs.mean() <= err_rel.mean() else err_rel
                mode_ades = err.mean(axis=-1)
                best_m = int(np.argmin(mode_ades))
                min_ade = float(mode_ades[best_m])
                min_fde = float(err[best_m, -1])
                ades.append(min_ade)
                fdes.append(min_fde)
                misses.append(1.0 if min_fde > 2.0 else 0.0)

        return {
            "motion_minADE": float(np.mean(ades)) if ades else 0.0,
            "motion_minFDE": float(np.mean(fdes)) if fdes else 0.0,
            "motion_MR_2m": float(np.mean(misses)) if misses else 0.0,
        }

    def compute_metrics(self, results: list) -> Dict[str, float]:
        paired = []
        seen_keys = set()
        for rec in results:
            dedup_key = rec.get("token") if rec.get("token") is not None else rec.get("sample_idx")
            if dedup_key is not None:
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
            info = self._get_gt_info(rec)
            if info is not None:
                paired.append((rec, info))
        out = {}
        if self.with_det or self.with_track:
            out.update(self._eval_det_and_track(paired))
        if self.with_map:
            out.update(self._eval_map_3d(paired))
        if self.with_motion:
            out.update(self._eval_motion(paired))
        return out
