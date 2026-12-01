from typing import Any, Dict, List, Optional, Sequence
import mmengine
from mmengine.dist import all_gather_object, get_dist_info, is_main_process
from mmengine.evaluator import BaseMetric
from mmdet3d.registry import DATASETS, METRICS


@METRICS.register_module()
class NuScenesSparseSenseMetric(BaseMetric):
    """MMEngine evaluator preserving contiguous scene streaming order across GPUs."""

    default_prefix: Optional[str] = None

    def __init__(
        self,
        eval_mode: Dict[str, Any],
        dataset_cfg: Optional[Dict[str, Any]] = None,
        work_dir: Optional[str] = None,
        collect_device: str = "cpu",
        prefix: Optional[str] = None,
    ):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.eval_mode = dict(eval_mode)
        self.dataset_cfg = dataset_cfg
        self.work_dir = work_dir
        self._dataset = None

    def _get_dataset(self):
        if self._dataset is None:
            assert self.dataset_cfg is not None, (
                "NuScenesSparseSenseMetric requires `dataset_cfg` or dataset binding."
            )
            cfg = dict(self.dataset_cfg)
            if self.work_dir is not None:
                cfg["work_dir"] = self.work_dir
            self._dataset = DATASETS.build(cfg)
        elif self.work_dir is not None and not getattr(self._dataset, "work_dir", None):
            self._dataset.work_dir = self.work_dir
        return self._dataset

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        metas = data_batch.get("img_metas", [{}] * len(data_samples))
        for i, pred in enumerate(data_samples):
            meta = metas[i] if i < len(metas) else {}
            sample_idx = pred.get("sample_idx", meta.get("sample_idx", None))
            token = pred.get("token", meta.get("token", None))
            img_bbox = pred["img_bbox"] if "img_bbox" in pred else pred
            self.results.append(
                {
                    "sample_idx": sample_idx,
                    "token": token,
                    "img_bbox": img_bbox,
                }
            )

    def evaluate(self, size: int) -> dict:
        _, world_size = get_dist_info()
        if world_size > 1:
            gathered = all_gather_object(self.results)
        else:
            gathered = [self.results]
        self.results.clear()

        if not is_main_process():
            return {}

        flat: List[dict] = []
        for rank_part in gathered:
            if rank_part:
                flat.extend(rank_part)

        if len(flat) > 0 and flat[0].get("sample_idx") is not None:
            by_idx: Dict[int, dict] = {}
            for item in flat:
                idx = int(item["sample_idx"])
                if idx not in by_idx:
                    by_idx[idx] = item
            ordered = [{"img_bbox": by_idx[k]["img_bbox"]} for k in sorted(by_idx.keys())[:size]]
        else:
            ordered = [{"img_bbox": item["img_bbox"]} for item in flat[:size]]

        metrics = self.compute_metrics(ordered)
        if self.prefix:
            metrics = {f"{self.prefix}/{k}": v for k, v in metrics.items()}
        return metrics

    def compute_metrics(self, results: list) -> Dict[str, float]:
        dataset = self._get_dataset()
        if not getattr(dataset, "work_dir", None):
            dataset.work_dir = self.work_dir or "./work_dirs/eval_tmp"
        mmengine.mkdir_or_exist(dataset.work_dir)
        return dataset.evaluate(results, eval_mode=self.eval_mode)
