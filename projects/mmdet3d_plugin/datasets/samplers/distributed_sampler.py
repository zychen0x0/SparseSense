from torch.utils.data import DistributedSampler as _DistributedSampler
from mmengine.dist import get_dist_info
from mmdet3d.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module(force=True)
class SequenceDistributedSampler(_DistributedSampler):
    """Contiguous scene-preserving distributed sampler for temporal streaming eval."""

    def __init__(
        self,
        dataset=None,
        num_replicas=None,
        rank=None,
        shuffle=False,
        seed=0,
        round_up=True,
    ):
        if num_replicas is None or rank is None:
            _rank, _world_size = get_dist_info()
            if num_replicas is None:
                num_replicas = _world_size
            if rank is None:
                rank = _rank
        super().__init__(
            dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle
        )
        self.seed = seed if seed is not None else 0
        self.round_up = round_up
        self._rank_splits = self._compute_splits()
        self.max_rank_len = max((len(s) for s in self._rank_splits), default=0)
        self.num_samples = (
            self.max_rank_len if self.round_up else len(self._rank_splits[self.rank])
        )
        self.total_size = self.num_samples * self.num_replicas

    def _compute_splits(self):
        assert not self.shuffle, "SequenceDistributedSampler must run with shuffle=False."
        if hasattr(self.dataset, "data_infos"):
            infos = self.dataset.data_infos
            timestamps = [x["timestamp"] / 1e6 for x in infos]
            vehicle_idx = [
                x.get("scene_token")
                if x.get("scene_token") is not None
                else (x["lidar_path"].split("/")[-1][:4] if "lidar_path" in x else None)
                for x in infos
            ]
        else:
            base_infos = self.dataset.datasets[0].data_infos
            timestamps = [x["timestamp"] / 1e6 for x in base_infos] * len(self.dataset.datasets)
            vehicle_idx = [
                x.get("scene_token")
                if x.get("scene_token") is not None
                else (x["lidar_path"].split("/")[-1][:4] if "lidar_path" in x else None)
                for x in base_infos
            ] * len(self.dataset.datasets)

        sequence_splits = []
        for i in range(len(timestamps)):
            if i == 0 or (
                abs(timestamps[i] - timestamps[i - 1]) > 4
                or vehicle_idx[i] != vehicle_idx[i - 1]
            ):
                sequence_splits.append([i])
            else:
                sequence_splits[-1].append(i)

        if self.num_replicas <= 1:
            flat = [idx for seq in sequence_splits for idx in seq]
            return [flat]

        total = len(self.dataset)
        target_per_rank = total / float(self.num_replicas)
        rank_splits = [[] for _ in range(self.num_replicas)]
        cur_rank = 0
        for seq in sequence_splits:
            if (
                cur_rank < self.num_replicas - 1
                and len(rank_splits[cur_rank]) >= target_per_rank
            ):
                cur_rank += 1
            rank_splits[cur_rank].extend(seq)
        return rank_splits

    def __iter__(self):
        indices = list(self._rank_splits[self.rank])
        if self.round_up and len(indices) < self.max_rank_len and len(indices) > 0:
            indices.extend([indices[-1]] * (self.max_rank_len - len(indices)))
        return iter(indices)

    def __len__(self):
        return self.num_samples


DATA_SAMPLERS.register_module(
    name="DistributedSampler", module=SequenceDistributedSampler, force=True
)
