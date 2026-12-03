import copy
from inspect import signature
import itertools
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data.sampler import Sampler
from mmengine.dist import get_dist_info
from mmdet3d.registry import DATA_SAMPLERS


def sync_random_seed(seed=None, device=None):
    if seed is None:
        seed = int(np.random.randint(2**31))
    assert isinstance(seed, int)
    rank, world_size = get_dist_info()
    if world_size == 1:
        return seed
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)
    dist.broadcast(random_num, src=0)
    return int(random_num.item())


class _EpochHolder:
    def __init__(self):
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)


@DATA_SAMPLERS.register_module(force=True)
class GroupInBatchSampler(Sampler):
    """Infinite sequence-aware batch sampler compatible with MMEngine Runner.build_dataloader."""

    def __init__(
        self,
        dataset=None,
        batch_size=1,
        world_size=None,
        rank=None,
        seed=0,
        skip_prob=0.0,
        sequence_flip_prob=0.0,
        finite_epoch=True,
        sampler=None,
    ):
        if dataset is None and sampler is not None:
            dataset = sampler.dataset
            if seed is None or seed == 0:
                seed = getattr(sampler, "seed", 0) or 0
        assert dataset is not None, "GroupInBatchSampler requires `dataset` or `sampler`."

        _rank, _world_size = get_dist_info()
        if world_size is None:
            world_size = _world_size
        if rank is None:
            rank = _rank

        self.dataset = dataset
        self.sampler = sampler if sampler is not None else _EpochHolder()
        self.batch_size = batch_size
        self.world_size = world_size
        self.rank = rank
        self.seed = sync_random_seed(seed)

        self.size = len(self.dataset)
        assert hasattr(self.dataset, "flag")
        self.flag = self.dataset.flag
        self.group_sizes = np.bincount(self.flag)
        self.groups_num = len(self.group_sizes)
        self.global_batch_size = batch_size * world_size
        assert self.groups_num >= self.global_batch_size

        self.group_idx_to_sample_idxs = {
            group_idx: np.where(self.flag == group_idx)[0].tolist()
            for group_idx in range(self.groups_num)
        }
        self.group_indices_per_global_sample_idx = [
            self._group_indices_per_global_sample_idx(
                self.rank * self.batch_size + local_sample_idx
            )
            for local_sample_idx in range(self.batch_size)
        ]

        self.buffer_per_local_sample = [[] for _ in range(self.batch_size)]
        self.aug_per_local_sample = [None for _ in range(self.batch_size)]
        self.skip_prob = skip_prob
        self.sequence_flip_prob = sequence_flip_prob
        self.finite_epoch = bool(finite_epoch)
        self.epoch = 0
        self._aug_accepts_info = (
            hasattr(self.dataset, "get_augmentation")
            and len(signature(self.dataset.get_augmentation).parameters) >= 1
        )

    def _sample_augmentation(self, sample_idx: int):
        if self._aug_accepts_info and hasattr(self.dataset, "data_infos"):
            return self.dataset.get_augmentation(self.dataset.data_infos[sample_idx])
        return self.dataset.get_augmentation()

    def _infinite_group_indices(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.groups_num, generator=g).tolist()

    def _group_indices_per_global_sample_idx(self, global_sample_idx):
        yield from itertools.islice(
            self._infinite_group_indices(),
            global_sample_idx,
            None,
            self.global_batch_size,
        )

    def _next_batch(self):
        curr_batch = []
        for local_sample_idx in range(self.batch_size):
            skip = (
                np.random.uniform() < self.skip_prob
                and len(self.buffer_per_local_sample[local_sample_idx]) > 1
            )
            if len(self.buffer_per_local_sample[local_sample_idx]) == 0:
                new_group_idx = next(
                    self.group_indices_per_global_sample_idx[local_sample_idx]
                )
                self.buffer_per_local_sample[local_sample_idx] = copy.deepcopy(
                    self.group_idx_to_sample_idxs[new_group_idx]
                )
                if np.random.uniform() < self.sequence_flip_prob:
                    self.buffer_per_local_sample[local_sample_idx] = (
                        self.buffer_per_local_sample[local_sample_idx][::-1]
                    )
                if self.dataset.keep_consistent_seq_aug:
                    first_idx = self.buffer_per_local_sample[local_sample_idx][0]
                    self.aug_per_local_sample[local_sample_idx] = (
                        self._sample_augmentation(first_idx)
                    )

            if skip:
                self.buffer_per_local_sample[local_sample_idx].pop(0)
            chosen_idx = self.buffer_per_local_sample[local_sample_idx].pop(0)
            if not self.dataset.keep_consistent_seq_aug:
                self.aug_per_local_sample[local_sample_idx] = (
                    self._sample_augmentation(chosen_idx)
                )
            curr_batch.append(
                dict(
                    idx=chosen_idx,
                    aug_config=self.aug_per_local_sample[local_sample_idx],
                )
            )
        return curr_batch

    def __iter__(self):
        if self.finite_epoch:
            for _ in range(len(self)):
                yield self._next_batch()
        else:
            while True:
                yield self._next_batch()

    def __len__(self):
        return max(1, self.size // max(1, self.global_batch_size))

    def set_epoch(self, epoch):
        self.epoch = epoch
