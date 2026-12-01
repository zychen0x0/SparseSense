from torch.utils.data import DataLoader
from mmdet3d.registry import DATASETS
from .collate import sparsesense_collate


def build_dataset(cfg, default_args=None):
    return DATASETS.build(cfg, default_args=default_args)


def build_dataloader(
    dataset,
    samples_per_gpu=1,
    workers_per_gpu=1,
    shuffle=False,
    dist=False,
    **kwargs,
):
    return DataLoader(
        dataset,
        batch_size=samples_per_gpu,
        num_workers=workers_per_gpu,
        shuffle=shuffle,
        collate_fn=sparsesense_collate,
    )
