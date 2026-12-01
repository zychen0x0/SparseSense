# SparseSense nuScenes v1.0-mini Fast End-to-End Debug Config for Dual RTX 3090 (2x24GB)
_base_ = ["./sparsesense_r50_pointpillars_stage2_2x3090.py"]

version = "mini"
nusc_version = "v1.0-mini"
length = {"trainval": 28130, "mini": 323}
num_gpus = 2
batch_size = 2
cumulative_iters = 4
num_iters_per_epoch = int(length[version] // (num_gpus * batch_size))
num_epochs = 4
checkpoint_epoch_interval = 2

anno_root = "data/infos/mini/"

checkpoint_config = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval
)
log_config = dict(
    interval=10,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(type="TensorboardLoggerHook"),
    ],
)

data = dict(
    workers_per_gpu=2,
    train=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_train.pkl",
        sequences_split_num=2,
    ),
    val=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=dict(
            version=nusc_version,
            ann_file=anno_root + "nuscenes_infos_val.pkl",
        ),
    ),
    test=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=dict(
            version=nusc_version,
            ann_file=anno_root + "nuscenes_infos_val.pkl",
        ),
    ),
)

lr_config = dict(
    policy="CosineAnnealing",
    warmup="linear",
    warmup_iters=40,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)
runner = dict(
    type="IterBasedRunner",
    max_iters=num_iters_per_epoch * num_epochs,
)
evaluation = dict(
    interval=num_iters_per_epoch * checkpoint_epoch_interval,
)
load_from = None
