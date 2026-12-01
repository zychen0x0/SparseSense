# SparseSense nuScenes v1.0-mini Fast End-to-End Debug Config on MMEngine
_base_ = ["./sparsesense_r50_pointpillars_stage2_2x3090.py"]

version = "mini"
nusc_version = "v1.0-mini"
length = {"trainval": 28130, "mini": 323}
num_gpus = 2
batch_size = 2
accumulative_counts = 4
num_iters_per_epoch = int(length[version] // (num_gpus * batch_size))
num_epochs = 4
max_iters = num_iters_per_epoch * num_epochs
checkpoint_epoch_interval = 2
val_interval = num_iters_per_epoch * checkpoint_epoch_interval

anno_root = "data/infos/mini/"

train_dataloader = dict(
    num_workers=2,
    dataset=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_train.pkl",
        sequences_split_num=2,
    ),
)
val_dataloader = dict(
    num_workers=2,
    dataset=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=dict(
            version=nusc_version,
            ann_file=anno_root + "nuscenes_infos_val.pkl",
        ),
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    dataset_cfg=dict(
        version=nusc_version,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=dict(
            version=nusc_version,
            ann_file=anno_root + "nuscenes_infos_val.pkl",
        ),
    )
)
test_evaluator = val_evaluator

warmup_iters = 40
param_scheduler = [
    dict(
        type="LinearLR",
        start_factor=1.0 / 3,
        by_epoch=False,
        begin=0,
        end=warmup_iters,
    ),
    dict(
        type="CosineAnnealingLR",
        eta_min_ratio=1e-3,
        by_epoch=False,
        begin=warmup_iters,
        end=max_iters,
    ),
]

train_cfg = dict(
    type="IterBasedTrainLoop",
    max_iters=max_iters,
    val_interval=val_interval,
)
default_hooks = dict(
    logger=dict(type="LoggerHook", interval=10, log_metric_by_epoch=False),
    checkpoint=dict(
        type="CheckpointHook",
        by_epoch=False,
        interval=val_interval,
        max_keep_ckpts=2,
    ),
)
load_from = None
