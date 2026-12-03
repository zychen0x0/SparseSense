# SparseSense AV2-Mini Fast Sanity & Convergence Config on Argoverse 2 True-3D (`coords_dim=3`)
# Uses 20 stratified multi-city train scenes (~1,570 frames) + 5 val scenes (~390 frames)
# for rapid ~10-minute end-to-end training + validation + checkpoint verification on RTX PRO 6000.

_base_ = ["./sparsesense_av2_3d_stage1_pro6000.py"]

num_epochs = 2
anno_root = "data/infos/av2/"

train_dataloader = dict(
    dataset=dict(
        ann_file=anno_root + "av2_infos_mini_train.pkl",
    ),
)

val_dataloader = dict(
    dataset=dict(
        ann_file=anno_root + "av2_infos_mini_val.pkl",
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=anno_root + "av2_infos_mini_val.pkl",
)
test_evaluator = val_evaluator

param_scheduler = [
    dict(type="LinearLR", start_factor=1.0 / 3.0, by_epoch=False, begin=0, end=80),
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=num_epochs,
        by_epoch=True,
        eta_min=3e-6,
    ),
]
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=num_epochs, val_interval=1)
