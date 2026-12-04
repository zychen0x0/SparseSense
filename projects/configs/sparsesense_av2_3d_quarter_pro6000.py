# SparseSense ablation protocol: 1/4 AV2 train split (city-stratified, whole scenes, seed=0),
# identical model / optimizer / schedule (6 epochs) as full Stage 1, evaluated on the FULL 150-scene val set.
# All DET-x / MAP-x ablation configs inherit from this file so that every ablation shares one budget.

_base_ = ["./sparsesense_av2_3d_stage1_pro6000.py"]

anno_root = "data/infos/av2/"

train_dataloader = dict(
    dataset=dict(
        ann_file=anno_root + "av2_infos_quarter_train.pkl",
    ),
)

# Validate only once at the end on the full val split to save GPU hours
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=6, val_interval=6)
