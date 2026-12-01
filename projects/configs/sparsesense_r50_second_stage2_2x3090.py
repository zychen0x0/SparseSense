# SparseSense Stage 2 (SECOND / SparseVoxelNet LiDAR Encoder) for Dual RTX 3090 (2x24GB)
_base_ = ["./sparsesense_r50_pointpillars_stage2_2x3090.py"]

point_cloud_range = [-57.6, -57.6, -5.0, 57.6, 57.6, 3.0]
embed_dims = 256

model = dict(
    pts_backbone=dict(
        _delete_=True,
        type="LidarSparseVoxelEncoder",
        in_channels=5,
        voxel_size=[0.1125, 0.1125, 0.2],  # 1024 x 1024 x 40 -> 256 x 256 BEV
        point_cloud_range=point_cloud_range,
        sparse_channels=(16, 32, 64, 64),
        stage_channels=(128, 192, 256),
        stage_blocks=(2, 3, 3),
        stage_strides=(1, 2, 2),
        embed_dims=embed_dims,
        with_cp=True,
        use_ground_prior=True,
        ground_height=-1.84023,
    )
)

load_from = None
