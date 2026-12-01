# SparseSense: Multimodal Sparse Instance Perception and Motion Prediction

**SparseSense** is a multimodal (6-camera surround-view + LiDAR point cloud) sparse-centric framework for joint **3D Object Detection, Multi-Object Tracking, Online Vectorized HD Map Construction, and Multimodal Motion Prediction** (built upon [SparseDrive](https://github.com/swc-17/SparseDrive), with downstream planning & DPO cleanly disabled via `use_planning=False`).

## Architecture Overview

1. **Dual-Modality Shared Encoders**:
   - **Visual Branch**: Multi-view `ResNet50` (`with_cp=True`, `256×704`) + `FPN` producing 4-scale camera feature maps.
   - **Lightweight LiDAR Branch**: Multi-sweep point cloud accumulation (`LoadPointsFromMultiSweeps`) + dynamic `LidarPillarEncoder` (PointPillars) or `LidarSparseVoxelEncoder` (`spconv` SECOND-style), outputting multi-scale BEV feature maps and an explicit **Ground Elevation & Reflectivity Prior** (`mean_z`, `delta_z`, `mean_intensity`, `max_intensity`, `log_density`).
2. **Dual-Branch Cross-Modal Sparse Sampling & Fusion (`CrossModalSparseAggregation`)**:
   - **Dynamic Instance Branch** (inspired by MV2DFusion): Samples both multi-view image features and multi-scale LiDAR BEV features at shared 3D anchor keypoints, fused through an adaptive query-conditioned cross-modal gate (`fusion_mode="gated"`).
   - **Vectorized Map Branch** (inspired by multimodal 3D lane perception): Jointly samples visual semantics and LiDAR BEV + ground geometry/intensity priors along polyline control points, supervised with **Geometric Continuity Constraints** (`SparseLineLoss` with segment direction consistency & discrete second-order curvature smoothness).
3. **Planning-Free Parallel Three-Head Decoding (`use_planning=False`)**:
   - **3D Detection & Tracking Head** (`Sparse4DHead` + `InstanceBank`).
   - **Online Vectorized Mapping Head** (`Sparse4DHead`).
   - **Dynamic-Static Interactive Motion Prediction Head** (`MotionPlanningHead(use_planning=False)` with `AgentMapSpatialCrossAttention`), avoiding any ego planning parameters or runtime overhead.

## Dual RTX 3090 Configurations

| Config | Stage | Modality | Task Scope | Key Settings |
| :--- | :--- | :--- | :--- | :--- |
| `projects/configs/sparsesense_r50_pointpillars_stage1_2x3090.py` | Stage 1 | C + L | Det + Track + Map | `FP16`, `with_cp=True`, `bs=2/GPU`, `cumulative_iters=4`, `use_planning=False` |
| `projects/configs/sparsesense_r50_pointpillars_stage2_2x3090.py` | Stage 2 | C + L | Det + Track + Map + Motion | Loads Stage 1, `AgentMapSpatialCrossAttention`, `use_planning=False` |
| `projects/configs/sparsesense_r50_second_stage2_2x3090.py` | Stage 2 | C + L | Det + Track + Map + Motion | `LidarSparseVoxelEncoder` (`spconv`), `use_planning=False` |
| `projects/configs/sparsesense_camera_only_noplan_stage2_2x3090.py` | Stage 2 | C | Det + Track + Map + Motion | Camera-only no-planning baseline (`EXP-00` / `ABL-0`) |
| `projects/configs/sparsesense_mini_debug_2x3090.py` | Debug | C + L | Det + Track + Map + Motion | `nuScenes v1.0-mini` fast verification |

## Static & CPU Unit Verification

```bash
python tests/test_sparsesense_cpu.py
```

## Upstream & Citation

Developed from [SparseDrive](https://github.com/swc-17/SparseDrive) (`upstream`).
