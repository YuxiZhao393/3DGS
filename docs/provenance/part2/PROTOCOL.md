# Part 2 protocol: native official i3dgs

Official source: https://github.com/graphdeco-inria/i3dgs at cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42. The source base was created from git archive, not a continuation of an old trained model. Dependency revisions are recorded in [source_origin.json](source_origin.json). New machines must provide the data, weights and environments described in the [data guide](../../DATASETS.md) and [reproduction guide](../../REPRODUCIBILITY.md).

## Inputs and what is held out

|Dataset|Full RGB input|Sparse stride|Sparse RGB input|Common test views|
|---|---:|---:|---:|---:|
|Waymo-405841|199|10|20|20|
|DL3DV-2|306|30|11|36|
|Re10k-1|279|30|10|32|

Sparse is exactly original filename order [::stride], offset zero, as Section 6 specifies. Common tests are original [::8] minus the sparse names. The test-list adapter applies these original identities without renumbering the sparse sequence. Every prepared RGB is SHA256 checked against the existing manifest. Only images are supplied to reconstruction; no COLMAP/GT poses, calibration, full reconstruction, or dense warm-up enters sparse reconstruction. Full and sparse reconstruct independently with seed 0; CUDA/async scheduling is not claimed bitwise deterministic.

The official test semantics are retained: FULL test RGB may participate in feature matching, bootstrap and camera pose refinement, but is excluded from Gaussian creation and shared Gaussian image-loss updates. SPARSE receives only its fixed sampled RGB, hence no common-test RGB. This is an explicit full/sparse observation difference. Common output views control which image quality is scored; they do not make both inputs test-image-blind. Do not describe this as a fully blind held-out reconstruction experiment.

## Official reconstruction and minimal adaptations

Retain official keyframe selection, bootstrap/matching/parallax thresholds, pose refinement, optimization objective, learning rates, keyframe sampling and asynchronous scheduling. Default num_iterations=30, max_active_keyframes=250 and save_at_finetune_epoch=[] are retained. There are NO custom 20k updates, no replacement sampler, no unsafe-update skipping/moment reset, and no supplementary input-camera localization. Final means the model saved when the native incremental sequence finishes, not an epoch selected by test quality.

Adaptations: local/offline weight loading and lazy GUI imports; explicit fixed test filenames; absent optional COLMAP-directory handling; minimal variable-size bootstrap buffer/CUDA-graph fix for fewer than 8 cameras; save/reload colour_corr; Python 3.11 compatibility for an unused reporting f-string. A single observation callback measures elapsed time after bootstrap geometry is ready, before native initial Gaussian updates; it synchronizes the device but does not change poses, model parameters, selections, gradients or optimizer state. Source differences are recorded once in [official_adaptations.patch](../../../patches/part2/official_adaptations.patch). Core optimizer, sampler, renderer, PnP, miniBA and CUDA kernels are checked against original source hashes.

## Independent post-reconstruction checks and evaluation

After native save, validate every floating PLY attribute, activated scales, quaternion norms, native camera rotations and serialized exposure. Record extreme scale/aspect statistics as diagnostics; they do not prove geometric correctness. Reload three deterministic native views and verify exposure/render consistency. No clamping, deletion, reoptimization or automatic retry with changed hyperparameters is allowed. Invalid models remain failed cases. Post-run checks do not establish that every training gradient was finite; no such claim is made.

Only the independent evaluator reads reference poses/K. Fit one proper global Sim(3) from native registered NON-test camera centers. Use it for native train/test ATE RMSE separately and for transforming the common reference test cameras into model coordinates. Render all tests at reference K and pose with raw Gaussian RGB and no per-test pose/exposure optimization. External LPIPS uses the library's normalize=True for [0,1] RGB. This is the common assignment evaluation, not an exact reproduction of the paper's internal scoring. Native internal scores use estimated test cameras and exposure harmonization; they remain in metadata and must not be mixed with the common external table (native LPIPS also retains the upstream call unchanged).

Pose coverage is native registration only. Report actual filename intersections for cross-setting ATE and their counts, retained in [actual_common_pose_metrics.csv](../../../results/tables/part2/actual_common_pose_metrics.csv). Different registered subsets are not a matched trajectory comparison; fewer than 3 common cameras cannot support a full-trajectory ranking. Even 3+ points are only a subset comparison, not guaranteed full trajectory coverage. Waymo units are meters; DL3DV/Re10k units are reference arbitrary units. Unregistered can mean redundancy; do not equate it with failed PnP without native evidence.

## Runtime and qualitative evidence

Report module initialization, time from input traversal to first bootstrap pose/geometry (before native GS optimization), and overall reconstruction including startup/native processing/save/internal evaluation. Post-run validation and external scoring have separate timers and are excluded from primary reconstruction runtime. Queueing, downloads and previously prepared-image processing are excluded. Native host dispatch timers are diagnostic CPU timings, not exclusive GPU timings. Full includes upstream internal test work; sparse has no internal test frames. Same device/resource requests and prepared resolutions are used; timings are not cold-download benchmarks.

Auto-report includes 6-case tables, pose trajectories, paired GT/Full/Sparse images at predetermined first/middle/last test views, identical center crops, depth and opacity diagnostics, and runtime/metric plots. Opacity is projected support only; without GT surface data it cannot establish geometry completeness. No invented dense-surface metric or artificial 20k convergence curve is produced.

## Reproduction checks

Prepare the recorded Full/Sparse inputs on CPU, preserve the fixed test identities, and materialize the selected backend with its retained file hashes before GPU allocation. The [repository workflow](../../../README.md#development-and-updates) checks packaging and camera identity. These checks do not rerun reconstruction or establish current GPU quality; completed results still require the independent common-camera evaluation and saved-model checks described above.
