# Committed result evidence

These small CSV/JSON files make the published results auditable and regenerate paper figures. They are deliberately included in Git; full renders, Gaussian models, training directories and weight files are external.

`part2/actual_common_pose_metrics.csv` retains the original Full/Sparse native-camera intersections. Read each row's count and alignment scope before comparing ATE; rows with fewer than three common cameras cannot support a trajectory comparison.

| Folder | Main evidence |
|---|---|
| [part1](part1/) | `part1_latest_36.csv`: 36 final cases; loss/convergence; threshold-5-to-2 ablation; unknown-K control; aligned trajectories |
| [part2](part2/) | `part2_latest_24.csv`: Full/Sparse quality, native pose error, coverage and runtime for twelve scenes |
| [part3](part3/) | `all_stage_metrics.csv`: per-scene/per-stage results; paired-view differences; fusion diagnostics; runtime; availability |

File columns `case`/`model` and some JSON source fields retain historical server paths solely as provenance. They are not execution paths in the new runner. Scenes have different units and protocols; compare matched rows only. No Mip-NeRF 360 cross-scene average is used. Pending Agentic results remain explicitly unavailable.
