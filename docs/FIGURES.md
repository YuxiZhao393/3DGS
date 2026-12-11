# Paper figures and example selection

New figures have matching `.png` and `.pdf` files. Use PDF for paper layout and PNG for GitHub; redundant SVG exports are excluded. Rebuild with `scripts/paper/build_figures.py`; source CSV/JSON stays committed.

Mip-NeRF 360 is reported **separately for bicycle, bonsai, counter, flowers, garden, kitchen, room, stump and treehill**. Current README tables contain no cross-scene average; existing Mip charts already plot individual scene values. Part3 retains pending scenes explicitly.

| Figure | Evidence and reading |
|---|---|
| `assets/comparisons/overview/pipeline.*` | Three-part plan and completed-versus-pending boundaries |
| `assets/comparisons/part1/quality_runtime.*` | Current 36-case tables; separate course/Mip quality; Mip initialization versus native PSNR |
| `assets/comparisons/part1/convergence_and_loss.*` | Online test curves and actual 4,050 logged training-loss samples; trailing mean of 10 samples for loss only |
| `assets/comparisons/part1/trajectories_and_errors.*` | Current aligned positions and per-frame errors; X–Z projection; Waymo meters, other scenes reference units |
| `assets/comparisons/part1/examples_<scene>.*` | Current 45k middle test identity; reference/COLMAP/VGGT τ=2/Omega; identical central 30% crops |
| `assets/comparisons/part1/diagnostic_<scene>.*` | Diagnostic difficult regions among the three retained identities; identical marked square crop; every method shares absolute RGB-error scale [0,.2] |
| `assets/comparisons/part2/quality_and_registration.*` | Full/Sparse quality and course retained-keyframe ratios |
| `assets/comparisons/part2/*_comparison.png` | Official-workflow result panels: fixed shared test views and center crops; Re10k exposes sparse coverage failure |
| `assets/comparisons/part2/Re10k-1_coverage_failure.png` | First existing Re10k fixed-test example, 00008.png, with the original identical center crop; top third of the original three-view panel |
| `assets/comparisons/part3/six_round_metrics.*` | Three metrics through actual 3k/6k/7k/8k/10k/12k/14k endpoints |
| `assets/comparisons/part3/paired_view_deltas.*` | All paired test views, sorted by BRPO−GeoQuery PSNR; includes regressions |
| `assets/comparisons/part3/recorded_runtime.*` | R0→14k generation/consistency and Gaussian optimization; excludes initialization/evaluation |
| `assets/comparisons/part3/*_overview.png` | Imported latest report panels: first retained test view, common R0 and 14k methods, identical crops |
| `assets/comparisons/part3/*_generation_R6.png` | First retained generation slot of R6; current render, branch restoration, fusion and post-optimization evidence |
| `assets/comparisons/part3/*_retained_max_delta.png` / `*_retained_min_delta.png` | Selected success/regression among **retained examples**, not necessarily the full test-set extrema |
| `assets/comparisons/part3/30k_duration.png` | Separate ordinary-generation duration study, not equal-budget fusion ablation |
| `assets/videos/*_round_progression.gif` | Repeated stages at one fixed test view; not a newly rendered moving-camera fly-through |

Part1 raw examples preserve **first/middle/last lexicographic test identities** and SHA256 origins in `assets/examples/selection_manifest.json`. Main panels use the middle of those three. Three methods use their own estimated cameras: same image identity does not mean identical estimated test pose.

The README additionally highlights diagnostic panels selected from these three committed identities: a square window (30% of the smaller image dimension) is scanned on a fixed 13×13 grid, selecting the largest mean VGGT-minus-COLMAP RGB-error gap. This exposes a difficult region; it is not representative average performance. Exact frame/crop/source values are in `assets/examples/diagnostic_selection.json`. RGB images receive no method-specific contrast changes; all error maps use the same [0,.2] range, clipping larger values. The ordinary middle-frame panels remain available alongside these diagnostic examples.

Part3 imported panels and metrics come from the December 4 package. Garden has only ordinary generation; no fusion panel or score is invented. Missing Mip scenes and all Agentic quality results remain pending in the availability table.

## Lightweight 3D previews

`assets/pointclouds/` holds 12 JSON samples from current Part1 final models and final Part3 BRPO-aligned models for the three course scenes. Each samples at most 5,000 Gaussian centers uniformly with seed 42 and uses SH DC colors. Only the display sample's outermost 2% radial points are hidden, then each model is independently centered and scaled. These operations affect **visualization only**; no point was removed from training or saved models.

The preview is not an anisotropic Gaussian renderer, not a metric alignment, and not evidence of surface completeness. It intentionally avoids a few far outliers making one model appear as a tiny cluster. Exact model path, total Gaussian count, sample count and display transform accompany every JSON file. Full models remain outside Git.

Open `assets/demo/index.html` through a local HTTP server to rotate two previews and compare selected renders. No CDN JavaScript or network model download is required.

Five byte-identical Part3 aliases were removed: `Waymo-405841_retained_min_delta.png` and the `bicycle`, `bonsai`, `counter`, `flowers` `*_retained_max_delta.png` files. Their corresponding `*_overview.png` files retain the same pixels. The other retained success/regression examples remain available.
