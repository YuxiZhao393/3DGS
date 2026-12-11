<div align="center">

# Generative Sparse-View 3D Reconstruction

**From dense initialization analysis to unposed reconstruction and generative refinement**

[Datasets](docs/DATASETS.md) · [Quantitative results](results/tables/README.md) · [Paper figures](docs/FIGURES.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Visual demo](assets/demo/index.html)

</div>

![Three-part technical pipeline](assets/comparisons/overview/pipeline.png)

This course research project studies where reconstruction quality comes from: multi-view geometry, learned geometric priors, observed-view coverage, and generated visual evidence. We compare COLMAP, VGGT and VGGT-Ω as dense-view initializers; reproduce the native i3dgs workflow for full and sparse unposed inputs; and extend sparse reconstruction with a GeoQuery–gsplat generation/optimization loop and a BRPO-inspired consistency module.

The release contains the **complete Part 1–3 source collection, experiment configurations, auditable result tables and selected paper-ready visual evidence**. Full datasets, pretrained weights, environments and full Gaussian models remain external. This README and the reproducibility guide are in English.

## Research questions

| Part | Question | Implementation | Evaluation |
|---|---|---|---|
| **1 · Initialization** | How do classical geometry and foundation-model predictions affect reconstruction? | COLMAP / VGGT / VGGT-Ω → standard fixed-pose 3DGS | Initialization runtime, ATE, convergence, PSNR / SSIM / LPIPS |
| **2 · Sparse input** | What changes when camera poses are unknown and observations become sparse? | Pinned official i3dgs, independently run on Full and Sparse inputs | Pose error **and coverage**, novel-view quality, runtime, failure cases |
| **3 · Generative loop** | Can restored views improve sparse reconstruction, and can inconsistent evidence be controlled? | i3dgs → gsplat → view selection → GeoQuery → optimization; optional dual-reference alignment/fusion | Matched-step real-only control, every-round quality, paired-view differences, compute cost |

The project is an integration and experimental study. Its GeoQuery-to-3DGS adapters and BRPO-inspired fusion are identified separately from upstream algorithms; we do not claim an unchanged official BRPO reproduction.

## Results

Results are presented in **Part 1 → Part 2 → Part 3** order. Each section keeps its own configuration, quantitative comparison and corresponding visual evidence. Best values are bold **within the same scene and evaluation protocol**; scores from different parts are not one shared leaderboard.

### Part 1 · Dense initialization: COLMAP vs VGGT vs VGGT-Ω

**Completed:** 36 main cases: three course scenes and all nine Mip-NeRF 360 scenes. Course training runs for 45k iterations; Mip training for 30k. The current neural settings use VGGT Depth τ=2 and the updated Omega export. Rendering below uses each method's native estimated test cameras.

**Course scenes — final PSNR (dB) ↑**

|Scene|COLMAP|VGGT|VGGT-Ω|
|---|---|---|---|
|DL3DV-2|**34.00**|29.89|32.13|
|Re10k-1|**34.48**|28.08|32.73|
|Waymo-405841|**33.48**|23.27|26.19|

**Mip-NeRF 360 — all nine scenes, reported separately**

Each cell is **PSNR ↑ / SSIM ↑ / LPIPS ↓** at the fixed 30k endpoint. Best values are highlighted only within the same scene and metric; no nine-scene average is used.

|Scene|COLMAP|VGGT|VGGT-Ω|
|---|---|---|---|
|bicycle|**25.14** / **0.764** / **0.237**|18.69 / 0.338 / 0.568|20.86 / 0.466 / 0.393|
|bonsai|**32.24** / **0.942** / **0.261**|23.61 / 0.725 / 0.462|26.61 / 0.817 / 0.345|
|counter|**29.01** / **0.906** / **0.265**|24.27 / 0.755 / 0.406|25.73 / 0.802 / 0.340|
|flowers|**21.83** / **0.621** / **0.357**|15.36 / 0.214 / 0.624|16.97 / 0.284 / 0.516|
|garden|**27.32** / **0.863** / **0.128**|20.89 / 0.462 / 0.402|23.52 / 0.669 / 0.240|
|kitchen|**31.31** / **0.926** / **0.158**|22.38 / 0.661 / 0.367|24.62 / 0.758 / 0.276|
|room|**31.53** / **0.919** / **0.294**|25.46 / 0.801 / 0.440|26.82 / 0.829 / 0.378|
|stump|**26.69** / **0.774** / **0.249**|18.25 / 0.318 / 0.576|21.25 / 0.410 / 0.459|
|treehill|**22.53** / **0.621** / **0.387**|18.96 / 0.380 / 0.560|20.67 / 0.446 / 0.455|

COLMAP gives the strongest final rendering quality in these dense-view experiments; neural initializers usually reduce initialization time. Omega improves over VGGT overall, while the comparison also changes architecture, preprocessing and point export—not only model scale.

![Part 1 quality and initialization runtime](assets/comparisons/part1/quality_runtime.png)

**Visible example: Waymo road scene.** Compare the marked cars, building boundaries and fine structures. The same square region is enlarged for every method. The bottom row exposes spatial errors on one shared absolute RGB-error scale; it is not independently contrast-normalized for each method.

![Part 1 Waymo marked crops and shared-scale error maps](assets/comparisons/part1/diagnostic_Waymo-405841.png)

This diagnostic uses frame `000096.png`, selected from the three retained first/middle/last test identities to expose a large local VGGT-versus-COLMAP error gap. **It is an illustrative difficult region, not an average scene result.** All models remain at the fixed 45k checkpoint; camera and appearance errors both contribute. The [selection record](assets/examples/diagnostic_selection.json) documents the rule, crop coordinates and source images.

<details>
<summary>Another visible example: DL3DV, with the same marked crop and error scale</summary>

![Part 1 DL3DV diagnostic example](assets/comparisons/part1/diagnostic_DL3DV-2.png)

Frame `frame_00001.png`; selected by the same diagnostic rule. Look for boundary displacement and loss of detail in the marked region. The original fixed-center examples are also retained for a less selectively chosen reference.

</details>

[Full 36-case metrics](results/tables/part1/part1_latest_36.csv) · [Convergence and training loss](assets/comparisons/part1/convergence_and_loss.png) · [Aligned trajectories](assets/comparisons/part1/trajectories_and_errors.png)

### Part 2 · Unposed reconstruction: Full vs Sparse

**Completed:** 24 independent native i3dgs cases across the same twelve scenes. Course sparsity follows Section 6: Waymo `[::10]`, DL3DV/Re10k `[::30]`; the Mip extension uses 16 non-test input views. Rendering is evaluated at fixed common reference test cameras. Native keyframes and sequence endpoints are retained.

**Course scenes — common-camera rendering and retained pose coverage**

|Scene|Input|PSNR ↑|SSIM ↑|LPIPS ↓|Keyframes / input|Time (s) ↓|
|---|---|---|---|---|---|---|
|DL3DV-2|Full|19.90|0.617|**0.309**|66/306|46.8|
|DL3DV-2|Sparse|**21.10**|**0.704**|0.399|11/11|**20.1**|
|Re10k-1|Full|**15.04**|**0.496**|**0.249**|58/279|43.2|
|Re10k-1|Sparse|10.97|0.358|0.497|5/10|**18.9**|
|Waymo-405841|Full|**16.83**|**0.621**|**0.526**|78/199|52.2|
|Waymo-405841|Sparse|16.19|0.616|0.550|17/20|**32.6**|

**Mip-NeRF 360 — all nine scenes, Full versus Sparse separately**

Every scene has its own common-camera quality, retained-camera count and native reconstruction time. Values are not pooled across scenes.

|Scene|Input|PSNR ↑ / SSIM ↑ / LPIPS ↓|Keyframes / input|Time (s) ↓|
|---|---|---|---|---|
|bicycle|Full|**19.64** / **0.411** / **0.392**|189/194|188.8|
|bicycle|Sparse|13.58 / 0.201 / 0.712|9/16|**88.1**|
|bonsai|Full|**20.44** / **0.613** / **0.408**|239/292|165.5|
|bonsai|Sparse|12.96 / 0.405 / 0.697|10/16|**21.2**|
|counter|Full|**20.85** / **0.633** / **0.409**|209/240|150.6|
|counter|Sparse|13.44 / 0.443 / 0.675|9/16|**26.5**|
|flowers|Full|**16.72** / **0.257** / **0.470**|168/173|145.2|
|flowers|Sparse|11.62 / 0.164 / 0.756|8/16|**21.9**|
|garden|Full|**20.77** / **0.408** / **0.303**|180/185|116.6|
|garden|Sparse|13.10 / 0.217 / 0.678|8/16|**22.7**|
|kitchen|Full|**20.21** / **0.476** / **0.345**|212/279|204.0|
|kitchen|Sparse|13.71 / 0.333 / 0.645|9/16|**22.8**|
|room|Full|**18.25** / **0.623** / **0.498**|289/311|199.4|
|room|Sparse|11.26 / 0.353 / 0.708|8/16|**20.4**|
|stump|Full|**21.29** / **0.426** / **0.414**|111/125|87.8|
|stump|Sparse|16.66 / 0.263 / 0.676|8/16|**20.9**|
|treehill|Full|**18.08** / **0.320** / **0.522**|141/141|102.9|
|treehill|Sparse|12.01 / 0.251 / 0.743|8/16|**22.0**|

Full outperforms Sparse in all three rendering metrics on every Mip scene. DL3DV course Sparse has higher PSNR/SSIM but worse LPIPS; it is not a uniform improvement. Re10k Sparse retains only **5/10** input frames as keyframes and suffers substantial coverage loss.

![Part 2 quality and retained keyframe comparison](assets/comparisons/part2/quality_and_registration.png)

**Visible failure: Re10k `00008.png`.** The black missing regions and blurred structures in Sparse are directly visible, compared with the Full reconstruction at the **same reference test view**. The lower row enlarges the same central region in all columns.

![Part 2 Re10k sparse coverage failure at a shared test view](assets/comparisons/part2/Re10k-1_coverage_failure.png)

ATE must be interpreted together with registered-camera coverage and alignment. Full/Sparse return different pose subsets; a smaller native ATE on fewer retained cameras does not establish a more accurate complete trajectory. [Full 24-case metrics](results/tables/part2/part2_latest_24.csv) · [Full three-view Re10k panel](assets/comparisons/part2/Re10k-1_comparison.png) · [Evaluation protocol](docs/provenance/part2/PROTOCOL.md)

### Part 3 · Generative refinement: real-only vs GeoQuery vs BRPO-aligned

The completed results below come from the **December 4 package**, using final `brpo_aligned6`, rather than older HPC fusion runs. All main rows end at **14k**: the same fixed 3k R0 followed by six generation/optimization rounds, or a matched real-only continuation. The displayed real-only values are the ordinary pipeline's control; each run's own matched control is retained in the full tables.

**Course scenes — final common-camera rendering at 14k**

|Scene|Method|PSNR ↑|SSIM ↑|LPIPS ↓|
|---|---|---|---|---|
|DL3DV-2|Real-only|20.2101|0.6567|0.2822|
|DL3DV-2|GeoQuery|20.7221|0.6745|0.2763|
|DL3DV-2|BRPO-aligned|**20.7757**|**0.6772**|**0.2759**|
|Re10k-1|Real-only|13.5916|0.4025|0.3769|
|Re10k-1|GeoQuery|13.7615|0.4290|**0.3415**|
|Re10k-1|BRPO-aligned|**13.8439**|**0.4352**|0.3454|
|Waymo-405841|Real-only|16.2539|0.5936|0.5274|
|Waymo-405841|GeoQuery|16.5855|0.6069|**0.5216**|
|Waymo-405841|BRPO-aligned|**16.6121**|**0.6109**|0.5229|

**Mip-NeRF 360 extension — all nine scenes, completed and pending results**

Each cell is **PSNR ↑ / SSIM ↑ / LPIPS ↓**, at the matched 14k endpoint. `Pending` means no completed independent evaluation is included; it is not a zero score.

|Scene|Real-only 14k|GeoQuery 14k|BRPO-aligned 14k|
|---|---|---|---|
|bicycle|13.1318 / 0.1507 / 0.6395|13.7462 / 0.1777 / **0.6368**|**13.7623** / **0.1814** / 0.6384|
|bonsai|13.7897 / 0.4229 / 0.6474|**14.4604** / 0.4587 / **0.6356**|14.4512 / **0.4619** / 0.6385|
|counter|14.0635 / 0.4320 / 0.6261|14.2807 / 0.4529 / **0.6201**|**14.2923** / **0.4596** / 0.6217|
|flowers|11.2991 / 0.1166 / 0.6893|12.1178 / 0.1433 / **0.6865**|**12.1904** / **0.1535** / 0.6948|
|garden|14.9428 / 0.1949 / **0.5541**|**15.8384** / **0.2234** / 0.5638|Pending|
|kitchen|Pending|Pending|Pending|
|room|Pending|Pending|Pending|
|stump|Pending|Pending|Pending|
|treehill|Pending|Pending|Pending|

No result is averaged across scenes. Per-scene test-image evaluation remains unchanged; missing runs stay visible rather than being dropped from the table.

Ordinary GeoQuery improves PSNR over matched real-only training in all three course scenes. Final consistency fusion adds small PSNR/SSIM gains; **LPIPS improves only on DL3DV** in this comparison. These are single-seed exploratory results; the final variant was selected during iterative development and no independent validation study is documented.

![Part 3 quality through the six rounds](assets/comparisons/part3/six_round_metrics.png)

**Visible progression: Re10k `00144.png`.** Compare the ceiling/upper boundaries and the central structures from R0 to the 14k models. The rightmost methods remain visually close—small BRPO-versus-GeoQuery gains should not be described as a dramatic quality change. This frame has the largest BRPO PSNR gain **among the retained Re10k examples**, +0.1568 dB; it is not asserted to be the maximum over the full test set.

![Part 3 Re10k progression and enlarged crop](assets/comparisons/part3/Re10k-1_retained_max_delta.png)

**Keep the negative example as well:** DL3DV `frame_00305.png` has −0.0211 dB BRPO−GeoQuery PSNR among the retained examples. The differences are small; the paired-view plot shows the sign and magnitude across **all** test views without relying on a selected image.

<details>
<summary>Inspect the retained DL3DV regression example and identical enlarged crops</summary>

![Part 3 retained DL3DV regression example](assets/comparisons/part3/DL3DV-2_retained_min_delta.png)

</details>

![Part 3 paired-view improvements and regressions](assets/comparisons/part3/paired_view_deltas.png)

**Completion boundaries:**

- Course scenes: six-round generation/fusion comparisons and the ordinary fourteen-round 30k duration study are available. The 30k study is separate from the 14k module comparison.
- Mip-NeRF 360: ordinary generation is available for **5/9** scenes and final consistency fusion for **4/9**. Missing results remain explicit in [availability.json](results/tables/part3/availability.json).
- Qwen3.5-27B Agentic: duplicate-camera protection and CPU adaptation are implemented. Job **14341275** was submitted; **no completed Agentic quality result is included in this release**.

[All stage metrics](results/tables/part3/all_stage_metrics.csv) · [Generation/fusion evidence](assets/comparisons/part3/Re10k-1_generation_R6.png) · [Runtime breakdown](assets/comparisons/part3/recorded_runtime.png)

## Repository organization

```text
README.md                         Research questions, Part 1–3 results and entry points
pyproject.toml                    Installable project package (method environments are separate)
THIRD_PARTY.md                    Upstream revisions, modifications and original terms
src/reconstruction/
├── common/                       Resource binding, execution and provenance utilities
├── part1/drivers/                Dense initialization and fixed-pose 3DGS adapters
├── part2/drivers/                Native i3dgs reconstruction and independent evaluation
└── part3/                        GeoQuery loop, consistency fusion and Agentic extension
configs/
├── datasets/                     Dataset descriptors referencing fixed split identities
├── part1/                        Method policies and 36 individual case recipes
├── part2/                        Native settings and 24 individual case recipes
├── part3/                        Ordinary, BRPO-inspired and current 27B Agentic configs
└── paths.example.yaml            Template for external resources; local paths stay ignored
scripts/{data,part1,part2,part3,paper}/
protocols/splits/                  Fixed Full/Sparse/train/test filename identities
third_party/                      One source copy per dependency, with original notices
patches/                          Scientific backend variants and packaging path adaptations
results/tables/                   Small machine-readable metrics and plotting inputs
assets/comparisons/                Selected same-view comparisons, curves and error maps
assets/{examples,pointclouds,videos,demo}/

docs/                             Dataset setup, reproduction, figure rules and source evidence
tests/                            CPU repository, camera-identity and demo checks
```

Actual Part 1/2 adapters are in `src/`, rather than a navigation-only index. Shared 3DGS and i3dgs sources occur once in `third_party/`; the original experiment variants are reconstructed with explicit patches and file hashes. Upstream code and project adaptations are distinguished in [THIRD_PARTY.md](THIRD_PARTY.md). This folder contains real source/evidence files, with no links back to the original workspace in the Git payload.

## Inspect results and regenerate paper assets

```bash
python3 scripts/results.py --part part1 --scene bicycle
python3 scripts/check_release.py
python3 -m unittest discover -s tests -p 'test_repository.py'

# Optional isolated environment for figures; existing environments stay untouched.
python3 -m venv .venv-paper
python3 scripts/data/install_paper.py --python .venv-paper/bin/python
.venv-paper/bin/python scripts/paper/build_figures.py

python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/assets/demo/
```

Reading tables and verifying the release needs no GPU. Figures include PNG/PDF. The demo uses sampled Gaussian centers and retained rendered images; it is not a full Gaussian renderer. See the [figure-selection protocol](docs/FIGURES.md) for ordinary examples, diagnostic difficult regions and shared error scales.

## Reproduce or extend experiments

Start with [DATASETS.md](docs/DATASETS.md) for download sources, the exact course subset, CPU Full/Sparse preparation and path setup. Read [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for environment and execution requirements. Copy `configs/paths.example.yaml` to the ignored `configs/paths.local.json` and supply your data, weights, environment interpreters and COLMAP binary. The template uses JSON syntax, which is also valid YAML.

```bash
# Inspect a case without loading models, changing files or using a GPU.
python3 scripts/part1/run.py \
  --config configs/part1/mipnerf360/bicycle_vggt.json \
  --output runs/part1_bicycle_vggt --dry-run

# Prepare the selected backend on CPU, before allocating a GPU.
python3 scripts/data/prepare_runtime.py --part part1 --profile mip_neural \
  --output runtime/backends/mip_neural

# Run from the appropriate GPU allocation, using the configured interpreters.
python3 scripts/part1/run.py \
  --config configs/part1/mipnerf360/bicycle_vggt.json \
  --paths configs/paths.local.json --output runs/part1_bicycle_vggt

# Part2 uses the same explicit interface; prepare its backend separately.
python3 scripts/data/prepare_runtime.py --part part2 --profile course \
  --output runtime/backends/course
python3 scripts/part2/run.py --config configs/part2/course/Re10k-1_sparse.json \
  --paths configs/paths.local.json --output runs/part2_re10k_sparse
```

Part 3 has separate `geoquery`, `brpo-aligned` and `agentic` modes through `scripts/part3/run.py`. It requires exact prepared sparse resources, a configuration/source-bound CPU receipt and an R0 checkpoint including optimizer/RNG state. A final PLY alone cannot resume that experiment. Edited code needs a new CPU receipt; historical “passed” receipts are not transferable.

The reorganized entry points and backend reconstruction have been checked on CPU; **GPU experiments have not been rerun from this new layout**. Published numbers are imported completed results, not new validation of these launchers. No scheduler job is submitted automatically. Download/install helpers clear proxy settings; execution loads local models offline and does not use Clash ports **17897** or **17777**.

## Evaluation caveats

Historical Part 1 baseline settings are recorded in [historical_baselines.json](configs/part1/historical_baselines.json); current launch recipes remain separate. Part 2 common-camera pose intersections are retained in [actual_common_pose_metrics.csv](results/tables/part2/actual_common_pose_metrics.csv), including cases with too few common cameras for a trajectory comparison.

- Part 1 initialization sees all dense input RGB, including test identities; test images are excluded from the Gaussian image loss. This is not an initialization-blind held-out protocol.
- Part 2 Full retains the native feature/bootstrap treatment of held-out RGB, while excluding test keyframes from Gaussian image supervision. Sparse inputs exclude common test images.
- Part 2/3 common-camera evaluation uses one global Sim(3) from non-test registered cameras, without per-test pose/exposure fitting. Part 3 planning uses known target extrinsics, never test RGB.
- ATE must be read with alignment, units and registered-camera coverage. Mip-NeRF 360 references are released SfM estimates; only the Waymo course trajectory has metric units in these tables.
- Opacity coverage and sampled Gaussian centers are diagnostics, not ground-truth surface completeness. The demo is a lightweight center-point preview, not a full Gaussian renderer.
- Final steps are predeclared endpoints, not a test-score-selected best checkpoint. More optimization or more generation rounds need not improve every metric.

## Development and updates

Edit methods under the matching `src/reconstruction/partN/` and keep upstream variants in `patches/`. Use explicit case configs, fixed split identities and new output directories. Import metrics only from completed evaluations; keep Pending entries until independently evaluated. CPU checks are development tools, not production GPU startup tests.

After intentional source/asset changes, stage the intended files, regenerate the release manifest and run the CPU checks before committing:

```bash
git add .
python3 scripts/check_release.py --write-manifest
python3 -m unittest discover -s tests -p 'test_repository.py'
python3 -m unittest discover -s tests/agentic -p 'test_camera_identity.py'
git add docs/provenance/release_manifest.json
git diff --cached --check
```

Installed environments, full datasets, pretrained weights, full scene models and optimizer/RNG checkpoints stay outside Git. Transfer those resources separately and configure each server's ignored paths file.

## Sources and terms

Built on [COLMAP](https://github.com/colmap/colmap), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [VGGT](https://github.com/facebookresearch/vggt), [i3dgs](https://github.com/graphdeco-inria/i3dgs), [GeoQuery](https://github.com/Xiaoc7/GeoQuery), [gsplat](https://github.com/nerfstudio-project/gsplat), [MASt3R](https://github.com/naver/mast3r), Depth Anything 3 and the recorded COVER measurement implementation. See [third-party notices](THIRD_PARTY.md) for pinned revisions and original licenses. No blanket replacement license is applied to upstream code or dataset images.

This is a course-project research artifact; no paper acceptance, public deployment, external repository URL or statistically established new state of the art is claimed.
