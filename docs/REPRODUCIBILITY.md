# Reproducing the experiments

The repository contains actual code and small result evidence. A Git clone does not include full datasets, trained scenes, optimizer states or pretrained weights. The published GPU runs predate this layout; this release validates packaging on CPU, not a fresh GPU reproduction.

## Environments and resources

Use independent method environments; do not install every dependency into one environment. `docs/environment/recorded/` retains historical versions, `docs/environment/agent/` the Qwen3.5-27B adaptation, and `docs/environment/paper.txt` the lightweight plotting environment. CUDA rasterizers must be compiled against the chosen environment's PyTorch/CUDA. See upstream notices and build instructions in `third_party/`.

Copy `configs/paths.example.yaml` to ignored `configs/paths.local.json`. Configure explicit interpreter paths, model locations and the COLMAP binary. JSON-compatible YAML avoids requiring a YAML package just to plan an experiment. Optional `library_dirs` maps interpreter names to explicit shared-library directories; it changes only a launched process environment, not an installed environment.

Expected data layouts:

```text
course_raw/                         # Original course RGB/calibration/reference files
├── 405841/FRONT/{rgb,gt,gt_old,...}/
├── DL3DV-2/{rgb,cameras.json,...}/
└── Re10k-1/{images,cameras.json,...}/
course_prepared/<scene>/
├── manifest.json                   # Original prepared hashes, identities, sizes, K
├── test_names.txt
├── full/images/
├── sparse/images/
└── evaluation/images/
mip_prepared/<scene>/               # Same manifest/full/sparse/evaluation structure
mip_reference/<scene>.json          # References the released COLMAP binary files
```

`protocols/splits/` contains exact names used for the reported tables; it is not the full prepared-image hash manifest. Restore prepared images/manifests from the resource package, or regenerate them with the same preprocessing and verify their identities/hashes. Do not simply substitute an arbitrary full-dataset download. Mip references can be relocated using the local file's `reference_prefix_map`; reference poses are consumed by independent evaluation, not the initializer.

## Part1 and Part2

There are 36 Part1 and 24 Part2 recipes in `configs/cases.json`. `scripts/<part>/run.py --dry-run` reads a recipe without loading PyTorch, accessing data/weights or creating output files. Backend profiles are in `patches/<part>/backends.json`.

First run `scripts/data/prepare_runtime.py --part <part> --profile <profile> --output runtime/backends/<profile>` on CPU. Then execute the case from your GPU allocation using the README command pattern. Each run creates a unique output folder and refuses replacement of an existing folder. Per-run `_assets`/`_context` links bind read-only external inputs, installed environments and a prepared backend. The public Git payload itself has no external links. `run_plan.json`, stage logs and `execution.json` describe the actual execution; completed native results retain original status/metrics files below `_context`.

Course Part1 uses raw RGB preparation, the retained initializer, 45k fixed-camera 3DGS and independent pose/NVS evaluation. Mip Part1 invokes the retained 30k orchestrator; VGGT uses the τ=2 no-BA Depth adapter. Part2 invokes the retained native i3dgs reconstruction followed by independent evaluation. No old synthetic GPU pilot gate is added. Data/config/source compatibility and post-run model checks remain meaningful checks, distinct from synthetic GPU tests.

## Part3

The public runner is `scripts/part3/run.py --method geoquery|brpo-aligned|agentic`. Use the matching configs under `configs/part3/`. Set `RECON_PATHS` to the local resource file; `weights.part3` points to the GeoQuery/SD-Turbo/MASt3R folder with the pinned `download_manifest.json`. `part3.part2_root` supplies the sparse native model and prepared `data/`; `part3.raw_asset_root` contains the raw `datasets/` used only by the isolated reference loader. A new server must provide these resources explicitly. `part3.reference_directory` is optional for raw-course evaluation; for the transferred Mip pipeline set it to the exact `portable/evaluation_reference/` directory with `<scene>.json` containing names, poses and reference_meta. The retained portable loader supports those scene references without substituting the raw-course loader. The completed Mip method configs are under `configs/part3/{baseline,brpo_aligned6}/mipnerf360/`. Missing-scene results are still Pending.

For an existing prepared/R0 package, use `scripts/data/prepare_part3.py --method <method> --config <config> --source-prepared <exact-input-folder> --r0-from-run <exact-R0-run> --output <new-prepared-folder>`. It rechecks input/depth/R0 bindings and creates the matching receipt without generation or CUDA inference. Agentic additionally needs `--model-cpu-receipt` from `scripts/part3/agent/verify_model_cpu.py --directory <Qwen-folder> --prepared-root <parent-of-course-scene-prepared-folders> --output <receipt.json>`, run in the isolated Qwen environment. `reconstruction.part3.submission.prepare_for_submission(dataset, output, config)` remains the from-native-model ordinary preparation API. Preparation creates a source/config/input-bound CPU receipt before GPU allocation. The existing prepared/R0 package can be reused only when those bindings still match; a path move or edited source may require new preparation. Do not manually forge a receipt.

`--r0-from-run` must contain the exact common R0 including optimizer/RNG state. The resulting final PLY is useful for rendering, but cannot replace that checkpoint for continuation. DA3 reference-depth inference is a real GPU preparation stage, not a synthetic startup test; resources must exist before generation. Set `CV_AGENT_PYTHON` to the isolated Qwen interpreter before Agentic GPU execution. Agentic uses an independent Qwen environment and the resident stdin model server, no network-serving port. `CV_AGENT_EVIDENCE_ROOT` must restrict evidence to the current run's rendered Agentic contact sheets. Never point it at a dataset/test RGB directory.

Example command inspection (no GPU execution):

```bash
python3 scripts/part3/run.py --method brpo-aligned \
  --config configs/part3/brpo_aligned6/Re10k-1.json \
  --prepared /absolute/path/to/prepared_re10k \
  --r0-from-run /absolute/path/to/common_r0_run \
  --output runs/part3_re10k_brpo --dry-run
```

Historical CSV/JSON absolute paths are provenance, not live resource bindings. See [protocols](../protocols/README.md), [source/adaptation notices](../THIRD_PARTY.md) and [figure selection](FIGURES.md) before interpreting numerical differences.
