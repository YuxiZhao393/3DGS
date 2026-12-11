# Explicit adaptations

- `part1/backends.json`: one 3DGS source base, four recorded backend profiles, unified patches and expected file hashes. An empty patch means the base itself is the recorded variant.
- `part2/backends.json`: one adapted native i3dgs base; `course` uses it directly and `mip` applies `mip_native.patch`. `official_adaptations.patch` documents differences already present in the base; do not apply it again.
- `packaging/path_adapters.patch`: path/resource bindings changed during this reorganization. New public CLI/utilities are committed directly under `src/reconstruction/common/` and `scripts/`.

Run `scripts/data/prepare_runtime.py` on CPU to materialize a selected backend under ignored `runtime/backends/`. Original third-party files and existing runtime folders are never patched in place. Scientific algorithms are not silently updated during repository organization. Backend hash reconstruction is a CPU byte check, not a successful CUDA-training claim.

The 2026-12-11 public cleanup excludes optional upstream training/benchmark lists and notebooks. Their ten entries were removed from the Mip i3dgs `expected_files` manifest; the remaining backend source hashes and patch bytes are unchanged.
