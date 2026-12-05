# Repository map

The repository is organized around scientific responsibility rather than submission date.

| Location | Responsibility |
|---|---|
| `src/reconstruction/common/` | Explicit local resource binding, safe new output folders, backend materialization and execution records |
| `src/reconstruction/part1/drivers/` | Retained course/Mip initialization, geometry export, standard 3DGS orchestration and pose/NVS evaluation |
| `src/reconstruction/part2/drivers/` | Retained native course/Mip i3dgs adapters and independent pose/NVS evaluation |
| `src/reconstruction/part3/` | Editable generation/reconstruction pipeline; `brpo_refined/cli.py` and `agentic/cli_v4.py` are the current opt-in extensions |
| `configs/part*/` | Method policies plus concrete cases; historical abandoned settings moved to `docs/provenance/historical_configs/` |
| `protocols/splits/` | Stable filename identities, referenced by dataset descriptors and case configs |
| `third_party/` + `patches/` | Original/adapted dependency sources and auditable experiment variants, without duplicate dated repositories |
| `results/tables/` | Small complete numerical evidence and plotting inputs |
| `assets/` | Selected figures, examples, GIFs, point samples and local demo |
| `reports/combined/` | Full Part1–3 narrative; reports/archive preserves original requested evidence |
| `docs/provenance/` | Recorded source origins, model inventory and pending-result status, not runnable server paths |
| `tests/` | CPU checks; not GPU training prerequisites |

Older Agentic modules are retained for code lineage; the public runner selects `cli_v4` only. Historical source metadata contains old names/paths intentionally; current execution uses the documented entry points and local paths file. The previous complete delivery remains outside this public folder and is not altered.
