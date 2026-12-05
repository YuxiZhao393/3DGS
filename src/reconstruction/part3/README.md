# Part 3: GeoQuery / gsplat generative reconstruction

Current code combines the final BRPO-aligned core with duplicate-protected Qwen3.5-27B Agentic planning. Exact submitted source versions remain in [snapshots/part3](../../../snapshots/part3/).

| Module | Purpose |
|---|---|
| `prepare.py`, `depth.py`, `view_targets.py` | i3dgs conversion, independent real-reference depth and known target-extrinsics setup |
| `views.py`, `enhance.py` | Official-style target shifting/reference selection and frozen GeoQuery restoration |
| `engine.py`, `strategy.py`, `pipeline.py` | gsplat rendering, optimization, state preservation and repeated generation/update |
| `evaluate.py`, `artifacts.py`, `protocol.py` | Independent fixed-camera evaluation, provenance and result contracts |
| `extensions/brpo_refined/` | Final branch-specific MASt3R checks, bounded smooth 2D correction and primary-preserving fusion |
| `extensions/agentic/` | Autonomous propose/inspect/recall/select, explicit feedback memory and physical camera/reference identity checks |
| `extensions/cover_planning/` | Pinned raw COVER measurements used by planning tools |

Main comparison: fixed 3k R0, six rounds `[3000,1000,1000,2000,2000,2000]`, final 14k and matched real-only control. Ordinary 14-round/30k is a separate duration study. No extra alpha training-loss mask; confidence in the final fusion affects observation correction/fusion rather than reconstruction-loss masking.

Use [experiment.py](../../../scripts/part3/experiment.py) with the correct source/config-bound CPU receipt and external resources. See [reproducibility](../../../docs/REPRODUCIBILITY.md) and the [latest Part3 report](../../../reports/part3/report.md). Old helper versions remain only where required by shared imports and frozen-source comparison. Agentic has no completed quality result in this release.
