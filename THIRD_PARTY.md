# Third-party sources and retained terms

The repository includes upstream source and project-specific integration copies. Each original license and file-level notice applies to its component. This release applies no replacement license to the entire mixed repository. Dataset result images and model terms are separate from source-code terms.

| Component | Recorded revision / location |
|---|---|
| Standard 3DGS | Per-experiment modified engines under `third_party/gaussian_splatting/` + `patches/part1/`; original license notices retained |
| i3dgs | `cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42`; `third_party/i3dgs/` + `patches/part2/ |
| VGGT | `a288dd0f14786c93483e45524328726ab7b1b4ce`; third_party source directory |
| VGGT-Ω | `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6`; third_party source directory |
| GeoQuery | `8439c4ffdf87783c9dbc29329c72df77ab13e01d`; [MIT license](third_party/GeoQuery/LICENSE) |
| MASt3R | `f5209afc300cec36239a7ac992263f36847bbba0`; [license](third_party/mast3r/LICENSE) |
| DUSt3R | `3cc8c88c413bb9e34c41db0e0eef99c2ee010b12`; [license](third_party/mast3r/dust3r/LICENSE) |
| CroCo | `d7de0705845239092414480bd829228723bf20de`; original license under MASt3R dependency |
| Depth Anything 3 | Supplied pinned integration; `third_party/depth_anything_3/` retains original Apache notice |
| COVER measurement code | `6e5e5ef48a59f369a821802842504668eac23325`; `third_party/cover_nbv_gym/UPSTREAM.json` |
| Qwen3.5-27B weights | ModelScope file revisions and SHA256 in `docs/environment/agent/modelscope_manifest.json`; weights excluded |

Upstream sources: [COLMAP](https://github.com/colmap/colmap), [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [VGGT](https://github.com/facebookresearch/vggt), [i3dgs](https://github.com/graphdeco-inria/i3dgs), [GeoQuery](https://github.com/Xiaoc7/GeoQuery), [MASt3R](https://github.com/naver/mast3r), [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3), [gsplat](https://github.com/nerfstudio-project/gsplat).

BRPO-inspired fusion and bounded 2D alignment are project adapters. They are not official BRPO source, a dedicated BRPO UNet, complete SPGM or a reproduction of three-dimensional non-rigid Video-to-World reconstruction. The report identifies which ideas are borrowed and which components were actually implemented.

Selected result images are retained for academic evaluation/illustration and remain subject to their source dataset terms. Full datasets, weights and course instruction PDFs are intentionally not redistributed here. No authorship or publication status is assigned to upstream work by the release.

The bundled Gaussian/i3dgs bases include the recorded project adaptations; they are not advertised as pristine upstream checkouts. Do not reapply the already-incorporated native compatibility patch. Backend profiles and exact file hashes are in `patches/`. Moving active adapter path bindings is documented separately under `patches/packaging/`; the protected historical report remains byte-identical.

Public packaging exclusions (2026-12-11): GLM generated documentation/tests; Depth Anything training split lists; XFeat notebooks and benchmark lists; Omega training sequence lists; MASt3R/GeoQuery demonstration images. These exclusions target optional upstream material, while inference sources, CUDA headers, original licenses and notices are retained. Upstream README illustration links use the recorded upstream revisions. GLM CMake includes its test directory only when that directory exists. Backend hash manifests cover the retained files.
