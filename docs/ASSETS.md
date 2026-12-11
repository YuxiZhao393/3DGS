# What is included and what remains external

The public-folder content is source, configuration, metric evidence and selected visualizations. It is intentionally not a complete environment/data/model dump.

| Included | External |
|---|---|
| All three parts' source collection and pinned dependencies | Installed Python/Conda environments and compiled CUDA extensions |
| All latest Part1/2 summary rows and available Part3 stages | Full RGB datasets and independent depth arrays |
| Exact executed configuration and provenance examples | GeoQuery, VGGT, Omega, DA3, MASt3R and Qwen weight bytes |
| Selected test renders, central crops, paired-view comparisons | Full final Gaussian PLYs and optimizer/RNG checkpoints |
| 12 small point-cloud JSON previews | Metric-aligned or anisotropic full Gaussian rendering in the browser |

The 2026-12-11 public-repository cleanup removed reports and unnecessary upstream assets; the original local experiment resources remain external. Original Part1/2 paths are retained in CSV provenance. The Part3 model inventory is [external_models_part3.json](provenance/external_models_part3.json); it indexes models in the supplied result package but does not embed them. The 55.59 GB 27B checkpoint is represented only by its ModelScope manifest and verified download receipt.

For full Part3 execution, import the old portable package's exact R0/depth/real-image resources once, plus required pretrained weights. The newer result package's PLYs are suitable for rendering but do not replace Adam/RNG states for exact continuation. Part1/2 raw/prepared data and references must likewise be restored separately. Keep these files under ignored runtime directories.

The old input/output absolute paths inside JSON are historical evidence. They are not remote credentials or working download links. Adapt deployment paths explicitly and regenerate source/config-bound CPU receipts; never copy a passed receipt onto different inputs merely to bypass validation.
