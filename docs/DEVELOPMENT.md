# Development workflow

1. Make method changes in the matching `src/reconstruction/partN/` directory; upstream backend changes belong in a new patch/profile.
2. Add or copy an explicit case config; keep the fixed filename identities and declare changed settings.
3. Use a new output directory. Run CPU preparation before GPU allocation and execute the actual GPU task directly.
4. Independently evaluate the completed model; compare matched scene, cameras, endpoint and budget.
5. Import small tables and selected same-view images, record source/config provenance, regenerate report figures and inspect all claims.
6. Run repository integrity/camera-identity checks and inspect Git changes. Do not commit runtime resource directories.

The `tests/` checks are development tools; production GPU jobs do not call them. Existing results are experimental evidence, not expected numeric output for a packaging test.
