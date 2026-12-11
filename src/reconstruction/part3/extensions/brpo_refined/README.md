# Refined BRPO-inspired closed-loop experiments

This extension preserves the existing primary GeoQuery result as the complete
supervision target. Confidence controls branch correction and secondary fusion;
it never removes pixels from the reconstruction loss. Training uses the unchanged
whole-image L1/SSIM, sampler, loss multipliers, optimizers and densification.

Two configurations are frozen before independent test evaluation:

- `brpo_selective6`: verify the two candidates separately with full-frame MASt3R;
  blend the secondary only where both references support it and the real-reference
  photometric proxy favors it. Its maximum blend coefficient is 0.25.
- `brpo_aligned6`: additionally fit a small smooth backward image warp, limited
  to 3 pixels at resolution 256. An 80/20 real-reference correspondence split
  validates the warp, and a reference-photometry check can reject it. Unsupported
  control nodes retain identity. This is a bounded **2D observation correction**
  inspired by Video-to-World; it is not that paper's 3D non-rigid reconstruction.

The original DA3 reference depths, i3dgs cameras, target plan and exact R0 remain
unchanged. Test RGB is accessed only by the independent evaluator after training.
All six rounds generate fresh images from the immediately preceding checkpoint.
Each case includes an equal-step real-only control.

The runtime entry point is
`python -m reconstruction.part3.extensions.brpo_refined.cli run` with explicit
`--config`, `--prepared`, `--output` and `--r0-from-run`. The `evaluate --run`
command first recomputes the correction/fusion evidence, then invokes the
unchanged independent evaluator. Use `portable/runtime.sh` for the environment
and point `CV_PART3_SOURCE_ROOT` / `PYTHONPATH` at the intended frozen snapshot.

The current submission is recorded under
`operations/brpo_optimization_20261203_v1/`; results use the new unique label
`server2_brpo_opt01`. Its worker holds future original-queue cases at a boundary
and releases them after success or failure. It does not overwrite an existing run.

The success condition requires **one common variant** to exceed the existing
single-reference 14k PSNR in all three course scenes. The result tables retain
variants and PSNR/SSIM/LPIPS results, including failures. Reference-proxy gains
and successful CPU checks do not establish independent-test improvement.
