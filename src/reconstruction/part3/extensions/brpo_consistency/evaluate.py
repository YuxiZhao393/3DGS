"""Post-hoc reference-only evaluation. Never imported by the training pipeline."""
from __future__ import annotations

from reconstruction.common.resources import resource
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ...engine import Scene, image_tensor, ssim
from ...protocol import ROOT, read_json, write_json, sha256, view_selection_mode
from .artifacts import audit_completed_run
from ...view_targets import load_reference_module


def evaluate(run):
    """Keep reconstruction completion distinct from evaluation completion."""
    import time
    import traceback
    run = Path(run).resolve()
    if (run / "evaluation").exists():
        raise FileExistsError("Evaluation already exists; refusing to replace scores")
    marker = run / "evaluation_status.json"
    write_json(marker, {"status": "running"})
    start = time.perf_counter()
    try:
        result = _evaluate(run)
        write_json(marker, {"status": "completed", "evaluation_seconds": time.perf_counter() - start, "stages": [row["stage"] for row in result]})
        return result
    except BaseException as exc:
        write_json(marker, {"status": "failed", "error": str(exc), "traceback": traceback.format_exc(), "evaluation_seconds": time.perf_counter() - start})
        raise


def _evaluate(run):
    import lpips

    run = Path(run).resolve()
    stages = audit_completed_run(run)
    status = read_json(run / "status.json")
    if status.get("status") != "completed" or status.get("rounds_completed", 0) < 2:
        raise RuntimeError("Only evaluate a completed two-round reconstruction")
    if (run / "evaluation").exists():
        raise FileExistsError("Evaluation already exists; refusing to replace scores")
    training = read_json(run / "training_manifest.json")
    cfg = read_json(run / "config.json")
    base = resource("part3.part2_root")
    # Isolated reference loader: this module is reached after reconstruction.
    module = load_reference_module()
    names, reference, reference_meta = module.reference(training["dataset"])
    by_name = dict(zip(names, reference))
    cameras = training["cameras"]
    estimated = np.asarray([row["c2w"] for row in cameras])
    anchors = np.asarray([by_name[row["name"]] for row in cameras])
    if view_selection_mode(cfg) == "geoquery_official":
        # Exactly the CPU-prepared transform used for camera planning, not a
        # fresh alignment fitted to generated views or test-camera centers.
        plan = read_json(run / "view_targets.json")
        if plan["reference"] != reference_meta:
            raise ValueError("Reference camera source changed since target preparation")
        alignment = plan["alignment"]
        scale, rotation, translation, singular = (alignment["scale"], np.asarray(alignment["rotation"]),
                                                  np.asarray(alignment["translation"]), np.asarray(alignment["singular_values"]))
    else:
        scale, rotation, translation, singular = module.umeyama(estimated[:, :3, 3], anchors[:, :3, 3])
    split = read_json(base / "data" / training["dataset"] / "manifest.json")
    if split["test_names"] != training["excluded_test_names"]:
        raise ValueError("Test identity changed")
    test_cameras = []
    for name in split["test_names"]:
        pose = by_name[name].copy()
        pose[:3, :3] = rotation.T @ pose[:3, :3]
        pose[:3, 3] = rotation.T @ (pose[:3, 3] - translation) / scale
        image = base / "data" / training["dataset"] / "evaluation/images" / name
        if sha256(image) != split["hashes"][name]["prepared_sha256"]:
            raise ValueError("Test image changed")
        test_cameras.append({"name": name, "c2w": pose.tolist(), "K": split["K"], "image": str(image)})
    output = run / "evaluation"
    output.mkdir()
    write_json(output / "protocol.json", {"alignment": {"scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(), "singular_values": singular.tolist()},
               "alignment_anchors": [row["name"] for row in cameras], "test_names": split["test_names"], "reference": reference_meta,
               "scope": "one proper Sim3 from unchanged real sparse train cameras, fixed across all stages; no per-test pose/exposure fit",
               "view_selection": view_selection_mode(cfg),
               "known_target_camera_poses_used_in_reconstruction": view_selection_mode(cfg) == "geoquery_official",
               "test_rgb_used_for_training": False,
               "SSIM": "standard 3DGS Gaussian window 11 sigma1.5, zero padding", "LPIPS": "VGG normalize=True, float RGB",
               "geometry": "opacity coverage proxy only, no GT surface completeness"})
    metric = lpips.LPIPS(net="vgg").cuda().eval()
    prepared = Path(read_json(run / "provenance.json")["prepared"])
    arrays = dict(np.load(prepared / "initial_splats.npz"))
    summary = []
    for stage in stages:
        scene = Scene(arrays, cameras, cfg)
        scene.load(run / stage / "model.pt", restore_rng=False)
        expected_step = next(row["step"] for row in status["stages"] if row["stage"] == stage)
        if scene.step != expected_step:
            raise ValueError("Actual checkpoint step differs from recorded stage")
        stage_dir = output / stage
        stage_dir.mkdir()
        per_view = []
        with torch.inference_mode():
            for row in test_cameras:
                image, alpha, _ = scene.render(row, training["width"], training["height"])
                if not torch.isfinite(image).all() or not torch.isfinite(alpha).all():
                    raise FloatingPointError("Nonfinite evaluation rendering before clamping")
                image = image[0, ..., :3].clamp(0, 1)
                target = image_tensor(row["image"])
                a, b = image.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
                values = {"name": row["name"], "PSNR": float(-10 * torch.log10((image - target).square().mean().clamp_min(1e-12))),
                          "SSIM": float(ssim(a, b)), "LPIPS": float(metric(a, b, normalize=True)),
                          "opacity_coverage_0.5": float((alpha > 0.5).float().mean())}
                if not all(np.isfinite(v) for k, v in values.items() if k != "name"):
                    raise FloatingPointError(f"Nonfinite evaluation metric: {stage}/{row['name']}")
                per_view.append(values)
                Image.fromarray(np.round(image.cpu().numpy() * 255).astype(np.uint8)).save(stage_dir / row["name"])
        with (stage_dir / "per_view.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(per_view[0]))
            writer.writeheader(); writer.writerows(per_view)
        aggregate = {"stage": stage, "step": scene.step, "test_views": len(per_view), "gaussians": len(scene.splats["means"]),
                     **{key: float(np.mean([row[key] for row in per_view])) for key in per_view[0] if key != "name"}}
        write_json(stage_dir / "metrics.json", aggregate)
        summary.append(aggregate)
        del scene
        torch.cuda.empty_cache()
    with (output / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    write_json(output / "metrics.json", summary)
    make_visualizations(run, summary, test_cameras)
    return summary


def make_visualizations(run, summary, test_cameras):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = run / "evaluation"
    main = [row for row in summary if row["stage"].startswith("R")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric in zip(axes, ("PSNR", "SSIM", "LPIPS")):
        ax.plot([row["stage"] for row in main], [row[metric] for row in main], "o-", label="GeoQuery loop")
        controls = [row for row in summary if row["stage"].startswith("control")]
        if controls:
            ax.plot(["R0"] + [row["stage"].replace("control_", "") for row in controls], [main[0][metric]] + [row[metric] for row in controls], "s--", label="Real-only")
        ax.set_title(metric + (" (lower is better)" if metric == "LPIPS" else " (higher is better)")); ax.grid(alpha=.3)
    axes[0].legend(); fig.tight_layout(); fig.savefig(output / "round_metrics.png", dpi=160); plt.close(fig)
    stages = ["R0"] + [row["stage"] for row in summary if row["stage"].startswith("control_R")] + [row["stage"] for row in main if row["stage"] != "R0"]
    for index in np.unique(np.linspace(0, len(test_cameras) - 1, min(3, len(test_cameras))).round().astype(int)):
        test = test_cameras[index]
        fig, axes = plt.subplots(2, len(stages) + 1, figsize=(3 * (len(stages) + 1), 6))
        sources = [("GT", Path(test["image"]))] + [(stage, output / stage / test["name"]) for stage in stages]
        for col, (title, source) in enumerate(sources):
            image = np.asarray(Image.open(source)); h, w = image.shape[:2]
            axes[0, col].imshow(image); axes[0, col].set_title(title)
            axes[1, col].imshow(image[h//4:3*h//4, w//4:3*w//4]); axes[1, col].set_title("Fixed center crop")
            axes[0, col].axis("off"); axes[1, col].axis("off")
        fig.tight_layout(); fig.savefig(output / (Path(test["name"]).stem + "_comparison.png"), dpi=130); plt.close(fig)
    # All selected poses are in the estimated frame; plotting never changes them.
    manifest = read_json(run / "training_manifest.json")
    centers = np.asarray([row["c2w"] for row in manifest["cameras"]])[:, :3, 3]
    fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.plot(*centers.T, "ko-", label="Real sparse estimated cameras")
    cfg = read_json(run / "config.json")
    for index in range(1, cfg["rounds"] + 1):
        poses = read_json(run / f"round_{index}/selected_views.json")["views"]
        points = np.asarray([row["c2w"] for row in poses])[:, :3, 3]
        ax.scatter(*points.T, label=f"Generated round {index}")
    ax.legend(); ax.set_title("View selection (estimated scene units)"); fig.tight_layout(); fig.savefig(output / "selected_views.png", dpi=160); plt.close(fig)
    for index in range(1, cfg["rounds"] + 1):
        folder = run / f"round_{index}"
        views = read_json(folder / "generated_views.json")["views"]
        fig, axes = plt.subplots(len(views), 4, figsize=(12, 3 * len(views)), squeeze=False)
        for row_index, view in enumerate(views):
            for col, (suffix, title) in enumerate((("reference", "Real sparse reference"), ("before", "Before restoration"), ("restored", "GeoQuery pseudo view"), ("after_reconstruction", "Updated 3DGS rendering"))):
                axes[row_index, col].imshow(Image.open(folder / (view["id"] + "_" + suffix + ".png")))
                axes[row_index, col].set_title(title); axes[row_index, col].axis("off")
        fig.tight_layout(); fig.savefig(output / f"round_{index}_generation_and_feedback.png", dpi=140); plt.close(fig)
    # Plot real/pseudo L1 separately: their weighted total loss scales differ.
    import json
    logs = [run / "warmup_loss.jsonl"] + [run / f"round_{i}/loss.jsonl" for i in range(1, cfg["rounds"] + 1)]
    rows = [json.loads(line) for file in logs for line in file.read_text().splitlines() if line]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for generated, ax in zip((False, True), axes):
        values = [row for row in rows if row["generated"] == generated]
        if values:
            ax.plot([row["step"] for row in values], [row["L1"] for row in values], ".-", linewidth=.7)
        ax.set_title("Pseudo-view L1" if generated else "Real sparse-view L1")
        ax.set_xlabel("Gaussian optimization step"); ax.set_ylabel("Unweighted RGB L1"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(output / "training_L1.png", dpi=150); plt.close(fig)
