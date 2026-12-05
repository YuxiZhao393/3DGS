"""Run a pretrained foundation model and export cameras/points for 3DGS.

Inputs are independently prepared from raw images for this method. No prior
scene predictions or COLMAP calibrated images are read.
"""
from reconstruction.common.paths import asset_root, case_root
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch

from foundation_geometry import unproject, write_colmap
from vggt_policy import resize_for_model, select_global_masks

ROOT = asset_root()


def main():
    total_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Waymo-405841", "DL3DV-2", "Re10k-1"])
    parser.add_argument("method", choices=["vggt", "vggt-omega"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-frames", type=int, default=0, help="Smoke test only; use this many consecutive frames")
    parser.add_argument("--max-points", type=int, default=100000)
    args = parser.parse_args()
    if args.max_points < 1:
        raise ValueError('--max-points must be positive')
    source = args.output
    preparation = json.loads((source / "preprocessing.json").read_text())
    paths = sorted((source / "images").glob("*.png"))
    expected = preparation["input_frames"]
    if len(paths) != expected:
        raise ValueError("Fresh image coverage mismatch")
    if args.max_frames:
        if not 2 <= args.max_frames <= len(paths):
            raise ValueError("Invalid smoke-test frame count")
        # A smoke test validates the pipeline on overlapping video frames.
        # Widely spaced frames can have no shared geometry at this small count.
        paths = paths[:args.max_frames]
    checkpoint = args.checkpoint or ROOT / "checkpoints" / args.method / (
        "model.pt" if args.method == "vggt" else "vggt_omega_1b_416_reproduce.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    if (args.output / "initialization_done.json").exists() or (args.output / "sparse").exists():
        raise FileExistsError("Refusing to overwrite existing predictions")
    if not torch.cuda.is_available():
        raise RuntimeError("Run inference inside a Slurm GPU job")
    print(f'{args.method}: {args.dataset}, {len(paths)} frames, checkpoint {checkpoint.name}', flush=True)
    names, sizes = [], []
    source_hashes = {}
    for path in paths:
        names.append(path.name)
        with Image.open(path) as image:
            sizes.append(image.size)
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(sizes)) != 1:
        raise ValueError("This adapter requires shared image dimensions")
    width, height = sizes[0]
    sys.path.insert(0, str(ROOT / "vendor" / args.method))
    start = time.perf_counter()
    if args.method == "vggt":
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images_square
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        model = VGGT()
        images, _ = load_and_preprocess_images_square([str(p) for p in paths], target_size=1024)
        decode = pose_encoding_to_extri_intri
        resolution = 518
        maximum = max(width, height)
        left, top = (maximum - width) // 2, (maximum - height) // 2
        inverse_resize = np.array([[maximum / resolution, 0, -left],
                                   [0, maximum / resolution, -top], [0, 0, 1]])
        preprocessing = "official square padding to 1024, then bilinear resize to 518"
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        if not 0.5 <= height / width <= 2:
            raise ValueError("Aspect ratio requires crop-aware adaptation before Omega inference")
        model = VGGTOmega()
        images = load_and_preprocess_images([str(p) for p in paths], image_resolution=416)
        decode = encoding_to_camera
        inverse_resize = np.diag([width / images.shape[-1], height / images.shape[-2], 1.0])
        preprocessing = "official balanced resize at image_resolution=416; no crop"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    if args.method == "vggt":
        # These heads are not used by the official depth/camera export path.
        model.point_head = None
        model.track_head = None
    model = model.cuda().eval()
    images = images.cuda()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    print(f'Model ready; inputs {tuple(images.shape)}, load/preprocess {load_seconds:.2f}s', flush=True)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model_images = resize_for_model(images) if args.method == "vggt" else images
        predictions = model(model_images)
        extrinsics, intrinsics = decode(predictions["pose_enc"], model_images.shape[-2:])
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated()
    peak_reserved_bytes = torch.cuda.max_memory_reserved()
    print(f'Inference complete in {inference_seconds:.2f}s; exporting geometry', flush=True)
    start_transfer = time.perf_counter()
    extrinsics = extrinsics[0].float().cpu().numpy()
    intrinsics = intrinsics[0].float().cpu().numpy()
    depth = predictions["depth"][0, ..., 0].float().cpu().numpy()
    confidence = predictions["depth_conf"][0].float().cpu().numpy()
    processed_images = model_images.float().cpu().numpy().transpose(0, 2, 3, 1)
    del predictions, images, model_images, model
    torch.cuda.empty_cache()
    device_to_host_seconds = time.perf_counter() - start_transfer
    start = time.perf_counter()
    if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Invalid model camera prediction")
    rng = np.random.default_rng(42)
    points, colors, diagnostics = [], [], []
    selected_masks = (select_global_masks(depth, confidence, inverse_resize, width, height, args.max_points, seed=42)
                      if args.method == "vggt" else None)
    for index in range(len(paths)):
        h, w = depth[index].shape
        yy, xx = np.mgrid[:h, :w]
        original_x = inverse_resize[0, 0] * xx + inverse_resize[0, 2]
        original_y = inverse_resize[1, 1] * yy + inverse_resize[1, 2]
        valid = (np.isfinite(depth[index]) & (depth[index] > 0) & np.isfinite(confidence[index])
                 & (original_x >= 0) & (original_x < width) & (original_y >= 0) & (original_y < height))
        if args.method == "vggt":
            valid &= confidence[index] >= 2.0  # requested depth-threshold ablation; official baseline is 5
        elif valid.any():
            valid &= confidence[index] >= np.quantile(confidence[index][valid], 0.5)
        candidates = np.flatnonzero(valid)
        finite_confidence = confidence[index][np.isfinite(confidence[index])]
        diagnostics.append(dict(
            name=names[index], finite_positive_depth=int((np.isfinite(depth[index]) & (depth[index] > 0)).sum()),
            confidence_quantiles=(np.quantile(finite_confidence, [0, 0.5, 0.9, 1]).tolist()
                                  if finite_confidence.size else []),
            valid_points_before_sampling=int(len(candidates))))
        if args.method == "vggt":
            candidates = np.flatnonzero(selected_masks[index])
        else:
            quota = args.max_points // len(paths) + (index < args.max_points % len(paths))
            if len(candidates) > quota:
                candidates = rng.choice(candidates, quota, replace=False)
        diagnostics[-1]["sampled_points"] = int(len(candidates))
        y, x = np.unravel_index(candidates, (h, w))
        xyz = unproject(depth[index, y, x], intrinsics[index], extrinsics[index], np.column_stack((x, y)))
        points.append(xyz)
        colors.append(np.clip(np.rint(processed_images[index, y, x] * 255), 0, 255).astype(np.uint8))
    points, colors = np.concatenate(points), np.concatenate(colors)
    original_intrinsics = inverse_resize[None] @ intrinsics
    (args.output / "prediction_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(f'Geometry diagnostics: {len(points)} sampled points; '
          f'{sum(row["valid_points_before_sampling"] > 0 for row in diagnostics)}/{len(paths)} '
          'frames with valid points; see prediction_diagnostics.json', flush=True)
    np.savez_compressed(args.output / "predictions.npz", names=np.array(names), extrinsics=extrinsics,
                        intrinsics=original_intrinsics, depth=depth, confidence=confidence,
                        processed_intrinsics=intrinsics, inverse_resize=inverse_resize)
    write_colmap(args.output / "sparse/0", names, sizes, extrinsics, original_intrinsics, points, colors)
    manifest = dict(dataset=args.dataset, method=args.method, input_frames=len(paths),
                    train_frames=len(names) - len(names[::8]), test_frames=len(names[::8]),
                    reference_poses_used=False, camera_model="PINHOLE", smoke_test=bool(args.max_frames))
    (args.output / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output / "input_sha256.json").write_text(json.dumps(source_hashes, indent=2))
    metadata = dict(**manifest, registered_frames=len(paths), point_count=len(points),
                    model_load_and_preprocess_seconds=load_seconds, inference_seconds=inference_seconds,
                    geometry_export_seconds=time.perf_counter() - start,
                    device_to_host_seconds=device_to_host_seconds, peak_gpu_allocated_bytes=peak_bytes,
                    total_initialization_seconds=time.perf_counter() - total_start,
                    peak_gpu_reserved_bytes=peak_reserved_bytes,
                    gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                    preprocessing=preprocessing, intrinsics="predicted", bundle_adjustment=False,
                    frame_selection="first consecutive frames" if args.max_frames else "all frames",
                    confidence_filter="absolute depth_conf >=2.0 (ablation; official default is 5)" if args.method == "vggt" else "per-frame upper 50%",
                    point_sampling=(f"seed 42, official global random cap {args.max_points}" if args.method == "vggt"
                                    else f"seed 42, equal per-frame quota, maximum {args.max_points}"),
                    image_preprocessing_source="independent raw-image preprocessing in this scene; no previous experiment results read",
                    checkpoint=str(checkpoint), source=json.loads((ROOT / "vendor" / (args.method + "_source.json")).read_text()))
    (args.output / "initialization_done.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
