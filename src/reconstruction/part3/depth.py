"""Prepare reference depths with the existing local DA3 model (Python 3.11).

Only registered sparse RGB and i3dgs-estimated cameras condition DA3. Its
official alignment puts depth in the estimated camera-translation scale;
no metric/GT scale is introduced. All views in a scene are inferred together.
"""
from __future__ import annotations

from reconstruction.common.resources import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .protocol import ROOT, sha256, verify_training_package, write_json, submitted_cpu_preflight


def prepare_depths(prepared):
    start = time.perf_counter()
    prepared = Path(prepared)
    manifest = verify_training_package(prepared)
    receipt = submitted_cpu_preflight(prepared, manifest["dataset"])
    output = prepared / "reference_depths"
    output.mkdir(exist_ok=False)
    dependency = ROOT / "third_party/depth_anything_3"
    weights = resource("weights.i3dgs_da3")
    sys.path.insert(0, str(dependency / "src"))
    from depth_anything_3.api import DepthAnything3

    cameras = manifest["cameras"]
    model = DepthAnything3.from_pretrained(str(weights), local_files_only=True).to("cuda").eval()
    with torch.inference_mode():
        prediction = model.inference(
            image=[row["image"] for row in cameras],
            extrinsics=np.linalg.inv(np.asarray([row["c2w"] for row in cameras], dtype=np.float32)),
            intrinsics=np.asarray([row["K"] for row in cameras], dtype=np.float32),
            align_to_input_ext_scale=True, infer_gs=False, process_res=504,
            process_res_method="upper_bound_resize", export_dir=None,
        )
    records = {}
    for index, row in enumerate(cameras):
        depth = torch.as_tensor(prediction.depth[index], dtype=torch.float32)[None, None]
        if not torch.isfinite(depth).all() or torch.any(depth <= 0):
            raise ValueError(f"Invalid DA3 depth: {row['name']}")
        depth = F.interpolate(depth, size=(manifest["height"], manifest["width"]), mode="bilinear", align_corners=False)[0, 0].numpy()
        file = output / (Path(row["name"]).stem + ".npy")
        np.save(file, depth)
        records[row["name"]] = {"sha256": sha256(file), "min": float(depth.min()), "max": float(depth.max())}
    torch.cuda.synchronize()
    write_json(output / "provenance.json", {"model": "Depth Anything 3 Base", "weights_sha256": receipt["depth_weights_sha256"],
               "training_sha256": sha256(prepared / "training.json"), "scale": "aligned by DA3 official API to supplied i3dgs-estimated sparse extrinsics",
               "reference_pose_or_K_used": False, "images": records,
               "preparation_seconds": time.perf_counter() - start})
    return records
