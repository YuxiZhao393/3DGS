"""Read-only extraction of estimated sparse cameras and finest hierarchy leaves.

No reference poses/K or full-view model are loaded here. All leaf attributes
are already in world coordinates. Internal hierarchy SH uses coefficient-major
layout (see i3dgs scene/hierarchy_io.py); standard exported PLY uses channel-major.
"""
from __future__ import annotations

from reconstruction.common.resources import resource
from pathlib import Path

import numpy as np
from plyfile import PlyData
from PIL import Image

from .protocol import ROOT, DATASETS, read_json, write_json, sha256, validate_pose, verify_vendor


def extract_leaves(ply_path):
    data = PlyData.read(str(ply_path))["vertex"].data
    names = data.dtype.names
    child_fields = sorted((k for k in names if k.startswith("child_")), key=lambda k: int(k[6:]))
    if not child_fields:
        raise ValueError("Expected the frozen i3dgs hierarchy format")
    children = np.column_stack([data[k] for k in child_fields])
    if np.any(children >= len(data)) or np.any(children < -1):
        raise ValueError("Hierarchy contains invalid child indices")
    mask = (children == -1).all(axis=1)
    if not mask.any():
        raise ValueError("Hierarchy has no leaves")
    d = data[mask]
    rest_fields = sorted((k for k in names if k.startswith("f_rest_")), key=lambda k: int(k[7:]))
    rest = np.column_stack([d[k] for k in rest_fields]).reshape(len(d), -1, 3)
    result = {
        "means": np.column_stack([d[k] for k in ("x", "y", "z")]),
        "scales": np.column_stack([d[f"scale_{i}"] for i in range(3)]),
        "quats": np.column_stack([d[f"rot_{i}"] for i in range(4)]),
        "opacities": d["opacity"].copy(),
        "sh0": np.column_stack([d[f"f_dc_{i}"] for i in range(3)])[:, None],
        "shN": rest,
    }
    for key, value in result.items():
        result[key] = np.ascontiguousarray(value, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite source {key}")
    if np.any(np.linalg.norm(result["quats"], axis=1) < 1e-8):
        raise ValueError("Degenerate source quaternion")
    return result, {"hierarchy_nodes": len(data), "leaves": int(mask.sum()), "internal_nodes_excluded": int((~mask).sum()), "sh_layout": "coefficient-major, RGB triplets", "quat_order": "wxyz", "scale_encoding": "log", "opacity_encoding": "logit"}


def prepare(dataset, output):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = resource("part3.part2_root")
    source = base / "runs" / dataset / "sparse/native"
    # The split manifest contains reference K too; deliberately extract names only.
    split = read_json(base / "data" / dataset / "manifest.json")
    sparse_names, test_names = split["sparse_names"], split["test_names"]
    if set(sparse_names) & set(test_names):
        raise ValueError("Sparse inputs overlap test images")
    metadata = read_json(source / "metadata.json")
    width, height = metadata["config"]["width"], metadata["config"]["height"]
    focal = float(metadata["config"]["f"])
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("Invalid estimated focal")
    K = [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
    cameras = []
    for row in metadata["keyframes"]:
        name = row["info"]["name"]
        if row["info"].get("is_test") or name in test_names or name not in sparse_names:
            raise ValueError(f"Unexpected non-sparse/test keyframe: {name}")
        image = base / "data" / dataset / "sparse/images" / name
        if Image.open(image).size != (width, height):
            raise ValueError(f"Image/camera size mismatch: {name}")
        pose = validate_pose(np.linalg.inv(np.asarray(row["Rt"], dtype=np.float64)))
        cameras.append({"name": name, "image": str(image.resolve()), "sha256": sha256(image), "c2w": pose.tolist(), "K": K})
    cameras.sort(key=lambda row: sparse_names.index(row["name"]))
    if len(cameras) < 3:
        raise ValueError("At least three estimated real cameras required")
    splats, hierarchy_info = extract_leaves(source / "hierarchy.ply")
    np.savez_compressed(output / "initial_splats.npz", **splats)
    manifest = {"schema": 1, "dataset": dataset, "width": width, "height": height,
                "cameras": cameras, "sparse_input_names": sparse_names,
                "excluded_test_names": test_names,
                "unregistered_sparse_names": [n for n in sparse_names if n not in {c['name'] for c in cameras}],
                "camera_convention": "OpenCV camera-to-world, +x right +y down +z forward",
                "intrinsics_source": "i3dgs estimated shared focal; center=(size-1)/2",
                "geometry_source": "finest leaves of frozen sparse i3dgs hierarchy; no full-view model",
                "appearance": "raw SH, no i3dgs per-camera exposure compensation",
                "baseline_warning": "Flattened gsplat R0 differs from native i3dgs adaptive hierarchy rendering; re-evaluate R0"}
    write_json(output / "training.json", manifest)
    provenance = {"geoquery": verify_vendor(), "source_model": str(source), "source_hashes": {name: sha256(source / name) for name in ("hierarchy.ply", "metadata.json")},
                  "hierarchy": hierarchy_info, "training_sha256": sha256(output / "training.json"),
                  "splats_sha256": sha256(output / "initial_splats.npz"),
                  "reference_poses_used": False, "reference_intrinsics_used": False}
    write_json(output / "provenance.json", provenance)
    return provenance
