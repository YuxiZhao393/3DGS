"""CPU preparation of known target poses; never opens held-out RGB images.

Only registered real training camera centers fit the proper Sim3. Planning
uses the reference frame (the official runner's --no-normalize-world-space
convention); rendering keeps the original i3dgs frame and estimated K.
"""
from reconstruction.common.resources import resource, optional_resource
import importlib.util
import sys
from pathlib import Path

import numpy as np

from .protocol import ROOT, read_json, write_json, sha256, validate_pose


def load_reference_module():
    source = ROOT / "src/reconstruction/part2/drivers/course"
    loader_spec = importlib.util.spec_from_file_location("part3_reference_colmap_loader", source / "colmap_loader.py")
    loader = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(loader)
    reference_source = (ROOT/"src/reconstruction/part3/adapters/portable_reference.py"
                        if optional_resource("part3.reference_directory") else source/"pose_reference.py")
    spec = importlib.util.spec_from_file_location("part3_pose_reference", reference_source)
    module = importlib.util.module_from_spec(spec)
    # GeoQuery has a different module with the same colmap_loader name.
    # Bind only during this import and restore the caller's module namespace.
    previous = sys.modules.get("colmap_loader")
    sys.modules["colmap_loader"] = loader
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("colmap_loader", None)
        else:
            sys.modules["colmap_loader"] = previous
    module.ROOT = resource("part3.raw_asset_root")
    return module


def estimated_to_reference(pose, alignment):
    pose = validate_pose(pose)
    r, t, s = np.asarray(alignment["rotation"]), np.asarray(alignment["translation"]), alignment["scale"]
    result = np.eye(4)
    result[:3, :3] = r @ pose[:3, :3]
    result[:3, 3] = s * (r @ pose[:3, 3]) + t
    return validate_pose(result)


def reference_to_estimated(pose, alignment):
    pose = validate_pose(pose)
    r, t, s = np.asarray(alignment["rotation"]), np.asarray(alignment["translation"]), alignment["scale"]
    result = np.eye(4)
    result[:3, :3] = r.T @ pose[:3, :3]
    result[:3, 3] = r.T @ (pose[:3, 3] - t) / s
    return validate_pose(result)


def build_target_plan(training, names, poses, reference_meta, training_sha256):
    if len(names) != len(poses) or len(set(names)) != len(names):
        raise ValueError("Duplicate or missing reference camera identities")
    by_name = {name: validate_pose(pose) for name, pose in zip(names, poses)}
    target_names = training["excluded_test_names"]
    if not target_names or len(set(target_names)) != len(target_names):
        raise ValueError("Empty or duplicate target camera identities")
    real = training["cameras"]
    if set(target_names) & {c["name"] for c in real}:
        raise ValueError("Target and real training cameras overlap")
    module = load_reference_module()
    centers = np.asarray([c["c2w"] for c in real])[:, :3, 3]
    anchors = np.asarray([by_name[c["name"]] for c in real])[:, :3, 3]
    scale, rotation, translation, singular = module.umeyama(centers, anchors)
    alignment = dict(scale=scale, rotation=rotation.tolist(), translation=translation.tolist(),
                     singular_values=singular.tolist(), anchors=[c["name"] for c in real],
                     direction="reference_position = scale * rotation @ estimated_position + translation")
    targets = [{"name": name, "reference_c2w": by_name[name].tolist(),
                "c2w": reference_to_estimated(by_name[name], alignment).tolist()} for name in target_names]
    return dict(schema=1, dataset=training["dataset"], policy="geoquery_official",
                training_sha256=training_sha256, alignment=alignment, targets=targets,
                reference=reference_meta, known_target_poses_used=True, target_rgb_used=False,
                target_intrinsics_source="i3dgs estimated shared K, unchanged; reference K not imported",
                planning_frame="reference world frame, no additional normalization",
                distance_units=reference_meta["units"],
                alignment_scope="registered real sparse train centers only; target centers never fit alignment")


def prepare_target_plan(prepared, output=None):
    prepared = Path(prepared)
    output = Path(output) if output is not None else prepared / "view_targets.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing target plan")
    training = read_json(prepared / "training.json")
    module = load_reference_module()
    names, poses, meta = module.reference(training["dataset"])
    plan = build_target_plan(training, names, poses, meta, sha256(prepared / "training.json"))
    write_json(output, plan)
    return plan


def validate_target_plan(plan, training, training_sha256):
    if plan["dataset"] != training["dataset"] or plan["training_sha256"] != training_sha256:
        raise ValueError("Target plan does not match the prepared training cameras")
    if plan.get("policy") != "geoquery_official" or plan.get("target_rgb_used") is not False or plan.get("known_target_poses_used") is not True:
        raise ValueError("Invalid known-target-camera protocol")
    if [row["name"] for row in plan["targets"]] != training["excluded_test_names"]:
        raise ValueError("Target identities differ from the fixed held-out camera list")
    alignment = plan["alignment"]
    if alignment["anchors"] != [c["name"] for c in training["cameras"]]:
        raise ValueError("Alignment uses cameras outside the registered real training set")
    s, r, t = alignment["scale"], np.asarray(alignment["rotation"]), np.asarray(alignment["translation"])
    if not np.isfinite(s) or s <= 0 or r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("Invalid target-plan alignment")
    rotation_pose = np.eye(4); rotation_pose[:3, :3] = r; validate_pose(rotation_pose)
    for row in plan["targets"]:
        if any(key in row for key in ("image", "rgb", "image_path")):
            raise ValueError("Target planning must not contain held-out RGB paths")
        expected = reference_to_estimated(row["reference_c2w"], alignment)
        if not np.allclose(row["c2w"], expected, atol=1e-8, rtol=0):
            raise ValueError("Target pose differs from its fixed coordinate transform")
    return plan
