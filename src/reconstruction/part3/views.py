"""Train-camera-only interpolation, overlap filtering and round provenance."""
from __future__ import annotations

import importlib.util
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .protocol import ROOT, validate_pose
from .view_targets import estimated_to_reference, reference_to_estimated


@lru_cache(maxsize=1)
def official_interpolator():
    """Use upstream movement/matching, with only acos roundoff clamping.

    The released pose-distance function can feed 1+epsilon to arccos for
    identical rotations. This occurs on our real trajectories and corrupts
    argmin matching with NaNs. The mathematical metric remains unchanged.
    """
    path = ROOT / "third_party/GeoQuery/examples_geoquery/utils.py"
    spec = importlib.util.spec_from_file_location("part3_official_pose_interpolator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class FinitePoseDistance(module.CameraPoseInterpolator):
        def compute_pose_distance(self, pose1, pose2):
            translation = np.linalg.norm(pose1[:3, 3] - pose2[:3, 3])
            q1 = Rotation.from_matrix(pose1[:3, :3]).as_quat()
            q2 = Rotation.from_matrix(pose2[:3, :3]).as_quat()
            if np.dot(q1, q2) < 0:
                q2 = -q2
            cosine = 2 * np.dot(q1, q2)**2 - 1
            rotation = np.arccos(np.clip(cosine, -1.0, 1.0))
            return self.translation_weight * translation + self.rotation_weight * rotation

    return FinitePoseDistance(rotation_weight=1.0, translation_weight=1.0)


def select_official_views(cameras, plan, round_index, previous_views=None, distance=0.5):
    if round_index < 1 or (round_index == 1 and previous_views is not None):
        raise ValueError("Invalid official view-selection round/state")
    alignment = plan["alignment"]
    real_poses = np.stack([estimated_to_reference(c["c2w"], alignment) for c in cameras])
    target_poses = np.stack([validate_pose(c["reference_c2w"]) for c in plan["targets"]])
    if round_index == 1:
        current = real_poses
        current_names = [c["name"] for c in cameras]
    else:
        if not previous_views or [v["target_name"] for v in previous_views] != [v["name"] for v in plan["targets"]]:
            raise ValueError("Previous official round is missing or has different targets")
        current = np.stack([validate_pose(v["planning_c2w"]) for v in previous_views])
        current_names = [v["id"] for v in previous_views]
    interpolator = official_interpolator()
    # These are the exact calls made by upstream refine_novel_views.
    starts = interpolator.find_nearest_assignments(current, target_poses)
    novel = interpolator.shift_poses(current, target_poses, distance=distance)
    refs = interpolator.find_nearest_assignments(real_poses, novel)
    views = []
    for i, (pose, reference_id, start_id) in enumerate(zip(novel, refs, starts)):
        validate_pose(pose)
        reference = cameras[int(reference_id)]
        views.append(dict(id=f"r{round_index}_target{i:03d}", selection_policy="geoquery_official",
                          target_name=plan["targets"][i]["name"], target_index=i,
                          reference_name=reference["name"], K=reference["K"],
                          c2w=reference_to_estimated(pose, alignment).tolist(), planning_c2w=pose.tolist(),
                          start_name=current_names[int(start_id)], start_planning_c2w=current[int(start_id)].tolist(),
                          shift_distance=distance, distance_units=plan["distance_units"],
                          target_reached=bool(np.allclose(pose, target_poses[i], atol=1e-8, rtol=0))))
    return views, dict(policy="geoquery_official", target_count=len(target_poses), selected=len(views),
                       upstream="CameraPoseInterpolator.shift_poses + find_nearest_assignments",
                       target_source="fixed held-out reference camera poses; no target RGB",
                       planning_frame=plan["planning_frame"], shift_distance=distance,
                       distance_units=plan["distance_units"], reference_candidates="all registered real sparse training cameras",
                       reference_metric="translation Euclidean distance + rotation angle, upstream weights 1/1",
                       numerical_compatibility="clip rotation cosine into [-1,1] before acos; upstream selection/movement retained",
                       custom_rotation_overlap_filters_used=False, view_count_cap_used=False)


def interpolate_pose(a, b, t):
    if not 0 < t < 1:
        raise ValueError("Only interior interpolation is allowed")
    a, b = validate_pose(a), validate_pose(b)
    result = np.eye(4)
    result[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))([t]).as_matrix()[0]
    result[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
    return validate_pose(result, tolerance=1e-6)


def project_overlap(depth, K, source_pose, target_pose, stride=8):
    """Fraction of valid source depth samples projected inside the target image.

    A frustum-overlap proxy only: no target-depth occlusion or ground-truth query.
    """
    h, w = depth.shape
    y, x = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride].reshape(-1)
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < 8:
        return 0.0
    pixels = np.stack([x.ravel()[valid], y.ravel()[valid], np.ones(valid.sum())])
    camera = np.linalg.inv(np.asarray(K)) @ pixels * z[valid]
    target = (np.linalg.inv(target_pose) @ source_pose @ np.vstack([camera, np.ones(camera.shape[1])]))[:3]
    projection = np.asarray(K) @ target
    uv = projection[:2] / np.maximum(projection[2:3], 1e-9)
    inside = (target[2] > 0) & (uv[0] >= 0) & (uv[0] <= w - 1) & (uv[1] >= 0) & (uv[1] <= h - 1)
    return float(inside.mean())


def select_views(cameras, round_index, count, depth_provider, min_overlap=0.25, max_rotation_degrees=45, input_names=None):
    """Round 1 midpoints; later rounds distinct dyadic interpolation positions."""
    if round_index < 1:
        raise ValueError("Round index starts at one")
    # R1: 1/2, R2: 1/4,3/4, R3: 1/8,3/8,5/8,7/8 ...
    fractions = [(2 * i + 1) / 2 ** round_index for i in range(2 ** (round_index - 1))]
    candidates, rejected = [], []
    input_order = {name: index for index, name in enumerate(input_names or [])}
    for pair, (left, right) in enumerate(zip(cameras[:-1], cameras[1:])):
        a, b = np.asarray(left["c2w"]), np.asarray(right["c2w"])
        angle = float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))
        for fraction in fractions:
            name = f"r{round_index}_pair{pair:03d}_t{fraction:.6f}"
            pose = interpolate_pose(a, b, fraction)
            if angle > max_rotation_degrees:
                rejected.append({"id": name, "reason": "rotation_gap", "degrees": angle})
                continue
            refs = [left, right] if fraction <= 0.5 else [right, left]
            best = None
            for ref in refs:
                overlap = project_overlap(depth_provider(ref), ref["K"], np.asarray(ref["c2w"]), pose)
                if best is None or overlap > best[0]:
                    best = (overlap, ref)
            if best[0] < min_overlap:
                rejected.append({"id": name, "reason": "insufficient_projected_overlap", "overlap": best[0]})
                continue
            candidates.append({"id": name, "c2w": pose.tolist(), "K": best[1]["K"], "reference_name": best[1]["name"],
                               "endpoints": [left["name"], right["name"]], "t": fraction, "projected_overlap": best[0], "pair": pair,
                               "endpoint_rotation_degrees": angle,
                               "endpoint_translation_distance": float(np.linalg.norm(b[:3, 3] - a[:3, 3])),
                               "sparse_input_index_gap": abs(input_order[right["name"]] - input_order[left["name"]])
                               if left["name"] in input_order and right["name"] in input_order else None})
    if not candidates:
        raise RuntimeError("No valid interpolation views; cannot claim a generation round completed")
    # Even coverage of eligible trajectory segments; never use held-out scores.
    ids = np.unique(np.linspace(0, len(candidates) - 1, min(count, len(candidates))).round().astype(int))
    return [candidates[i] for i in ids], {"eligible": len(candidates), "requested": count, "selected": len(ids), "rejected": rejected,
                                        "selection_uses": "estimated real sparse cameras and current rendered depth only",
                                        "projected_overlap_definition": "Fraction of valid source-depth samples inside target image; not target coverage or occlusion consistency",
                                        "translation_units": "estimated scene units, not guaranteed metric distance",
                                        "sparse_input_index_gap_definition": "Distance in the fixed sparse input list, not raw video frame count",
                                        "coverage_used_for_selection": False}
