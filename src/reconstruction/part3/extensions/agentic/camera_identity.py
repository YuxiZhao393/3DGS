"""Camera identity constraints, independent of proposal IDs and target labels.

These are numerical equality tolerances, not a learned quality score or a
minimum useful baseline. Near duplicates are reported separately, not vetoed.
Only same-round camera + intrinsics + real-reference repeats are forbidden.
"""
import json
import math

import numpy as np


POLICY = {
    "version": 1,
    "translation_tolerance_spacing": 1e-5,
    "rotation_tolerance_degrees": 1e-3,
    "intrinsics_atol_pixels": 1e-5,
    "intrinsics_rtol": 1e-6,
    "near_translation_spacing": 0.02,
    "near_rotation_degrees": 0.5,
    "max_repair_turns": 4,
    "max_near_pairs_reported": 100,
    "scope": "same planning round; different references and later-round revisits allowed",
}


class IdentityConflict(ValueError):
    def __init__(self, phase, facts):
        self.details = {"code": "DUPLICATE_CAMERA_REFERENCE", "phase": phase,
                        "identity": facts, "policy": dict(POLICY)}
        super().__init__("Repeated physical camera/intrinsics/reference: " +
                         json.dumps(facts["duplicate_pose_reference_groups"], separators=(",", ":")))


def _label(row, index):
    return row.get("candidate_id", row.get("id", f"row:{index}"))


def _components(count, edges, labels):
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        parent[root(j)] = root(i)
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(root(i), []).append(label)
    return list(groups.values())


def identity_facts(rows, spacing):
    """Compare actual poses with scene-scale translation and SO(3) angles.

    Counts use connected components of the numerical-equality relation. Hard
    rejection is based on pair conflicts; the complete pair list is retained.
    """
    spacing = float(spacing)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Camera identity requires positive finite real-camera spacing")
    labels = [_label(row, i) for i, row in enumerate(rows)]
    if len(set(labels)) != len(labels):
        raise ValueError("Camera identity rows must have unique diagnostic IDs")
    poses, intrinsics = [], []
    for row in rows:
        pose, K = np.asarray(row["c2w"], dtype=float), np.asarray(row["K"], dtype=float)
        if pose.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(pose).all() or not np.isfinite(K).all():
            raise ValueError("Camera identity requires finite 4x4 pose and 3x3 intrinsics")
        poses.append(pose)
        intrinsics.append(K)
    pose_edges, camera_edges, pair_edges, near = [], [], [], []
    near_count = 0
    for i in range(len(rows)):
        for j in range(i):
            distance = float(np.linalg.norm(poses[i][:3, 3] - poses[j][:3, 3]) / spacing)
            rotation = poses[j][:3, :3].T @ poses[i][:3, :3]
            sine = np.linalg.norm([rotation[2, 1] - rotation[1, 2],
                                   rotation[0, 2] - rotation[2, 0],
                                   rotation[1, 0] - rotation[0, 1]]) / 2
            cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
            angle = float(np.degrees(np.arctan2(sine, cosine)))
            same_K = np.allclose(intrinsics[i], intrinsics[j],
                                 atol=POLICY["intrinsics_atol_pixels"],
                                 rtol=POLICY["intrinsics_rtol"])
            same_pose = (distance <= POLICY["translation_tolerance_spacing"] and
                         angle <= POLICY["rotation_tolerance_degrees"])
            if same_pose:
                pose_edges.append((j, i))
            if same_pose and same_K:
                camera_edges.append((j, i))
                if rows[i]["reference_name"] == rows[j]["reference_name"]:
                    pair_edges.append((j, i))
            elif (same_K and distance <= POLICY["near_translation_spacing"] and
                  angle <= POLICY["near_rotation_degrees"]):
                near_count += 1
                if len(near) < POLICY["max_near_pairs_reported"]:
                    near.append({"ids": [labels[j], labels[i]], "translation_spacing": distance,
                                 "rotation_degrees": angle,
                                 "same_reference": rows[i]["reference_name"] == rows[j]["reference_name"]})
    pose_groups = _components(len(rows), pose_edges, labels)
    camera_groups = _components(len(rows), camera_edges, labels)
    pair_groups = _components(len(rows), pair_edges, labels)
    return {"submitted_count": len(rows), "unique_pose_count": len(pose_groups),
            "unique_camera_count": len(camera_groups), "unique_camera_reference_pairs": len(pair_groups),
            "duplicate_pose_groups": [g for g in pose_groups if len(g) > 1],
            "duplicate_pose_reference_groups": [g for g in pair_groups if len(g) > 1],
            "duplicate_pairs": [[labels[i], labels[j]] for i, j in pair_edges],
            "near_duplicate_pairs": near, "near_duplicate_pair_count": near_count,
            "near_duplicate_pairs_truncated": near_count > len(near)}


def validate_proposal(rows, candidates, spacing):
    """Reject an entire conflicting batch BEFORE measurement or ID allocation."""
    facts = identity_facts(list(candidates) + list(rows), spacing)
    new_ids = {_label(row, i + len(candidates)) for i, row in enumerate(rows)}
    if any(new_ids.intersection(pair) for pair in facts["duplicate_pairs"]):
        raise IdentityConflict("propose", facts)
    return facts


def validate_selection(rows, spacing):
    facts = identity_facts(rows, spacing)
    if facts["duplicate_pairs"]:
        raise IdentityConflict("select", facts)
    return facts


def rejected_action(exc, state):
    """A bounded correction opportunity; never constructs or chooses a view."""
    result = {"accepted": False, "error": str(exc), "contact_sheets": [],
              "instruction": "Correct the reported conflict yourself; no camera is moved, removed or selected by the program."}
    if isinstance(exc, IdentityConflict):
        hard_limit = state["options"]["max_turns"] + POLICY["max_repair_turns"]
        state["turn_limit"] = min(hard_limit, max(state["turn_limit"], state["turn"] + POLICY["max_repair_turns"]))
        result.update(exc.details, candidates_unchanged=True,
                      additional_turns_remaining=state["turn_limit"] - state["turn"],
                      candidate_slots_remaining=state["budget"] * state["options"]["max_candidates_factor"] - state["proposed_count"])
    return result
