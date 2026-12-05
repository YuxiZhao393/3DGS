"""Integrity checks before pseudo supervision and before reporting a full loop."""
from pathlib import Path

import numpy as np
from PIL import Image

from .protocol import read_json, sha256, validate_pose, view_selection_mode, round_end_steps
from .views import interpolate_pose, select_official_views
from .view_targets import validate_target_plan
from .supervision import alpha_coverage, encode_alpha, pseudo_supervision_mode, read_alpha_mask


def verify_generated_views(views, training, folder=None, mode="whole_image", expected_views=None):
    if not views:
        raise ValueError("No generated observations")
    real = {row["name"]: row for row in training["cameras"]}
    expected = {row["id"]: row for row in expected_views} if expected_views is not None else None
    if expected is not None and (len(expected) != len(views) or set(expected) != {row["id"] for row in views}):
        raise ValueError("Incomplete or different official target camera set")
    seen = set()
    for view in views:
        if view["id"] in seen:
            raise ValueError("Duplicate pseudo-view id")
        seen.add(view["id"])
        image = Path(view["image"])
        if folder is not None and image.resolve().parent != Path(folder).resolve():
            raise ValueError("Pseudo-view image outside its own round")
        if sha256(image) != view["sha256"]:
            raise ValueError("Generated image changed before fusion/evaluation")
        with Image.open(image) as rgb:
            if rgb.size != (training["width"], training["height"]):
                raise ValueError("Pseudo-view image/camera size mismatch")
        if view["reference_name"] not in real:
            raise ValueError("Pseudo view uses a non-training reference camera")
        if view.get("selection_policy") == "geoquery_official" or expected is not None:
            if expected is None:
                raise ValueError("Official pseudo cameras require reconstructed selection evidence")
            record = expected[view["id"]]
            for key in ("selection_policy", "target_name", "target_index", "reference_name", "start_name", "shift_distance"):
                if view.get(key) != record.get(key):
                    raise ValueError("Official camera selection metadata mismatch")
            for key in ("c2w", "planning_c2w", "start_planning_c2w"):
                if not np.allclose(validate_pose(view[key]), record[key], atol=1e-6, rtol=0):
                    raise ValueError("Official pseudo pose differs from upstream selection")
        else:
            endpoints = view["endpoints"]
            if len(endpoints) != 2 or any(name not in real for name in endpoints):
                raise ValueError("Pseudo view uses a non-training endpoint camera")
            interpolated = interpolate_pose(real[endpoints[0]]["c2w"], real[endpoints[1]]["c2w"], view["t"])
            if not np.allclose(validate_pose(view["c2w"]), interpolated, atol=1e-6, rtol=0):
                raise ValueError("Pseudo pose differs from its documented interpolation")
        if not np.allclose(view["K"], real[view["reference_name"]]["K"], atol=1e-8, rtol=0):
            raise ValueError("Pseudo/reference K differ: shared-intrinsics GeoQuery protocol required")
        if mode == "alpha_masked" or "alpha_image" in view:
            if any(key not in view for key in ("alpha_image", "geometry", "alpha_sha256", "geometry_sha256")):
                raise ValueError("Missing pseudo alpha evidence for masked supervision")
            alpha_image, geometry = Path(view["alpha_image"]), Path(view["geometry"])
            if folder is not None and any(p.resolve().parent != Path(folder).resolve() for p in (alpha_image, geometry)):
                raise ValueError("Pseudo alpha evidence outside its own round")
            if sha256(alpha_image) != view["alpha_sha256"] or sha256(geometry) != view["geometry_sha256"]:
                raise ValueError("Pseudo alpha evidence changed before fusion/evaluation")
            read_alpha_mask(alpha_image, training["width"], training["height"], require_nonempty=mode == "alpha_masked")
            with np.load(geometry) as arrays:
                alpha = arrays["alpha"]
                with Image.open(alpha_image) as image:
                    if not np.array_equal(np.asarray(image), encode_alpha(alpha)):
                        raise ValueError("Pseudo mask does not match its saved pre-generation alpha")
                coverage = alpha_coverage(alpha)
            for key in ("target_alpha_coverage_0_5", "pseudo_mask_coverage_0_5", "alpha_threshold"):
                if not np.isclose(view[key], coverage[key], rtol=0, atol=1e-12):
                    raise ValueError("Recorded pseudo alpha coverage/threshold differs from evidence")


def audit_completed_run(run):
    run = Path(run)
    cfg, status = read_json(run / "config.json"), read_json(run / "status.json")
    training, provenance = read_json(run / "training_manifest.json"), read_json(run / "provenance.json")
    if status.get("status") != "completed" or status.get("rounds_completed") != cfg["rounds"] or cfg["rounds"] < 2:
        raise RuntimeError("Two-round reconstruction is not complete")
    if sha256(run / "training_manifest.json") != provenance["training_sha256"]:
        raise ValueError("Run training cameras or identities changed")
    official = view_selection_mode(cfg) == "geoquery_official"
    plan = None
    if official:
        if sha256(run / "view_targets.json") != provenance["target_plan_sha256"]:
            raise ValueError("Run target camera plan changed")
        plan = validate_target_plan(read_json(run / "view_targets.json"), training, provenance["training_sha256"])
    expected = {"converted": 0, "R0": cfg["warmup_steps"]}
    for i, step in enumerate(round_end_steps(cfg), 1):
        expected[f"R{i}"] = step
        if cfg["real_only_control"]:
            expected[f"control_R{i}"] = expected[f"R{i}"]
    records = {row["stage"]: row for row in status["stages"]}
    if set(records) != set(expected) or len(records) != len(status["stages"]):
        raise ValueError("Missing or duplicate reconstruction/control stage")
    for stage, step in expected.items():
        file = run / stage / "model.pt"
        if not file.is_file() or sha256(file) != records[stage]["model_sha256"]:
            raise ValueError(f"Missing or modified stage checkpoint: {stage}")
        if records[stage]["step"] != step:
            raise ValueError(f"Wrong stage step count: {stage}")
    previous_views = None
    for i in range(1, cfg["rounds"] + 1):
        folder = run / f"round_{i}"
        selected = read_json(folder / "selected_views.json")
        parent = (run / f"R{i-1}/model.pt").resolve()
        if Path(selected["source_checkpoint"]).resolve() != parent or selected["source_sha256"] != sha256(parent):
            raise ValueError(f"Round {i} did not use its immediately preceding model")
        views = read_json(folder / "generated_views.json")["views"]
        valid_count = len(views) == len(plan["targets"]) if official else 0 < len(views) <= cfg["views_per_round"]
        if not valid_count or len(views) != records[f"R{i}"]["generated_views"]:
            raise ValueError("Incomplete generation count")
        expected_views = None
        if official:
            if selected.get("test_cameras_used") is not True or selected.get("test_rgb_used") is not False:
                raise ValueError("Known-target camera/RGB usage not declared correctly")
            expected_views, _ = select_official_views(training["cameras"], plan, i, previous_views, cfg.get("official_shift_distance", .5))
        if {row["id"] for row in selected["views"]} != {row["id"] for row in views}:
            raise ValueError("Generated observations differ from selected cameras")
        for a, b in zip(sorted(selected["views"], key=lambda r: r["id"]), sorted(views, key=lambda r: r["id"])):
            if not np.allclose(a["c2w"], b["c2w"], atol=1e-6, rtol=0):
                raise ValueError("Selected/generated camera mismatch")
            if official:
                for key in ("planning_c2w", "start_planning_c2w", "target_name", "target_index", "reference_name", "start_name", "shift_distance"):
                    if a.get(key) != b.get(key):
                        raise ValueError("Selected/generated official planning state mismatch")
            if pseudo_supervision_mode(cfg) == "alpha_masked" or "alpha_image" in b:
                if a.get("alpha_source_sha256") != selected["source_sha256"] or b.get("alpha_source_sha256") != selected["source_sha256"]:
                    raise ValueError("Pseudo alpha does not refer to its parent checkpoint")
                for key in ("alpha_image", "alpha_sha256", "geometry", "geometry_sha256",
                            "target_alpha_coverage_0_5", "pseudo_mask_coverage_0_5", "alpha_threshold"):
                    if a.get(key) != b.get(key):
                        raise ValueError("Selected/generated alpha evidence mismatch")
        if records[f"R{i}"].get("pseudo_updates", 0) < 1:
            raise ValueError("No generated observations were fused")
        verify_generated_views(views, training, folder, mode=pseudo_supervision_mode(cfg), expected_views=expected_views)
        previous_views = selected["views"]
        for view in views:
            for suffix in ("before", "reference", "after_reconstruction"):
                if not (folder / f"{view['id']}_{suffix}.png").is_file():
                    raise ValueError("Missing round visualization evidence")
    return list(expected)
