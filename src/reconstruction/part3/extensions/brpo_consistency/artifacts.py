"""Independent fusion evidence audit; no modification to baseline auditing."""
from pathlib import Path

import numpy as np
from PIL import Image

from ...artifacts import verify_generated_views as verify_base_views
from ...protocol import read_json, sha256, validate_pose, view_selection_mode, round_end_steps
from ...views import select_official_views
from ...view_targets import validate_target_plan
from ...supervision import pseudo_supervision_mode
from .geometry import splat_reference_depth, nearest_depth_union, overlap_confidence, camera_spacing, fuse_residuals
from .matcher import verify_correspondences, confidence_mask


def verify_generated_views(views, training, folder=None, mode="whole_image", expected_views=None, cfg=None):
    verify_base_views(views, training, folder, mode, expected_views)
    if cfg is None:
        raise ValueError("Fusion audit requires its explicit configuration")
    options = cfg["consistency_fusion"]
    real = {row["name"]: row for row in training["cameras"]}
    width, height = training["width"], training["height"]
    spacing = camera_spacing(training["cameras"])
    for row in views:
        folder = Path(folder) if folder is not None else Path(row["image"]).parent
        identity = row["id"]
        fusion = row["fusion"]
        names = fusion["reference_names"]
        if len(names) != 2 or len(set(names)) != 2 or any(name not in real for name in names) or names[0] != row["reference_name"]:
            raise ValueError("Fusion references must be distinct real sparse training cameras")
        if fusion["reference_image_sha256"] != [real[name]["sha256"] for name in names]:
            raise ValueError("Fusion uses different real reference RGB")
        if fusion.get("alpha_loss_mask") is not False or fusion.get("matcher") != options["matcher"] or fusion.get("version") != options["version"]:
            raise ValueError("Unexpected fusion algorithm")
        if options["matcher"] == "mast3r":
            from .mast3r import SOURCE_COMMITS, REVISION, WEIGHT_SHA256, CONFIG_SHA256
            expected_identity = dict(source_commits=SOURCE_COMMITS, revision=REVISION,
                                     files_sha256={"config.json":CONFIG_SHA256, "model.safetensors":WEIGHT_SHA256})
            if fusion.get("matcher_identity") != expected_identity or fusion.get("matcher_options") != {
                    k:options[k] for k in ("image_size", "reciprocal_stride", "border", "block_size")}:
                raise ValueError("Different MASt3R checkpoint or matching configuration")
            pairs = fusion.get("pair_metadata", [])
            if len(pairs) != 2 or [p.get("reference_name") for p in pairs] != names:
                raise ValueError("Missing dual-reference MASt3R pair metadata")
            if any(p.get("descriptor") != "desc24" or p.get("distance") != "dot" or p.get("amp") is not False for p in pairs):
                raise ValueError("Different MASt3R correspondence algorithm")
        expected_files = {identity+suffix for suffix in (
            "_before.png", "_restored.png", "_reference.png", "_reference_1.png",
            "_reference_depth_0.npy", "_reference_depth_1.npy", "_candidate_0.png", "_candidate_1.png",
            "_matches_0.npz", "_matches_1.npz", "_confidence.npy", "_fusion_evidence.npz",
            "_confidence.png", "_confidence_overlay.png")}
        if set(fusion["evidence"]) != expected_files:
            raise ValueError("Incomplete fusion evidence")
        for name, digest in fusion["evidence"].items():
            if Path(name).name != name or sha256(folder/name) != digest:
                raise ValueError("Modified or unsafe fusion evidence: "+name)
        confidence_path = folder/(identity+"_confidence.npy")
        if Path(row["confidence_file"]).resolve() != confidence_path.resolve() or sha256(confidence_path) != row["confidence_sha256"]:
            raise ValueError("Different training confidence file")
        depths = [np.load(folder/(identity+f"_reference_depth_{j}.npy")) for j in (0, 1)]
        target_depth = nearest_depth_union([splat_reference_depth(real[name], depth, row, width, height) for name, depth in zip(names, depths)])
        scores, supports = [], []
        with np.load(folder/(identity+"_fusion_evidence.npz")) as evidence:
            if not np.allclose(evidence["independent_target_depth"], target_depth, rtol=0, atol=1e-6):
                raise ValueError("Independent target depth was not derived from real references")
            for j, side in enumerate(("left", "right")):
                score, visible = overlap_confidence(row, target_depth, real[names[j]], depths[j],
                              options["depth_tolerance"], spacing*options["translation_tau_spacing"])
                if not np.allclose(score, evidence["score_"+side], atol=1e-7, rtol=0) or not np.array_equal(visible, evidence["visible_"+side]):
                    raise ValueError("Fusion overlap evidence differs")
                scores.append(score)
                with np.load(folder/(identity+f"_matches_{j}.npz")) as matches:
                    if options["matcher"] == "mast3r" and fusion["pair_metadata"][j]["retained_matches"] != len(matches["query_xy"]):
                        raise ValueError("MASt3R pair count differs from saved matches")
                    support, stats, _ = verify_correspondences(matches["query_xy"], matches["reference_xy"], row, real[names[j]],
                        target_depth, depths[j], visible, options["reprojection_px_256"]*max(width, height)/256,
                        options["depth_tolerance"], round(options["support_radius_256"]*max(width, height)/256))
                if stats != fusion["match_stats"][j] or not np.array_equal(support, evidence["support_"+side]):
                    raise ValueError("Correspondence verification evidence differs")
                supports.append(support)
            weights = (evidence["weight_left"].copy(), evidence["weight_right"].copy())
        confidence = np.load(confidence_path)
        if not np.array_equal(confidence, confidence_mask(*supports)) or not np.isin(confidence, [0, .5, 1]).all():
            raise ValueError("Confidence does not follow dual-reference evidence")
        rejected = options["supervision"] == "confidence" and not bool(confidence.any())
        if row["rejected"] != rejected or row["no_verified_support"] != (not bool(confidence.any())) or not np.isclose(row["confidence_mean"], confidence.mean(), atol=1e-8) or not np.isclose(row["confidence_coverage"], (confidence > 0).mean(), atol=1e-8):
            raise ValueError("Incorrect fusion rejection/coverage record")
        rgb = lambda suffix: np.asarray(Image.open(folder/(identity+suffix)).convert("RGB"), dtype=np.float32)/255
        fused, a, b = fuse_residuals(rgb("_before.png"), rgb("_candidate_0.png"), rgb("_candidate_1.png"), *scores)
        if not all(np.allclose(x, y, atol=1e-7, rtol=0) for x, y in zip(weights, (a, b))):
            raise ValueError("Incorrect residual fusion weights")
        if not np.allclose(rgb("_restored.png"), fused, atol=0.51/255, rtol=0):
            raise ValueError("Training target is not the documented residual fusion")


def audit_extension(run):
    run = Path(run)
    cfg, training = read_json(run/"config.json"), read_json(run/"training_manifest.json")
    # Structural/checkpoint audit is isolated in our copied baseline routine.
    stages = audit_completed_run(run)
    rounds = []
    for i in range(1, cfg["rounds"]+1):
        rows = read_json(run/f"round_{i}/generated_views.json")["views"]
        rounds.append(dict(round=i, views=len(rows), rejected_views=sum(row["rejected"] for row in rows),
                           no_verified_support_views=sum(row["no_verified_support"] for row in rows),
                           mean_confidence=float(np.mean([row["confidence_mean"] for row in rows]))))
    return dict(stages=stages, rounds=rounds, interpretation="all-rejected rounds are reported as fusion failures, not hidden or rerun")


# Baseline structural audit retained independently; only complete rejection
# is additionally permitted and recorded for this exploratory experiment.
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
        if records[f"R{i}"].get("pseudo_updates", 0) < 1 and records[f"R{i}"].get("fusion_outcome") != "all_rejected":
            raise ValueError("No generated observations were fused")
        verify_generated_views(views, training, folder, mode=pseudo_supervision_mode(cfg), expected_views=expected_views, cfg=cfg)
        previous_views = selected["views"]
        for view in views:
            for suffix in ("before", "reference", "after_reconstruction"):
                if not (folder / f"{view['id']}_{suffix}.png").is_file():
                    raise ValueError("Missing round visualization evidence")
    return list(expected)
