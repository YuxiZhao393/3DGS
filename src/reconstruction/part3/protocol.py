"""CPU-only configuration, provenance and camera conventions."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CV_PART3_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()
GEOQUERY_COMMIT = "8439c4ffdf87783c9dbc29329c72df77ab13e01d"
MIP_DATASETS = ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill")
DATASETS = ("Waymo-405841", "DL3DV-2", "Re10k-1") + MIP_DATASETS


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clear_proxies():
    for key in tuple(os.environ):
        if key.lower().endswith("_proxy"):
            os.environ.pop(key)
    os.environ.update(NO_PROXY="*", no_proxy="*")


def verify_vendor():
    vendor = ROOT / "third_party/GeoQuery"
    # Compute nodes may deny executing Git. The manifest was produced from a
    # clean, checked official checkout on the login node and is frozen with
    # each submitted source snapshot. Check the actual source bytes instead.
    code_root = Path(os.environ.get("CV_PART3_SOURCE_ROOT", ROOT)).resolve()
    manifest = read_json(code_root / "configs/part3/vendor_sha256.json")
    if manifest.get("commit") != GEOQUERY_COMMIT or not manifest.get("files"):
        raise RuntimeError("Missing or incorrect official GeoQuery source manifest")
    for name, digest in manifest["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe source manifest path")
        if sha256(vendor / relative) != digest:
            raise RuntimeError(f"Official GeoQuery file changed: {name}")
    return {"repository": "https://github.com/Xiaoc7/GeoQuery", "commit": GEOQUERY_COMMIT,
            "verification": "SHA256 of every tracked official file", "verified_files": len(manifest["files"])}


def submitted_cpu_preflight(prepared, dataset):
    """Read submission metadata; do not repeat CPU diagnostics in a GPU job."""
    receipt = read_json(Path(prepared) / "cpu_preflight.json")
    if receipt.get("passed") is not True or receipt.get("dataset") != dataset:
        raise ValueError("CPU-prepared inputs do not match this dataset")
    if receipt.get("vendor", {}).get("commit") != GEOQUERY_COMMIT:
        raise ValueError("CPU receipt refers to another GeoQuery version")
    return receipt


def validate_pose(c2w, tolerance=2e-5):
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
        raise ValueError("Camera must be a finite 4x4 camera-to-world matrix")
    if not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("Invalid homogeneous camera row")
    rotation = c2w[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance, rtol=0) or abs(np.linalg.det(rotation) - 1) > tolerance:
        raise ValueError("Camera rotation is not a proper rotation; refusing silent repair")
    return c2w


def gsplat_intrinsics(K):
    """Map integer pixel-center coordinates to gsplat's i+0.5 raster grid.

    i3dgs and GeoQuery geometry use pixel indices (0,0) for the first center.
    gsplat's CUDA raster kernel evaluates that center at (0.5,0.5). Apply
    this only at the renderer boundary, not in geometry/depth correspondence.
    """
    K = np.asarray(K, dtype=np.float64).copy()
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid pinhole intrinsics")
    if not np.allclose(K[2], [0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("Invalid homogeneous intrinsic row")
    K[:2, 2] += 0.5
    return K


def draw_training_sample(rng, real_count, pseudo_count, pseudo_probability):
    """Use an identical real-image RNG stream in both matched experiment arms."""
    real_id = rng.randrange(real_count)
    use_pseudo = rng.random() < pseudo_probability
    pseudo_draw = rng.random()  # consume even when the real-only arm has no pseudo views
    pseudo_id = min(pseudo_count - 1, int(pseudo_draw * pseudo_count)) if pseudo_count else None
    return real_id, pseudo_id, bool(pseudo_count and use_pseudo)


def view_selection_mode(cfg):
    mode = cfg.get("view_selection", "train_interpolation")
    if mode not in ("train_interpolation", "geoquery_official"):
        raise ValueError("Unknown view_selection mode")
    return mode


def round_step_counts(cfg):
    """One explicit update budget per generation/reconstruction round."""
    rounds = cfg["rounds"]
    if type(rounds) is not int or rounds < 2:
        raise ValueError("Part 3 requires at least two generation/reconstruction rounds")
    if cfg.get("round_steps") is not None:
        counts = cfg["round_steps"]
        if not isinstance(counts, list) or len(counts) != rounds or any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("round_steps must contain one positive integer per round")
        if cfg.get("steps_per_round") is not None:
            raise ValueError("Specify round_steps or steps_per_round, not both")
        return list(counts)
    count = cfg.get("steps_per_round")
    if type(count) is not int or count < 1:
        raise ValueError("Invalid steps_per_round")
    return [count] * rounds


def round_end_steps(cfg):
    step = cfg["warmup_steps"]
    ends = []
    for count in round_step_counts(cfg):
        step += count
        ends.append(step)
    return ends


def load_config(path):
    cfg = read_json(path)
    from .supervision import pseudo_supervision_mode
    pseudo_supervision_mode(cfg)
    if cfg["dataset"] not in DATASETS:
        raise ValueError("Unknown course or MipNeRF360 scene")
    if type(cfg["rounds"]) is not int or cfg["rounds"] < 2:
        raise ValueError("Part 3 requires at least two generation/reconstruction rounds")
    round_step_counts(cfg)
    for name in ("warmup_steps", "lr_decay_steps"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Invalid {name}")
    if not 0 < cfg["pseudo_probability"] < 1 or not 0 < cfg["pseudo_weight"] <= 1:
        raise ValueError("Invalid pseudo supervision settings")
    if cfg["reference_depth"] not in ("rendered", "external"):
        raise ValueError("reference_depth must be rendered or external")
    for name in ("ssim_lambda", "depth_alpha_threshold"):
        if not np.isfinite(cfg[name]) or not 0 <= cfg[name] <= 1:
            raise ValueError(f"Invalid {name}")
    if not 0 < cfg["near_plane"] < cfg["far_plane"] or not np.isfinite(cfg["far_plane"]):
        raise ValueError("Invalid clipping planes")
    if view_selection_mode(cfg) == "geoquery_official":
        if cfg.get("views_per_round") is not None or cfg.get("min_projected_overlap") is not None or cfg.get("max_rotation_degrees") is not None:
            raise ValueError("Official selection uses every target and no custom overlap/rotation filters")
        distance = cfg.get("official_shift_distance", .5)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Invalid official camera shift distance")
    else:
        if type(cfg["views_per_round"]) is not int or cfg["views_per_round"] < 1:
            raise ValueError("Invalid views_per_round")
        if not np.isfinite(cfg["min_projected_overlap"]) or not 0 <= cfg["min_projected_overlap"] <= 1:
            raise ValueError("Invalid min_projected_overlap")
        if not 0 < cfg["max_rotation_degrees"] <= 180:
            raise ValueError("Invalid max_rotation_degrees")
    if not 0 < cfg["real_weight"] or not np.isfinite(cfg["real_weight"]):
        raise ValueError("Invalid view selection/loss configuration")
    for key in ("refine_every", "reset_every"):
        if key in cfg.get("strategy", {}) and (type(cfg["strategy"][key]) is not int or cfg["strategy"][key] < 1):
            raise ValueError(f"Invalid strategy {key}")
    return cfg


def verify_training_package(prepared):
    prepared = Path(prepared)
    manifest = read_json(prepared / "training.json")
    actual = sha256(prepared / "training.json")
    if actual != read_json(prepared / "provenance.json")["training_sha256"]:
        raise ValueError("Prepared training manifest changed")
    seen = set()
    for camera in manifest["cameras"]:
        name = camera["name"]
        if name in seen or name not in manifest["sparse_input_names"] or name in manifest["excluded_test_names"]:
            raise ValueError("Duplicate camera or non-sparse/test image in training")
        seen.add(name)
        validate_pose(camera["c2w"])
        if sha256(camera["image"]) != camera["sha256"]:
            raise ValueError(f"Training image changed: {name}")
    if sha256(prepared / "initial_splats.npz") != read_json(prepared / "provenance.json")["splats_sha256"]:
        raise ValueError("Initial splats changed")
    return manifest


def validate_r0_reuse(cfg, prepared, baseline_run):
    """Reuse exact old R0 for mask/view-policy ablations with fixed optimization."""
    baseline = Path(baseline_run).resolve()
    old = read_json(baseline / "config.json")
    allowed = {"pseudo_supervision", "protocol_note"}
    # A longer explicit schedule may reuse a warmup checkpoint when the entire
    # old schedule is an unchanged prefix. The learning-rate horizon, warmup,
    # optimizer settings and input hashes still have to match below.
    old_steps, new_steps = old.get("round_steps"), cfg.get("round_steps")
    schedule_extension = (isinstance(old_steps, list) and isinstance(new_steps, list)
                          and len(new_steps) > len(old_steps)
                          and round_step_counts(cfg)[:len(old_steps)] == round_step_counts(old)
                          and cfg.get("steps_per_round") == old.get("steps_per_round")
                          and view_selection_mode(cfg) == view_selection_mode(old))
    if schedule_extension:
        allowed |= {"rounds", "round_steps"}
    if view_selection_mode(old) != view_selection_mode(cfg):
        allowed |= {"view_selection", "official_shift_distance", "views_per_round", "min_projected_overlap", "max_rotation_degrees"}
    changed = {key for key in set(old) | set(cfg) if old.get(key) != cfg.get(key)}
    if changed - allowed:
        raise ValueError(f"R0 ablation changes other settings: {sorted(changed - allowed)}")
    provenance = read_json(baseline / "provenance.json")
    training_sha = sha256(Path(prepared) / "training.json")
    if sha256(baseline / "training_manifest.json") != training_sha or provenance["training_sha256"] != training_sha:
        raise ValueError("R0 baseline has different training images/cameras")
    initial_sha = sha256(Path(prepared) / "initial_splats.npz")
    if provenance["initial_splats_sha256"] != initial_sha:
        raise ValueError("R0 baseline has different initial Gaussians; reuse its original prepared inputs")
    status = read_json(baseline / "status.json")
    records = [row for row in status["stages"] if row["stage"] == "R0"]
    if status.get("status") != "completed" or len(records) != 1 or records[0]["step"] != cfg["warmup_steps"]:
        raise ValueError("R0 baseline is incomplete or has a different warmup step")
    checkpoint = baseline / "R0/model.pt"
    digest = sha256(checkpoint)
    if digest != records[0]["model_sha256"]:
        raise ValueError("R0 baseline checkpoint changed")
    return {"baseline_run": str(baseline), "checkpoint": str(checkpoint), "sha256": digest,
            "step": records[0]["step"], "historical_warmup_seconds": records[0].get("training_seconds"),
            "training_sha256": training_sha, "initial_splats_sha256": initial_sha,
            "unchanged_schedule_prefix_extended": schedule_extension,
            "scope": "copy exact R0 including Adam, scheduler, strategy and RNG state; do not rerun warmup"}
