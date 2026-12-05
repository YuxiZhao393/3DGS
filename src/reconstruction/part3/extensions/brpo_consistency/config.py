"""Independent configuration contract for the exploratory fusion experiment."""
import copy
import math

from ...protocol import load_config as load_base_config

DEFAULTS = dict(version=1, matcher="opencv_sift", supervision="confidence",
                depth_tolerance=0.15, translation_tau_spacing=1.0,
                reprojection_px_256=3.0, support_radius_256=2,
                sift_features=4096, sift_ratio=0.75,
                reference_selection="official_primary_best_overlap_secondary")

# Separate schema: historical SIFT profiles and frozen runs keep version 1.
MAST3R_DEFAULTS = {k: v for k, v in DEFAULTS.items() if not k.startswith("sift_")}
MAST3R_DEFAULTS.update(version=2, matcher="mast3r", image_size=512,
                      reciprocal_stride=8, border=3, block_size=8192)


def validate_config(cfg):
    value = cfg.get("consistency_fusion")
    defaults = MAST3R_DEFAULTS if isinstance(value, dict) and value.get("matcher") == "mast3r" else DEFAULTS
    if not isinstance(value, dict) or set(value) != set(defaults):
        raise ValueError("Explicit consistency_fusion configuration required")
    if (value["version"], value["matcher"]) != (defaults["version"], defaults["matcher"]):
        raise ValueError("Unsupported consistency version/matcher")
    if value["supervision"] not in ("confidence", "fusion_only"):
        raise ValueError("Unknown fusion supervision")
    if value["reference_selection"] != DEFAULTS["reference_selection"]:
        raise ValueError("Unknown dual-reference selection")
    if cfg.get("view_selection") != "geoquery_official" or cfg.get("reference_depth") != "external":
        raise ValueError("Fusion needs the fixed official target plan and independent reference depths")
    if cfg.get("pseudo_supervision") != "whole_image":
        raise ValueError("This extension does not use an extra alpha loss mask")
    for key in ("depth_tolerance", "translation_tau_spacing", "reprojection_px_256"):
        if not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError("Invalid consistency parameter: " + key)
    if value["matcher"] == "opencv_sift" and not 0 < value["sift_ratio"] < 1:
        raise ValueError("Invalid SIFT ratio")
    keys = ("support_radius_256", "sift_features") if value["matcher"] == "opencv_sift" else ("support_radius_256",)
    for key in keys:
        if type(value[key]) is not int or value[key] < (0 if key.startswith("support") else 32):
            raise ValueError("Invalid consistency parameter: " + key)
    if value["matcher"] == "mast3r":
        for key in ("image_size", "reciprocal_stride", "border", "block_size"):
            if type(value[key]) is not int or value[key] != MAST3R_DEFAULTS[key]:
                raise ValueError("Pinned official MASt3R matching setting required: " + key)
    return cfg


def load_config(path):
    return validate_config(load_base_config(path))


def baseline_configuration(cfg):
    result = copy.deepcopy(cfg)
    result.pop("consistency_fusion", None)
    return result
