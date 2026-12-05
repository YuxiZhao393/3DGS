"""Fixed pre-generation alpha evidence, matching GeoQuery's PNG mask convention."""
from pathlib import Path

import numpy as np
from PIL import Image

ALPHA_THRESHOLD = 0.5


def pseudo_supervision_mode(cfg):
    # Old saved runs lacked this key and used whole-image supervision.
    # Never reinterpret their configuration as a masked experiment.
    mode = cfg.get("pseudo_supervision", "whole_image")
    if mode not in ("alpha_masked", "whole_image"):
        raise ValueError("pseudo_supervision must be alpha_masked or whole_image")
    return mode


def encode_alpha(alpha):
    alpha = np.asarray(alpha)
    if alpha.ndim != 2 or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Rendered alpha must be a finite HxW array in [0, 1]")
    # Upstream render_traj saves (alpha * 255).astype(uint8), not rounding.
    return (alpha * 255).astype(np.uint8)


def read_alpha_mask(path, width, height, require_nonempty=True):
    with Image.open(Path(path)) as image:
        if image.mode != "L" or image.size != (width, height):
            raise ValueError("Pseudo alpha must be a grayscale image matching the camera size")
        alpha = np.asarray(image, dtype=np.float32) / 255.0
    mask = alpha > ALPHA_THRESHOLD
    if require_nonempty and not mask.any():
        raise ValueError("Pseudo alpha mask has no supported pixels; cannot supervise this view")
    return mask


def alpha_coverage(alpha):
    encoded = encode_alpha(alpha)
    return {
        "target_alpha_coverage_0_5": float((np.asarray(alpha) > ALPHA_THRESHOLD).mean()),
        "pseudo_mask_coverage_0_5": float((encoded.astype(np.float32) / 255.0 > ALPHA_THRESHOLD).mean()),
        "alpha_threshold": ALPHA_THRESHOLD,
        "alpha_scope": "target rendering before this round's generation and reconstruction",
        "coverage_note": "Opacity support only; not geometry accuracy or generated-content confidence",
    }
