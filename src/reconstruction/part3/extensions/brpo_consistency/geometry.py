"""Integer-center OpenCV projection; no rendered-alpha or test-RGB queries."""
import numpy as np

from ...protocol import validate_pose


def intrinsics(camera):
    K = np.asarray(camera["K"], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid geometric intrinsics")
    if not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("Invalid intrinsic homogeneous row")
    return K


def world_points(camera, xy, depth):
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    rays = np.column_stack([xy, np.ones(len(xy))]) @ np.linalg.inv(intrinsics(camera)).T
    cam = rays * np.asarray(depth).reshape(-1, 1)
    pose = validate_pose(camera["c2w"])
    return cam @ pose[:3, :3].T + pose[:3, 3]


def project(camera, points):
    pose = validate_pose(camera["c2w"])
    cam = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    homogeneous = cam @ intrinsics(camera).T
    uv = homogeneous[:, :2] / np.where(z > 1e-8, z, 1)[:, None]
    return uv, z


def sample_depth(depth, xy):
    depth = np.asarray(depth)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    h, w = depth.shape
    finite = np.isfinite(xy).all(axis=1)
    index = np.rint(np.where(np.isfinite(xy), xy, -1)).astype(np.int64)
    valid = finite & (xy[:, 0] >= 0) & (xy[:, 0] <= w-1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h-1)
    values = np.zeros(len(xy), dtype=np.float64)
    values[valid] = depth[index[valid, 1], index[valid, 0]]
    valid &= np.isfinite(values) & (values > 1e-8)
    return values, valid


def relative_depth_error(a, b):
    return np.abs(a-b) / (0.5 * (np.abs(a)+np.abs(b)) + 1e-8)


def splat_reference_depth(reference, depth, target, width, height):
    """Forward project independent real-view depth with nearest-surface z-buffer.

    No hole dilation/inpainting: lack of projected evidence stays unknown.
    """
    depth = np.asarray(depth)
    y, x = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 1e-8)
    points = world_points(reference, np.column_stack([x[valid], y[valid]]), depth[valid])
    uv, z = project(target, points)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-8)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] <= width-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= height-1)
    index = np.rint(uv[valid]).astype(np.int64)
    buffer = np.full(width*height, np.inf)
    np.minimum.at(buffer, index[:, 1]*width+index[:, 0], z[valid])
    return np.where(np.isfinite(buffer), buffer, 0).reshape(height, width).astype(np.float32)


def nearest_depth_union(depths):
    depths = np.asarray(depths)
    result = np.min(np.where((depths > 0) & np.isfinite(depths), depths, np.inf), axis=0)
    return np.where(np.isfinite(result), result, 0).astype(np.float32)


def camera_spacing(cameras):
    centers = np.asarray([validate_pose(row["c2w"])[:3, 3] for row in cameras])
    distances = np.linalg.norm(centers[:, None]-centers[None, :], axis=-1)
    distances[distances < 1e-8] = np.inf
    nearest = distances.min(axis=1)
    if not np.isfinite(nearest).any():
        raise ValueError("Distinct real reference camera centers required")
    return float(np.median(nearest[np.isfinite(nearest)]))


def overlap_confidence(target, target_depth, reference, reference_depth, tolerance, translation_tau):
    """Compare transformed z and reference z in the SAME camera frame."""
    h, w = target_depth.shape
    y, x = np.indices((h, w))
    points = world_points(target, np.column_stack([x.ravel(), y.ravel()]), target_depth.ravel())
    uv, z = project(reference, points)
    sampled, valid = sample_depth(reference_depth, uv)
    valid &= (target_depth.ravel() > 0) & np.isfinite(z) & (z > 1e-8)
    error = relative_depth_error(z, sampled)
    visible = valid & (error <= tolerance)
    distance = np.linalg.norm(np.asarray(target["c2w"])[:3, 3]-np.asarray(reference["c2w"])[:3, 3])
    # Spacing normalization preserves weights under arbitrary monocular Sim3 scale.
    pose_score = float(np.exp(-distance / translation_tau))
    score = np.zeros(h*w, dtype=np.float32)
    score[visible] = np.exp(-error[visible]/tolerance) * pose_score
    return score.reshape(h, w), visible.reshape(h, w)


def fuse_residuals(base, left, right, left_score, right_score):
    denominator = left_score + right_score
    a = np.divide(left_score, denominator, out=np.zeros_like(left_score), where=denominator > 1e-12)
    b = np.divide(right_score, denominator, out=np.zeros_like(right_score), where=denominator > 1e-12)
    fused = base + a[..., None]*(left-base) + b[..., None]*(right-base)
    return np.clip(fused, 0, 1).astype(np.float32), a, b


def select_references(view, cameras, depths, width, height):
    primary = next(row for row in cameras if row["name"] == view["reference_name"])
    candidates = []
    for row in cameras:
        if row["name"] == primary["name"]:
            continue
        projected = splat_reference_depth(row, depths[row["name"]], view, width, height)
        distance = float(np.linalg.norm(np.asarray(row["c2w"])[:3, 3]-np.asarray(view["c2w"])[:3, 3]))
        candidates.append((float((projected > 0).mean()), distance, row["name"], row))
    if not candidates:
        raise ValueError("Two distinct real training references required")
    candidates.sort(key=lambda value: (-value[0], value[1], value[2]))
    return [primary, candidates[0][3]], dict(secondary_projected_coverage=candidates[0][0],
               selection="keep official primary; maximize independent real-depth target coverage for distinct secondary")
