"""Real-reference verification shared by official MASt3R and the SIFT ablation."""
import cv2
import numpy as np

from .geometry import sample_depth, world_points, project, relative_depth_error


def make_matcher(options, device="cuda", expected_resources=None):
    if options["matcher"] == "opencv_sift":
        return SIFTMatcher(options["sift_features"], options["sift_ratio"])
    if options["matcher"] == "mast3r":
        from .mast3r import MASt3RMatcher
        return MASt3RMatcher(options, device=device, expected_resources=expected_resources)
    raise ValueError("Unknown matcher; automatic fallback is forbidden")


class SIFTMatcher:
    def __init__(self, features=4096, ratio=0.75):
        self.detector = cv2.SIFT_create(nfeatures=features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio
        self.cache = {}

    def features(self, image, cache_key=None):
        if cache_key is not None and cache_key in self.cache:
            return self.cache[cache_key]
        gray = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        keys, descriptors = self.detector.detectAndCompute(gray, None)
        result = (np.asarray([key.pt for key in keys], dtype=np.float32).reshape(-1, 2), descriptors)
        if cache_key is not None:
            self.cache[cache_key] = result
        return result

    def match(self, generated, real, reference_name):
        query, a = self.features(generated)
        reference, b = self.features(real, reference_name)
        if a is None or b is None or min(len(a), len(b)) < 2:
            return np.empty((0, 2)), np.empty((0, 2))
        def ratio_matches(a, b):
            return {(pair[0].queryIdx, pair[0].trainIdx) for pair in self.matcher.knnMatch(a, b, k=2)
                    if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance}
        forward = ratio_matches(a, b)
        backward = ratio_matches(b, a)
        reciprocal = sorted((i, j) for i, j in forward if (j, i) in backward)
        if not reciprocal:
            return np.empty((0, 2)), np.empty((0, 2))
        i, j = np.asarray(reciprocal).T
        return query[i], reference[j]


def verify_correspondences(query_xy, reference_xy, target, reference, target_depth, reference_depth,
                           visible, reprojection_threshold, depth_tolerance, radius):
    """Known-camera reprojection validation of ACTUAL image matches.

    Sparse support is locally expanded only within the independently visible
    region. This is neither a dense match map nor opacity-based evidence.
    """
    query_xy = np.asarray(query_xy).reshape(-1, 2)
    reference_xy = np.asarray(reference_xy).reshape(-1, 2)
    if len(query_xy) != len(reference_xy):
        raise ValueError("Correspondence lists differ")
    ref_z, valid_ref = sample_depth(reference_depth, reference_xy)
    expected_xy, expected_z = project(target, world_points(reference, reference_xy, ref_z))
    target_z, valid_target = sample_depth(target_depth, query_xy)
    error = np.linalg.norm(expected_xy-query_xy, axis=1)
    depth_error = relative_depth_error(expected_z, target_z)
    accepted = valid_ref & valid_target & (expected_z > 1e-8) & np.isfinite(error)
    accepted &= (error <= reprojection_threshold) & (depth_error <= depth_tolerance)
    h, w = target_depth.shape
    support = np.zeros((h, w), dtype=np.uint8)
    # sample_depth already rejects coordinates outside the image before indexing.
    for xy in query_xy[accepted]:
        x, y = np.rint(xy).astype(int)
        if visible[y, x]:
            cv2.circle(support, (int(x), int(y)), int(radius), 1, thickness=-1)
    support = (support > 0) & visible
    return support, dict(matches=len(query_xy), geometry_inliers=int(accepted.sum()),
               supported_pixels=int(support.sum()), reprojection_threshold_pixels=float(reprojection_threshold),
               sparse_support_radius_pixels=int(radius)), dict(query_xy=query_xy, reference_xy=reference_xy,
               reprojection_error=error, relative_depth_error=depth_error, accepted=accepted)


def confidence_mask(left, right):
    return (0.5 * (np.asarray(left, dtype=np.float32)+np.asarray(right, dtype=np.float32))).astype(np.float32)
