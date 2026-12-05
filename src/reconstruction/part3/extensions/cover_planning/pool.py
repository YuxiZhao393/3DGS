"""Pose-only common pool, independent of planner choices and held-out RGB."""
import copy
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from ...protocol import validate_pose
from ...views import select_official_views, official_interpolator
from ...view_targets import estimated_to_reference, reference_to_estimated

DEFAULTS = dict(version=1, mode='cover', random_seed=42,
                proposal_factors=[1.0, 0.5, 1.25], direction_bins=128,
                use_kdtree_filter=False, intrinsics_scale=1.0,
                history='real_and_all_generated', noise='candidate_index')


def validate_options(options):
    if set(options) != set(DEFAULTS) or options['mode'] not in ('fixed', 'random', 'cover'):
        raise ValueError('Explicit COVER v1 options required')
    expected = dict(DEFAULTS, mode=options['mode'], random_seed=options['random_seed'])
    if options != expected or type(options['random_seed']) is not int:
        raise ValueError('COVER v1 preserves official 128 bins/full-resolution/global ranking')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def canonical_views(cameras, plan, round_index, distance=.5):
    previous = None
    for index in range(1, round_index+1):
        previous, _ = select_official_views(cameras, plan, index, previous, distance)
    return previous


def scaled_pose(start, end, factor):
    start, end = validate_pose(start), validate_pose(end)
    result = np.eye(4)
    relative = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3])
    result[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(relative.as_rotvec()*factor).as_matrix()
    result[:3, 3] = start[:3, 3] + factor*(end[:3, 3]-start[:3, 3])
    return validate_pose(result)


def build_pool(cameras, plan, round_index, options, distance=.5):
    validate_options(options)
    defaults = canonical_views(cameras, plan, round_index, distance)
    real = {c['name']: c for c in cameras}
    real_poses = np.stack([estimated_to_reference(c['c2w'], plan['alignment']) for c in cameras])
    interpolator = official_interpolator()
    candidates = []
    for factor in options['proposal_factors']:
        for slot, base in enumerate(defaults):
            row = copy.deepcopy(base)
            if factor != 1:
                anchor = estimated_to_reference(real[base['reference_name']]['c2w'], plan['alignment'])
                pose = scaled_pose(anchor, base['planning_c2w'], factor)
                ref_id = int(interpolator.find_nearest_assignments(real_poses, pose[None])[0])
                ref = cameras[ref_id]
                row.update(c2w=reference_to_estimated(pose, plan['alignment']).tolist(),
                           planning_c2w=pose.tolist(), reference_name=ref['name'], K=ref['K'],
                           start_name=base['reference_name'], start_planning_c2w=anchor.tolist(),
                           shift_distance=None,
                           target_reached=bool(np.allclose(pose, plan['targets'][slot]['reference_c2w'], atol=1e-8, rtol=0)))
                # Extra proposals may coincide at a reached target or duplicate anchor.
                if any(np.allclose(row['c2w'], c['c2w'], atol=1e-8, rtol=0)
                       and np.allclose(row['K'], c['K'], atol=1e-8, rtol=0) for c in candidates):
                    continue
            elif round_index > 1:
                row['start_name'] = 'canonical:'+row['start_name']
            row.update(selection_policy='cover_pool', candidate_id=f'r{round_index}_f{factor:g}_t{slot:03d}',
                       candidate_index=len(candidates), proposal_factor=factor,
                       canonical_shift_distance=distance)
            candidates.append(row)
    if len(candidates) <= len(defaults):
        raise ValueError('Candidate pool must exceed the unchanged per-round generation budget')
    return candidates, list(range(len(defaults)))


def selected_views(candidates, indices, round_index):
    if len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 or i >= len(candidates) for i in indices):
        raise ValueError('Invalid/duplicate selected candidate index')
    return [dict(copy.deepcopy(candidates[index]), id=f'r{round_index}_target{slot:03d}')
            for slot, index in enumerate(indices)]


def history_rows(cameras, previous_rounds):
    # Exclude image paths and evaluation data from the scorer entirely.
    rows = [dict(c2w=c['c2w'], K=c['K'], candidate_id='real:'+c['name']) for c in cameras]
    for views in previous_rounds:
        rows.extend(dict(c2w=v['c2w'], K=v['K'], candidate_id=v['candidate_id']) for v in views)
    return rows
