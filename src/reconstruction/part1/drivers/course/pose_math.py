"""Camera convention and proper Sim(3)/pose errors; evaluation-only module."""
from reconstruction.common.paths import asset_root, case_root
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = asset_root()
EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP/'src'))
from colmap_loader import read_extrinsics_binary

SOURCES = {'Waymo-405841': '405841/FRONT/rgb', 'DL3DV-2': 'DL3DV-2/rgb',
           'Re10k-1': 'Re10k-1/images'}
COUNTS = {'Waymo-405841': 199, 'DL3DV-2': 306, 'Re10k-1': 279}


def validate_poses(poses, atol=2e-5):
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError('Invalid pose array')
    r = poses[:, :3, :3]
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=atol):
        raise ValueError('Invalid homogeneous row')
    if not np.allclose(np.swapaxes(r, 1, 2) @ r, np.eye(3), atol=atol):
        raise ValueError('Non-orthogonal camera rotation')
    if not np.allclose(np.linalg.det(r), 1, atol=atol):
        raise ValueError('Camera rotation is not proper')
    return poses


def invert_poses(poses):
    result = np.broadcast_to(np.eye(4), poses.shape).copy()
    result[:, :3, :3] = np.swapaxes(poses[:, :3, :3], 1, 2)
    result[:, :3, 3] = -np.einsum('nij,nj->ni', result[:, :3, :3], poses[:, :3, 3])
    return result


def reference(dataset):
    raw = ROOT/'datasets'/SOURCES[dataset]
    names = [p.name for p in sorted(raw.glob('*.png'))]
    if len(names) != COUNTS[dataset]:
        raise ValueError('Reference image count mismatch')
    hashes = {}
    if dataset == 'Waymo-405841':
        paths = [raw.parent/'gt'/(Path(n).stem+'.txt') for n in names]
        poses = np.array([np.loadtxt(p) for p in paths])
        hashes = {str(p.relative_to(ROOT/'datasets')): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        old = np.array([np.loadtxt(raw.parent/'gt_old'/p.name) for p in paths])
        if not np.allclose(old[:, :3, :3], poses[:, :3, :3], atol=1e-8):
            raise ValueError('Waymo gt/gt_old rotations differ')
        offset = old[:, :3, 3]-poses[:, :3, 3]
        if not np.allclose(offset, offset[0], atol=1e-7):
            raise ValueError('Waymo gt/gt_old relationship is not a fixed translation')
        units = 'meters (Waymo vehicle/camera world coordinates)'
        convention = 'provided gt 4x4 camera-to-world matrices; gt_old differs only by fixed world translation'
    else:
        path = raw.parent/'cameras.json'
        data = path.read_bytes()
        hashes[str(path.relative_to(ROOT/'datasets'))] = hashlib.sha256(data).hexdigest()
        rows = json.loads(data)
        if len(rows) != len(names) or len({r['image_name'] for r in rows}) != len(names):
            raise ValueError('Duplicate or missing reference frames')
        rows = {r['image_name']: r for r in rows}
        if set(rows) != set(names):
            raise ValueError('Reference/image filename set mismatch')
        poses = np.tile(np.eye(4), (len(names), 1, 1))
        for i, name in enumerate(names):
            row = rows[name]
            q = np.array(row['cam_quat'], dtype=float)
            if not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
                raise ValueError('Non-unit reference quaternion')
            poses[i, :3, :3] = Rotation.from_quat(q).as_matrix()  # xyzw
            poses[i, :3, 3] = row['cam_trans']
        units = 'reference units (arbitrary scale; not meters)'
        convention = 'provided JSON cam_quat xyzw + cam_trans form camera-to-world; validated with image geometry'
    return names, validate_poses(poses), dict(units=units, convention=convention, sha256=hashes)


def predicted(path, names):
    rows = list(read_extrinsics_binary(str(path)).values())
    if len(rows) != len(names) or len({r.name for r in rows}) != len(names):
        raise ValueError('Predicted camera count or uniqueness mismatch')
    rows = {r.name: r for r in rows}
    if set(rows) != set(names):
        raise ValueError('Exact predicted/reference filename coverage mismatch')
    w2c = np.tile(np.eye(4), (len(names), 1, 1))
    for i, name in enumerate(names):
        row = rows[name]
        if not np.isclose(np.linalg.norm(row.qvec), 1, atol=1e-4):
            raise ValueError('Non-unit predicted quaternion')
        w2c[i, :3, :3] = Rotation.from_quat(np.asarray(row.qvec)[[1, 2, 3, 0]]).as_matrix()
        w2c[i, :3, 3] = row.tvec
    return validate_poses(invert_poses(validate_poses(w2c)))


def umeyama(source, target):
    """Minimize sum ||s R source + t - target||^2 with s>0 and det(R)=+1."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source)<3:
        raise ValueError('Need at least three matching 3D centers')
    x, y = source-source.mean(0), target-target.mean(0)
    if np.linalg.matrix_rank(x, tol=1e-9) < 2 or np.linalg.matrix_rank(y, tol=1e-9) < 2:
        raise ValueError('Collinear or stationary trajectory: Sim(3) rotation underdetermined')
    u, sigma, vt = np.linalg.svd(y.T@x/len(x))
    d = np.ones(3)
    if np.linalg.det(u@vt)<0:
        d[-1] = -1
    rotation = u@np.diag(d)@vt
    scale = float(np.dot(sigma, d)/(np.sum(x*x)/len(x)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError('Non-positive alignment scale')
    translation = target.mean(0)-scale*rotation@source.mean(0)
    return scale, rotation, translation, sigma


def align_poses(poses, scale, rotation, translation):
    result = poses.copy()
    result[:, :3, :3] = rotation@poses[:, :3, :3]
    result[:, :3, 3] = scale*(poses[:, :3, 3]@rotation.T)+translation
    return validate_poses(result)


def angle_degrees(rotation):
    cosine = (np.trace(rotation, axis1=-2, axis2=-1)-1)/2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def stats(values):
    a = np.asarray(values)
    return dict(rmse=float(np.sqrt(np.mean(a*a))), mean=float(np.mean(a)),
                median=float(np.median(a)), p95=float(np.quantile(a, .95)), max=float(np.max(a)))


def relative_errors(reference, estimate, delta):
    """RPE of c2w relative transforms: inv(T_i) T_j; translation is in camera i."""
    rg = invert_poses(reference[:-delta])@reference[delta:]
    rp = invert_poses(estimate[:-delta])@estimate[delta:]
    error = invert_poses(rg)@rp
    return np.linalg.norm(error[:, :3, 3], axis=1), angle_degrees(error[:, :3, :3])


def evaluate(reference, estimate):
    scale, rotation, translation, singular = umeyama(estimate[:, :3, 3], reference[:, :3, 3])
    aligned = align_poses(estimate, scale, rotation, translation)
    ate = np.linalg.norm(reference[:, :3, 3]-aligned[:, :3, 3], axis=1)
    rot = angle_degrees(np.swapaxes(reference[:, :3, :3], 1, 2)@aligned[:, :3, :3])
    path_length = float(np.linalg.norm(np.diff(reference[:, :3, 3], axis=0), axis=1).sum())
    if path_length <= 0:
        raise ValueError('Zero-length reference path')
    rpe = {}
    details = dict(ate=ate, absolute_rotation_deg=rot)
    for delta in (1, 10):
        t, r = relative_errors(reference, aligned, delta)
        rpe[str(delta)] = dict(translation=stats(t), rotation_deg=stats(r), pairs=len(t))
        details['rpe_translation_'+str(delta)] = t
        details['rpe_rotation_deg_'+str(delta)] = r
    result = dict(ate=stats(ate), ate_rmse_percent_path=100*stats(ate)['rmse']/path_length,
                  absolute_rotation_deg=stats(rot), rpe=rpe, reference_path_length=path_length,
                  alignment=dict(scale=scale, rotation=rotation.tolist(), translation=translation.tolist(),
                                 singular_values=singular.tolist(), determinant=float(np.linalg.det(rotation))),
                  alignment_protocol='single proper least-squares Sim(3) over all filename-matched camera centers')
    return result, aligned, details
