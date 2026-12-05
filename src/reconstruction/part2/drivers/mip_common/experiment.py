"""Shared I/O and independent evaluation. Reference poses are evaluation-only."""
from reconstruction.common.paths import asset_root, case_root
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from colmap_loader import read_extrinsics_binary
from pose_reference import umeyama, align_poses, validate_poses, stats, angle_degrees

ROOT = case_root()
HOME = asset_root().parent
CV = asset_root()
SCENES = ['bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def manifest(scene):
    return json.loads((ROOT / 'data' / scene / 'manifest.json').read_text())


def verify_rgb(scene, setting='full'):
    m = manifest(scene)
    folder = ROOT / 'data' / scene / setting
    assert {p.name for p in folder.iterdir()} == {'images'}
    names = m['original_names'] if setting == 'full' else m['sparse_names']
    assert sorted(p.name for p in (folder / 'images').iterdir()) == names
    for name in names:
        assert sha(folder / 'images' / name) == m['hashes'][name]['prepared_sha256'], name
    return m


def verify_code():
    path = ROOT / 'reports/code_sha256.json'
    values = json.loads(path.read_text())
    for name, expected in values.items():
        assert sha(ROOT / name) == expected, 'Frozen source changed: ' + name


def reference(scene):
    meta = json.loads((ROOT / 'reference' / (scene + '.json')).read_text())
    source = Path(meta['source'])
    for name, digest in meta['camera_file_sha256'].items():
        assert sha(source / name) == digest
    rows = {r.name:r for r in read_extrinsics_binary(str(source / 'images.bin')).values()}
    names = manifest(scene)['original_names']
    w2c = np.tile(np.eye(4), (len(names),1,1))
    for i, name in enumerate(names):
        row = rows[name]
        assert np.isclose(np.linalg.norm(row.qvec), 1, atol=1e-5)
        w2c[i,:3,:3] = Rotation.from_quat(row.qvec[[1,2,3,0]]).as_matrix()
        w2c[i,:3,3] = row.tvec
    return names, validate_poses(np.linalg.inv(w2c)), meta


def read_estimated(path):
    rows = sorted(read_extrinsics_binary(str(path)).values(), key=lambda r:r.name)
    names = [r.name for r in rows]
    w2c = np.tile(np.eye(4), (len(names),1,1))
    for i, row in enumerate(rows):
        assert np.isclose(np.linalg.norm(row.qvec), 1, atol=1e-4)
        w2c[i,:3,:3] = Rotation.from_quat(row.qvec[[1,2,3,0]]).as_matrix()
        w2c[i,:3,3] = row.tvec
    return names, validate_poses(np.linalg.inv(w2c))


def evaluate_poses(scene, names, estimated, out):
    ref_names, ref_all, meta = reference(scene)
    by_name = dict(zip(ref_names, ref_all))
    assert len(names) == len(set(names)) and set(names) <= set(ref_names)
    estimated = validate_poses(np.asarray(estimated))
    truth = np.asarray([by_name[n] for n in names])
    # Standard native ATE: all matched estimates fit and score one global Sim(3).
    scale, rotation, translation, singular = umeyama(estimated[:,:3,3], truth[:,:3,3])
    aligned = align_poses(estimated, scale, rotation, translation)
    errors = np.linalg.norm(aligned[:,:3,3]-truth[:,:3,3], axis=1)
    re = angle_degrees(np.swapaxes(truth[:,:3,:3],1,2) @ aligned[:,:3,:3])
    extent = float(np.linalg.norm(np.ptp(ref_all[:,:3,3], axis=0)))
    tests = set(manifest(scene)['test_names'])
    train = [i for i,n in enumerate(names) if n not in tests]
    assert len(train) >= 3, 'Insufficient non-test cameras for rendering alignment'
    s, r, t, sv = umeyama(estimated[train,:3,3], truth[train,:3,3])
    result = dict(ate=stats(errors), rotation_degrees=stats(re),
                  ate_rmse_percent_reference_extent=100*stats(errors)['rmse']/extent,
                  reference_camera_extent=extent, units=meta['units'], reference_type=meta['reference_type'],
                  native_registered_count=len(names), total_reference_count=len(ref_names),
                  registered_names=names, unregistered_names=sorted(set(ref_names)-set(names)),
                  ate_alignment='One proper global Sim(3), fit and score all matched native camera centers',
                  rendering_alignment='One proper global Sim(3), fit native non-test cameras only',
                  render_sim3=dict(scale=s, rotation=r.tolist(), translation=t.tolist(), cameras=len(train)),
                  ate_sim3=dict(scale=scale, rotation=rotation.tolist(), translation=translation.tolist()),
                  skipped_frame_note='Native keyframe filtering is retained; non-keyframes are not automatically PnP failures.')
    dump(Path(out)/'pose_metrics.json', result)
    np.savez_compressed(Path(out)/'trajectory.npz', names=np.asarray(names), estimated=estimated,
                        truth=truth, aligned=aligned, errors=errors, reference_names=np.asarray(ref_names),
                        reference_all=ref_all, is_train=np.asarray([n not in tests for n in names]))
    return result, by_name, meta


def reference_in_model(pose, alignment):
    s = alignment['scale']; r = np.asarray(alignment['rotation']); t = np.asarray(alignment['translation'])
    result = pose.copy()
    result[:3,:3] = r.T @ pose[:3,:3]
    result[:3,3] = r.T @ (pose[:3,3]-t) / s
    return result


def clean_env():
    env = {k:v for k,v in os.environ.items() if k.lower() not in
           {'http_proxy','https_proxy','all_proxy','ftp_proxy','no_proxy'}}
    env.update(NO_PROXY='*', no_proxy='*', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONNOUSERSITE='1', QT_QPA_PLATFORM='offscreen')
    return env
