"""Independently prepare raw pixels using supplied intrinsics, never reference poses."""
from reconstruction.common.paths import asset_root, case_root
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

ROOT = asset_root()
SOURCES = {'Waymo-405841': '405841/FRONT/rgb', 'DL3DV-2': 'DL3DV-2/rgb',
           'Re10k-1': 'Re10k-1/images'}
COUNTS = {'Waymo-405841': 199, 'DL3DV-2': 306, 'Re10k-1': 279}


def prepare(dataset, scene):
    start = time.perf_counter()
    import cv2
    import numpy as np
    cv2.setNumThreads(8)
    paths = sorted((ROOT / 'datasets' / SOURCES[dataset]).glob('*.png'))
    if len(paths) != COUNTS[dataset]:
        raise ValueError('Unexpected raw input coverage')
    (scene / 'images').mkdir(parents=True, exist_ok=False)
    first = cv2.imread(str(paths[0]))
    if first is None:
        raise ValueError('Unreadable image')
    height, width = first.shape[:2]
    calibration_hashes = {}
    if dataset == 'Waymo-405841':
        values = []
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3')
        for p in paths:
            calib = p.parent.parent / 'calib' / (p.stem + '.txt')
            data = calib.read_bytes()
            calibration_hashes[calib.name] = hashlib.sha256(data).hexdigest()
            fields = dict(re.findall(r'(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+0-9.eE]+)', data.decode()))
            values.append(tuple(float(fields[k]) for k in keys))
        if any(v != values[0] for v in values):
            raise ValueError('Non-shared calibration requires per-frame preparation')
        fx, fy, cx, cy, *distortion = values[0]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        maps = cv2.initUndistortRectifyMap(K, np.array(distortion), np.eye(3), K,
                                         (width, height), cv2.CV_32FC1)
        operation = 'OpenCV Brown-Conrady undistortion; same K and full image size; linear remap; black boundary; PNG compression=1'
    else:
        calib = paths[0].parent.parent / 'intrinsics.json'
        data = calib.read_bytes()
        calibration_hashes[calib.name] = hashlib.sha256(data).hexdigest()
        c = json.loads(data)
        fx, fy, cx, cy = c['fx']*width, c['fy']*height, c['cx']*width, c['cy']*height
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        distortion = [0.0]*5
        operation = 'PINHOLE input: independent byte-for-byte copy; no distortion correction needed'
    hashes = {}
    for p in paths:
        dest = scene / 'images' / p.name
        raw_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        if dataset == 'Waymo-405841':
            image = cv2.imread(str(p))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError('Inconsistent raw image dimensions')
            image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if not cv2.imwrite(str(dest), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError('Image output failed')
        else:
            image = cv2.imread(str(p))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError('Inconsistent raw image dimensions')
            shutil.copyfile(p, dest)
        hashes[p.name] = {'raw_sha256': raw_hash,
                         'prepared_sha256': hashlib.sha256(dest.read_bytes()).hexdigest()}
    result = dict(dataset=dataset, input_frames=len(paths), width=width, height=height,
                  intrinsic=K.tolist(), camera_params=[fx, fy, cx, cy], distortion=distortion,
                  raw_directory=str(paths[0].parent), operation=operation, opencv_version=cv2.__version__,
                  calibration_sha256=calibration_hashes, reference_poses_read=False,
                  previous_results_read=False, images=hashes)
    (scene/'preprocessing.json').write_text(json.dumps(result, indent=2))
    return time.perf_counter()-start, result
