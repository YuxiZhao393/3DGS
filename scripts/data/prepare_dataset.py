#!/usr/bin/env python3
"""Prepare the recorded RGB-only inputs and fixed splits on CPU."""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COURSE = {
    'Waymo-405841': '405841/FRONT/rgb',
    'DL3DV-2': 'DL3DV-2/rgb',
    'Re10k-1': 'Re10k-1/images',
}
INDOOR = {'bonsai', 'counter', 'kitchen', 'room'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def selection(split, course):
    names = split['part2_input_names' if course else 'input_names']
    sparse = split['part2_sparse_names']
    tests = split['part2_test_names' if course else 'test_names']
    for values in [names, sparse, tests]:
        if len(values) != len(set(values)) or any(Path(n).name != n for n in values):
            raise ValueError('Invalid fixed filename identities')
    if not set(sparse) <= set(names) or not set(tests) <= set(names) or set(sparse) & set(tests):
        raise ValueError('Invalid sparse/test separation')
    return names, sparse, tests


def prepare_course(raw, scene, split, destination):
    import cv2
    import numpy as np

    cv2.setNumThreads(8)
    source = raw / COURSE[scene]
    names, sparse, tests = selection(split, True)
    if sorted(p.name for p in source.glob('*.png')) != names:
        raise ValueError('Raw course filenames differ from the committed split: ' + str(source))
    first = cv2.imread(str(source / names[0]))
    if first is None:
        raise ValueError('Unreadable raw image')
    height, width = first.shape[:2]
    maps = None
    if scene == 'Waymo-405841':
        keys = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3')
        values = []
        for name in names:
            text = (source.parent / 'calib' / (Path(name).stem + '.txt')).read_text()
            fields = dict(re.findall(r'(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+0-9.eE]+)', text))
            values.append([float(fields[key]) for key in keys])
        if any(value != values[0] for value in values):
            raise ValueError('Expected the recorded shared Waymo calibration')
        fx, fy, cx, cy, *distortion = values[0]
        intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        target = intrinsic.copy()
        target[0, 2], target[1, 2] = width / 2, height / 2
        maps = cv2.initUndistortRectifyMap(intrinsic, np.array(distortion), np.eye(3), target,
                                         (width, height), cv2.CV_32FC1)
        target[:2] *= .5
        size = width // 2, height // 2
        operation = 'Raw calibration Brown-Conrady remap to centered principal point, then INTER_AREA 0.5 resize; no poses'
    else:
        calibration = json.loads((source.parent / 'intrinsics.json').read_text())
        target = np.array([[calibration['fx'] * width, 0, calibration['cx'] * width],
                           [0, calibration['fy'] * height, calibration['cy'] * height],
                           [0, 0, 1]])
        size = width, height
        operation = 'Byte copy of raw pinhole PNG'
    if size != (split['evaluation_width'], split['evaluation_height']):
        raise ValueError('Unexpected course resolution')
    destination.mkdir(parents=True, exist_ok=False)
    for folder in ['full/images', 'sparse/images', 'evaluation/images']:
        (destination / folder).mkdir(parents=True)
    hashes = {}
    for name in names:
        original, output = source / name, destination / 'full/images' / name
        if maps is None:
            image = cv2.imread(str(original))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError('Inconsistent raw course dimensions: ' + name)
            shutil.copyfile(original, output)
        else:
            image = cv2.imread(str(original))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError('Inconsistent raw Waymo dimensions: ' + name)
            image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(output), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError('Could not write ' + str(output))
        if name in sparse:
            shutil.copyfile(output, destination / 'sparse/images' / name)
        if name in tests:
            shutil.copyfile(output, destination / 'evaluation/images' / name)
        hashes[name] = {'raw_sha256': sha(original), 'prepared_sha256': sha(output)}
    return dict(dataset=scene, stride=split['part2_stride'], original_names=names, sparse_names=sparse,
                test_names=tests, full_count=len(names), sparse_count=len(sparse), test_count=len(tests),
                full_gaussian_train_count=len(names) - len(tests), width=size[0], height=size[1],
                K=target.tolist(), operation=operation, hashes=hashes)


def prepare_mip(raw, scene, split, destination, reference_output):
    from PIL import Image

    names, sparse, tests = selection(split, False)
    source = raw / scene / ('images_2' if scene in INDOOR else 'images_4')
    actual = sorted(p.name for p in source.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if actual != names:
        raise ValueError('Released Mip filenames differ from the committed split: ' + str(source))
    size = split['width'], split['height']
    for name in names:
        with Image.open(source / name) as image:
            if image.size != size:
                raise ValueError('Use the released images_2/images_4 bytes: ' + name)
    loader_path = ROOT / 'src/reconstruction/part1/drivers/mip_common/colmap_loader.py'
    spec = importlib.util.spec_from_file_location('dataset_colmap_loader', loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    reference_source = raw / scene / 'sparse/0'
    cameras = loader.read_intrinsics_binary(str(reference_source / 'cameras.bin'))
    if len(cameras) != 1 or next(iter(cameras.values())).model != 'PINHOLE':
        raise ValueError('Expected the released single PINHOLE evaluation camera')
    camera = next(iter(cameras.values()))
    fx, fy, cx, cy = camera.params
    sx, sy = size[0] / camera.width, size[1] / camera.height
    reference = dict(scene=scene, source=str(reference_source),
                     camera_file_sha256={name: sha(reference_source / name)
                                         for name in ['cameras.bin', 'images.bin', 'points3D.bin']},
                     units='SfM reference units; arbitrary scale, not meters',
                     reference_type='COLMAP pseudo ground truth, not independent motion capture',
                     K=[[float(fx * sx), 0, float(cx * sx)], [0, float(fy * sy), float(cy * sy)], [0, 0, 1]],
                     width=size[0], height=size[1])
    destination.mkdir(parents=True, exist_ok=False)
    for folder in ['full/images', 'sparse/images', 'evaluation/images']:
        (destination / folder).mkdir(parents=True)
    hashes = {}
    for name in names:
        output = destination / 'full/images' / name
        shutil.copyfile(source / name, output)
        if name in sparse:
            shutil.copyfile(output, destination / 'sparse/images' / name)
        if name in tests:
            shutil.copyfile(output, destination / 'evaluation/images' / name)
        hashes[name] = {'prepared_sha256': sha(output)}
    write(reference_output / (scene + '.json'), reference)
    return dict(dataset=scene, width=size[0], height=size[1], image_directory=str(source),
                original_names=names, sparse_names=sparse, test_names=tests, hashes=hashes,
                sparse_protocol='16 evenly distributed images from non-test candidates; seed-free fixed selection',
                reference_poses_supplied_to_reconstruction=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, choices=['course', 'mipnerf360'])
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-output', type=Path, help='Required for Mip evaluation metadata')
    parser.add_argument('--scene', action='append', help='Repeat for selected scenes; default: all in the cohort')
    args = parser.parse_args()
    if args.cohort == 'mipnerf360' and args.reference_output is None:
        parser.error('--reference-output is required for mipnerf360')
    split_root = ROOT / 'protocols/splits' / args.cohort
    scenes = args.scene or [p.stem for p in sorted(split_root.glob('*.json'))]
    if not scenes or len(set(scenes)) != len(scenes) or any(Path(s).name != s for s in scenes):
        parser.error('Choose unique scene names from protocols/splits/' + args.cohort)
    raw, output = args.raw_root.expanduser().resolve(), args.output.expanduser().resolve()
    reference_output = args.reference_output.expanduser().resolve() if args.reference_output else None
    for scene in scenes:
        if not (split_root / (scene + '.json')).is_file():
            parser.error('Unknown scene: ' + scene)
        if (output / scene).exists():
            raise FileExistsError('Existing prepared data is preserved: ' + str(output / scene))
        if reference_output and (reference_output / (scene + '.json')).exists():
            raise FileExistsError('Existing reference is preserved: ' + str(reference_output / (scene + '.json')))
    for scene in scenes:
        started = time.perf_counter()
        split = json.loads((split_root / (scene + '.json')).read_text())
        destination = output / scene
        if args.cohort == 'course':
            record = prepare_course(raw, scene, split, destination)
        else:
            record = prepare_mip(raw, scene, split, destination, reference_output)
        record['preparation_seconds'] = time.perf_counter() - started
        write(destination / 'manifest.json', record)
        (destination / 'test_names.txt').write_text('\n'.join(record['test_names']) + '\n')
        print(json.dumps(dict(scene=scene, full=len(record['original_names']), sparse=len(record['sparse_names']),
                              tests=len(record['test_names']), output=str(destination), gpu_used=False)))


if __name__ == '__main__':
    main()
