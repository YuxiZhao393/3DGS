"""Fresh raw-to-COLMAP-format initialization, with common wall-clock boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import struct
import subprocess
import time
import traceback

from prepare_raw import ROOT, prepare

EXP = Path(__file__).resolve().parent.parent
SRC = EXP/'src'
COLMAP_ENV = ROOT.parent/'.conda/envs/colmap-part1'
COLMAP = str(COLMAP_ENV/'bin/colmap')


def dump(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def clean_environment():
    env = os.environ.copy()
    for key in list(env):
        if key.lower().endswith('_proxy') or key in ('HF_ENDPOINT', 'PIP_PROXY'):
            env.pop(key, None)
    env.update(NO_PROXY='*', no_proxy='*', QT_QPA_PLATFORM='offscreen',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    return env


def colmap_env():
    env = clean_environment()
    env['LD_LIBRARY_PATH'] = str(COLMAP_ENV/'lib') + ':' + env.get('LD_LIBRARY_PATH', '')
    env['PATH'] = str(COLMAP_ENV/'bin') + ':' + env.get('PATH', '')
    return env


def timed_command(command, log, env, commands):
    commands.append(command)
    print('COMMAND', json.dumps(command), flush=True)
    start = time.perf_counter()
    with log.open('w') as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    seconds = time.perf_counter()-start
    print(f'Finished {log.name}: {seconds:.3f}s', flush=True)
    return seconds


def count_binary(path):
    with path.open('rb') as stream:
        return struct.unpack('<Q', stream.read(8))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['Waymo-405841', 'DL3DV-2', 'Re10k-1'])
    parser.add_argument('method', choices=['colmap', 'vggt', 'vggt-omega'])
    args = parser.parse_args()
    out = EXP/'runs'/args.dataset/args.method
    out.mkdir(parents=True, exist_ok=False)
    commands, stages = [], {}
    env = clean_environment()
    try:
        # Hardware/provenance inspection is outside the timed boundary for every method.
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                                       '--format=csv,noheader'], text=True, env=env)
        provenance = dict(host=socket.gethostname(), platform=platform.platform(), gpu=gpu.strip(),
                          job_id=os.environ.get('SLURM_JOB_ID'), cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          method=args.method, dataset=args.dataset, previous_scene_results_used=False,
                          sources_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in SRC.glob('*') if p.is_file()})
        if args.method == 'colmap':
            cenv = colmap_env()
            version = subprocess.check_output([COLMAP, '-h'], stderr=subprocess.STDOUT, text=True, env=cenv)
            (out/'colmap_version.txt').write_text(version)
            eh = subprocess.check_output([COLMAP, 'feature_extractor', '-h'], stderr=subprocess.STDOUT, text=True, env=cenv)
            mh = subprocess.check_output([COLMAP, 'sequential_matcher', '-h'], stderr=subprocess.STDOUT, text=True, env=cenv)
            ep = 'FeatureExtraction' if 'FeatureExtraction.use_gpu' in eh else 'SiftExtraction'
            mp = 'FeatureMatching' if 'FeatureMatching.use_gpu' in mh else 'SiftMatching'
        dump(out/'provenance.json', provenance)
        start_utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        start = time.perf_counter()
        # Timed boundary: raw image discovery/read and calibration -> ready images/cameras/points.
        stages['raw_preprocessing_seconds'], prepared = prepare(args.dataset, out/'scene')
        scene = out/'scene'
        n = prepared['input_frames']
        if args.method == 'colmap':
            db = out/'database.db'
            models = out/'models'
            models.mkdir()
            common = ['--database_path', str(db)]
            stages['feature_extraction_seconds'] = timed_command(
                [COLMAP, 'feature_extractor', *common, '--image_path', str(scene/'images'),
                 '--ImageReader.single_camera', '1', '--ImageReader.camera_model', 'PINHOLE',
                 '--ImageReader.camera_params', ','.join(map(str, prepared['camera_params'])),
                 '--'+ep+'.use_gpu', '1', '--'+ep+'.gpu_index', '0',
                 '--'+ep+'.num_threads', '8'], out/'features.log', cenv, commands)
            stages['matching_seconds'] = timed_command(
                [COLMAP, 'sequential_matcher', *common, '--'+mp+'.use_gpu', '1',
                 '--'+mp+'.gpu_index', '0', '--SequentialMatching.overlap', '20'],
                out/'matching.log', cenv, commands)
            stages['seed_selection_seconds'] = timed_command(
                [str(ROOT/'envs/vggt/bin/python'),str(SRC/'select_seed.py'),str(db),
                 '--output',str(out/'seed_selection.json')],out/'seed_selection.log',env,commands)
            seed = json.loads((out/'seed_selection.json').read_text())['chosen']['image_ids']
            stages['mapping_seconds'] = timed_command(
                [COLMAP, 'mapper', *common, '--image_path', str(scene/'images'), '--output_path', str(models),
                 '--Mapper.num_threads', '8', '--Mapper.random_seed', '0',
                 '--Mapper.init_image_id1', str(seed[0]), '--Mapper.init_image_id2', str(seed[1]),
                 '--Mapper.ba_refine_focal_length', '0', '--Mapper.ba_refine_principal_point', '0',
                 '--Mapper.ba_refine_extra_params', '0', '--Mapper.init_min_tri_angle', '1.5',
                 '--Mapper.init_max_error', '2', '--Mapper.init_max_forward_motion', '0.995', '--Mapper.filter_min_tri_angle', '0.5',
                 '--Mapper.tri_min_angle', '0.5'], out/'mapping.log', cenv, commands)
            export_start = time.perf_counter()
            candidates = [(count_binary(p), p.parent) for p in models.glob('*/images.bin')]
            if not candidates:
                raise ValueError('COLMAP returned no models')
            registered, model = max(candidates, key=lambda item: item[0])
            if registered != n:
                raise ValueError(f'COLMAP incomplete registration: {registered}/{n}')
            target = scene/'sparse/0'
            target.mkdir(parents=True, exist_ok=False)
            for name in ('cameras.bin', 'images.bin', 'points3D.bin'):
                shutil.copyfile(model/name, target/name)
            metadata = dict(input_frames=n, registered_frames=registered, point_count=count_binary(target/'points3D.bin'),
                            intrinsics='supplied; fixed during BA', bundle_adjustment=True,
                            seed_selection_policy='calibrated non-planar, parallax/cheirality/homography/bootstrap checks',
                            selected_initial_image_ids=seed,
                            reference_poses_used=False, previous_results_read=False)
            dump(scene/'initialization_done.json', metadata)
            stages['geometry_export_seconds'] = time.perf_counter()-export_start
        else:
            stages['model_worker_wall_seconds'] = timed_command(
                [str(ROOT/'envs'/args.method/'bin/python'), str(SRC/'initialize_fresh.py'),
                 args.dataset, args.method, '--output', str(scene)], out/'foundation.log', env, commands)
            metadata = json.loads((scene/'initialization_done.json').read_text())
        # Output verification and evaluation are outside the raw-to-ready wall-clock boundary.
        wall = time.perf_counter()-start
        if count_binary(scene/'sparse/0/images.bin') != n:
            raise ValueError('Unexpected camera count')
        result = dict(**provenance, start_utc=start_utc, end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      input_frames=n, registered_frames=n, point_count=metadata['point_count'],
                      raw_to_ready_wall_seconds=wall, stages=stages, model_metadata=metadata,
                      scene=str(scene), commands=commands,
                      boundary='raw images + supplied intrinsics -> independently prepared images + cameras/points in COLMAP format',
                      includes='raw image reads, independent undistortion/copy, hashes, subprocess imports, checkpoint loading, method preprocessing, inference/SfM, transfers and geometry export',
                      excludes='queue, hardware/version inspection, downloads, environment setup, pose evaluation, 3DGS training/rendering',
                      cache_policy='new processes and scene outputs; OS filesystem/checkpoint caches not flushed; one measured run; no warmup')
        dump(out/'result.json', result)
        print('SUCCESS', json.dumps(result, indent=2), flush=True)
    except BaseException:
        dump(out/'failure.json', dict(error=traceback.format_exc(), commands=commands, stages=stages))
        raise


if __name__ == '__main__':
    main()
