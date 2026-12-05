"""Opt-in fixed-pseudo replay to isolate fusion targets and confidence loss.

This is a mechanism experiment, not a replacement for the six-round baseline.
All five treatments consume the same R0 and one frozen round-1 pseudo cache.
Held-out RGB is only opened after every treatment has finished training.
"""
from reconstruction.common.resources import resource
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import pickle
import random
import time
from unittest.mock import patch

import numpy as np
import torch

from ..engine import Scene as BaseScene, seed_all
from ..protocol import read_json, write_json, sha256
from .brpo_consistency import engine as confidence_engine
from .brpo_consistency.artifacts import verify_generated_views
from .brpo_consistency.generation import generate
from .brpo_consistency.losses import confidence_reconstruction_loss

TREATMENTS = ('real_only', 'primary_whole', 'fused_whole', 'fused_confidence', 'fused_confidence_normalized')
SEGMENTS = (3000, 2000, 6000)


def normalized_loss(predicted, target, confidence, ssim_lambda):
    """One scalar per view preserves all zero-confidence pixels and ratios."""
    if not bool(torch.any(confidence > 0)):
        raise ValueError('Empty support must use the existing real-image fallback')
    values = confidence_reconstruction_loss(predicted, target, confidence, ssim_lambda)
    mass = confidence.mean().clamp_min(1e-8)
    return tuple(value / mass for value in values)


def train(plan):
    output, prepared = Path(plan['output']), Path(plan['prepared'])
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output/'plan.json', plan)
    cfg = read_json(plan['config'])
    manifest = read_json(prepared/'training.json')
    receipt = read_json(prepared/'cpu_preflight.json')
    write_json(output/'training_manifest.json', manifest)
    write_json(output/'view_targets.json', read_json(prepared/'view_targets.json'))
    status = dict(status='running', experiment='fixed_R0_round1_pseudo_replay', dataset=cfg['dataset'],
                  test_rgb_used_for_training=False, treatments={}, cache=None)
    write_json(output/'status.json', status)
    arrays = dict(np.load(prepared/'initial_splats.npz'))
    width, height = manifest['width'], manifest['height']
    seed_all(cfg['seed'])
    scene = BaseScene(arrays, manifest['cameras'], cfg)
    scene.load(plan['r0_checkpoint'])
    views, stats = generate(scene, manifest, cfg, prepared, output/'pseudo_cache', 1,
        Path(plan['r0_checkpoint']), view_plan=read_json(prepared/'view_targets.json'),
        matcher_resources=receipt['matcher_resources'])
    verify_generated_views(views, manifest, output/'pseudo_cache', mode='whole_image', cfg=cfg,
                           expected_views=read_json(output/'pseudo_cache/selected_views.json')['views'])
    if any(row['no_verified_support'] for row in views):
        raise ValueError('Replay requires nonempty masks for all views to keep all treatment draws identical')
    status['cache'] = dict(stats, generated_manifest_sha256=sha256(output/'pseudo_cache/generated_views.json'),
                           r0_sha256=sha256(plan['r0_checkpoint']))
    write_json(output/'status.json', status)
    del scene
    gc.collect(); torch.cuda.empty_cache()
    expected_rng = None
    for treatment in plan['treatments']:
        arm_dir = output/treatment
        arm_dir.mkdir()
        arm_cfg = json.loads(json.dumps(cfg))
        if treatment == 'fused_whole':
            arm_cfg['consistency_fusion']['supervision'] = 'fusion_only'
        cls = confidence_engine.Scene if treatment.startswith('fused_') else BaseScene
        scene = cls(arrays, manifest['cameras'], arm_cfg)
        scene.load(plan['r0_checkpoint'])
        pseudo = [] if treatment == 'real_only' else views
        if treatment == 'primary_whole':
            pseudo = [dict(row, image=str(output/'pseudo_cache'/(row['id']+'_candidate_0.png'))) for row in views]
        record = dict(status='running', start_step=scene.step, checkpoints=[], pseudo_source='shared round-1 R0 cache',
                      confidence_normalization='divide complete confidence L1/SSIM loss by per-view mean confidence' if treatment.endswith('_normalized') else None)
        status['treatments'][treatment] = record
        write_json(output/'status.json', status)
        loss_context = patch.object(confidence_engine, 'confidence_reconstruction_loss', normalized_loss) if treatment.endswith('_normalized') else contextlib.nullcontext()
        with loss_context:
            for count in plan['segments']:
                started = time.monotonic()
                stats = scene.train_steps(count, width, height, arm_dir/'loss.jsonl', pseudo=pseudo)
                torch.cuda.synchronize()
                checkpoint = arm_dir/f'step_{scene.step}.pt'
                scene.save(checkpoint)
                record['checkpoints'].append(dict(step=scene.step, checkpoint=str(checkpoint),
                    sha256=sha256(checkpoint), training_seconds=time.monotonic()-started, **stats))
                write_json(output/'status.json', status)
        rng_digest = hashlib.sha256(pickle.dumps(random.getstate())).hexdigest()
        if expected_rng is not None and rng_digest != expected_rng:
            raise ValueError('Treatment changed the Python training-sample RNG stream')
        expected_rng = rng_digest
        record.update(status='completed', sample_rng_end_sha256=rng_digest)
        write_json(output/'status.json', status)
        del scene
        gc.collect(); torch.cuda.empty_cache()
    status.update(status='training_completed', all_treatments_predeclared=True)
    write_json(output/'status.json', status)
    return status


def evaluate(plan):
    """Independent evaluator reached only after every fixed treatment completes."""
    import csv
    import lpips
    from ..engine import image_tensor, ssim
    from ..protocol import ROOT
    from ..view_targets import load_reference_module
    output = Path(plan['output'])
    status = read_json(output/'status.json')
    if status['status'] != 'training_completed' or any(v['status'] != 'completed' for v in status['treatments'].values()):
        raise RuntimeError('All treatments must finish before any held-out RGB is opened')
    dest = output/'evaluation'
    dest.mkdir(exist_ok=False)
    training = read_json(output/'training_manifest.json')
    cfg = read_json(plan['config'])
    targets = read_json(output/'view_targets.json')
    module = load_reference_module()
    names, reference, reference_meta = module.reference(training['dataset'])
    if reference_meta != targets['reference']:
        raise ValueError('Changed evaluation reference')
    alignment = targets['alignment']
    rotation, translation, scale = np.asarray(alignment['rotation']), np.asarray(alignment['translation']), alignment['scale']
    data = resource('part3.part2_root')/'data'/training['dataset']
    split = read_json(data/'manifest.json')
    if split['test_names'] != training['excluded_test_names']:
        raise ValueError('Changed evaluation split')
    by_name = dict(zip(names, reference))
    tests = []
    for name in split['test_names']:
        image = data/'evaluation/images'/name
        if sha256(image) != split['hashes'][name]['prepared_sha256']:
            raise ValueError('Changed evaluation RGB')
        pose = by_name[name].copy()
        pose[:3, :3] = rotation.T@pose[:3, :3]
        pose[:3, 3] = rotation.T@(pose[:3, 3]-translation)/scale
        tests.append(dict(name=name, image=str(image), K=split['K'], c2w=pose.tolist()))
    write_json(dest/'protocol.json', dict(alignment=alignment, test_names=split['test_names'],
        test_rgb_used_for_training=False, stages_evaluated_after_all_training=True,
        metrics='same fixed train-anchor Sim3, RGB float PSNR / 11x11 Gaussian SSIM / LPIPS VGG normalize=True as frozen runs',
        limitation='fixed round-1 pseudo replay; not the iterative six-round protocol'))
    metric = lpips.LPIPS(net='vgg').cuda().eval()
    arrays = dict(np.load(Path(plan['prepared'])/'initial_splats.npz'))
    summary, per_view = [], []
    stages = [('R0', 3000, plan['r0_checkpoint'])]
    for arm, record in status['treatments'].items():
        stages += [(arm, row['step'], row['checkpoint']) for row in record['checkpoints']]
    for arm, step, checkpoint in stages:
        scene = BaseScene(arrays, training['cameras'], cfg)
        scene.load(checkpoint, restore_rng=False)
        if scene.step != step:
            raise ValueError('Step differs from checkpoint')
        records = []
        with torch.inference_mode():
            for camera in tests:
                rendered, alpha, _ = scene.render(camera, training['width'], training['height'])
                if not torch.isfinite(rendered).all():
                    raise FloatingPointError('Nonfinite evaluation render')
                rgb = rendered[0, ..., :3].clamp(0, 1)
                target = image_tensor(camera['image'])
                a, b = rgb.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
                row = dict(treatment=arm, step=step, name=camera['name'],
                    PSNR=float(-10*torch.log10((rgb-target).square().mean().clamp_min(1e-12))),
                    SSIM=float(ssim(a, b)), LPIPS=float(metric(a, b, normalize=True)))
                if not all(np.isfinite(row[k]) for k in ('PSNR', 'SSIM', 'LPIPS')):
                    raise FloatingPointError('Nonfinite evaluation metric')
                records.append(row)
        summary.append(dict(treatment=arm, step=step, test_views=len(tests), gaussians=len(scene.splats['means']),
            **{k:float(np.mean([r[k] for r in records])) for k in ('PSNR','SSIM','LPIPS')}))
        per_view += records
        write_json(dest/'metrics.json', summary)
        del scene
        gc.collect(); torch.cuda.empty_cache()
    for name, rows in (('metrics.csv', summary), ('per_view.csv', per_view)):
        with (dest/name).open('x') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    status.update(status='completed', test_evaluation_completed=True)
    write_json(output/'status.json', status)
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = read_json(args.plan)
    if tuple(plan['treatments']) != TREATMENTS or tuple(plan['segments']) != SEGMENTS:
        raise ValueError('Unrecognized preregistered replay plan')
    try:
        train(plan)
        evaluate(plan)
    except BaseException as exc:
        output = Path(plan['output'])
        if output.exists():
            write_json(output/'failure.json', dict(error=str(exc), type=type(exc).__name__))
        raise


if __name__ == '__main__':
    main()
