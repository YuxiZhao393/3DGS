"""Check pose provenance and selection; optionally replay actual GPU scores."""
from pathlib import Path
from unittest.mock import patch
import gc

import numpy as np
import torch

from ... import artifacts
from ...protocol import ROOT, read_json, write_json, sha256
from .pool import build_pool, history_rows, selected_views, digest, validate_options
from .scorer import rank, indices_from_scores
from .upstream import verify_source, COMMIT


def audit(run, replay_scores=False):
    run = Path(run).resolve()
    cfg = read_json(run/'config.json');training = read_json(run/'training_manifest.json')
    plan = read_json(run/'view_targets.json');identity = read_json(run/'planning_config.json')
    options = identity['options'];validate_options(options)
    if identity['upstream'] != verify_source() or identity['test_rgb_used'] is not False:
        raise ValueError('Invalid planning source/RGB identity')
    for name, value in identity['source_sha256'].items():
        if sha256(ROOT/name) != value:
            raise ValueError('Planning source changed: '+name)
    expected = {};earlier = [];summary = []
    for index in range(1,cfg['rounds']+1):
        folder = run/f'round_{index}'
        record = read_json(folder/'planning.json')
        selected = read_json(folder/'selected_views.json')
        parent = run/f'R{index-1}/model.pt'
        candidates, fixed = build_pool(training['cameras'], plan, index, options, cfg['official_shift_distance'])
        history = history_rows(training['cameras'], earlier)
        if (record['options'] != options or record['upstream_commit'] != COMMIT or record['round'] != index
            or record['test_rgb_used'] is not False or record['parent_sha256'] != sha256(parent)):
            raise ValueError('Wrong planning parent/round/options')
        if (digest(candidates) != record['candidates_sha256'] or record['candidates'] != candidates
            or digest(history) != record['history_sha256'] or record['history'] != history):
            raise ValueError('Planning pool/history differs from pose-only reconstruction')
        indices = indices_from_scores(candidates,record['diagnostics']['scores'],options,index,fixed)
        if indices != record['selected_indices']:
            raise ValueError('Selected views do not follow the official selector')
        if record['generation_seeds'] != [cfg['seed']+10000*index+i for i in indices]:
            raise ValueError('Candidate diffusion seeds changed')
        views = selected_views(candidates,indices,index)
        if selected['selection']['planning_sha256'] != sha256(folder/'planning.json'):
            raise ValueError('Planning evidence changed after selection')
        if len(selected['views']) != len(views):
            raise ValueError('Generation budget changed')
        for actual, wanted in zip(selected['views'],views):
            if any(actual.get(k) != v for k,v in wanted.items()):
                raise ValueError('Selected candidate pose/provenance changed')
        generated = read_json(folder/'generated_views.json')['views']
        if len(generated) != len(views) or any(any(a.get(k) != v for k,v in b.items()) for a,b in zip(generated,views)):
            raise ValueError('Generated view is not the selected candidate')
        replay_error = None
        if replay_scores:
            from ...engine import Scene
            prepared = Path(read_json(run/'provenance.json')['prepared'])
            scene = Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg)
            scene.load(parent,restore_rng=False)
            _, recomputed = rank(scene,history,candidates,training['width'],training['height'],options,index,fixed)
            replay_error = 0.
            for saved, actual in zip(record['diagnostics']['scores'],recomputed['scores']):
                if (saved['candidate_id'] != actual['candidate_id'] or saved['valid_pixels'] != actual['valid_pixels']
                    or (saved['score'] is None) != (actual['score'] is None)):
                    raise ValueError('COVER score replay visibility differs')
                if saved['score'] is not None:
                    replay_error=max(replay_error,abs(saved['score']-actual['score']))
            if replay_error > 1e-5:
                raise ValueError('COVER score replay differs from parent checkpoint')
            del scene
            gc.collect();torch.cuda.empty_cache()
        expected[index] = views;earlier.append(views)
        summary.append(dict(round=index,candidates=len(candidates),selected=len(views),
            history=len(history),score_replay_max_error=replay_error))
    result=dict(passed=True,rounds=summary,upstream_commit=COMMIT,
                score_replay=replay_scores,test_rgb_used=False)
    write_json(run/'planning_audit.json',result)
    return expected


def evaluate(run,replay_scores=False):
    from ...evaluate import evaluate as base_evaluate
    expected = audit(run,replay_scores)
    # Base audit retains every checkpoint/hash/alpha/RGB/step/control check;
    # only its fixed-interpolation pose expectation is replaced by audited poses.
    def selection(cameras,plan,index,previous_views=None,distance=.5):
        return expected[index],dict(policy='cover_pool')
    with patch.object(artifacts,'select_official_views',selection):
        return base_evaluate(run)
