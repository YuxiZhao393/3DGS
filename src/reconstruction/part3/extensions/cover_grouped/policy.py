"""Project grouping constraints around unchanged official COVER definitions."""
import random
from types import SimpleNamespace

import numpy as np
import torch

from ..cover_planning import pool as original_pool
from ..cover_planning.scorer import Model,Cameras,Camera
from ..cover_planning.upstream import selectors

DEFAULTS=dict(version=2,mode='cover',random_seed=42,proposal_factors=[1.,.5,1.25],
    direction_bins=128,use_kdtree_filter=False,intrinsics_scale=1.,
    history='all_generated',noise='candidate_index',selection_constraint='one_per_target')
VARIANTS={
    'cover_grouped_all6':dict(DEFAULTS),
    'cover_grouped_real6':dict(DEFAULTS,history='real_only'),
    'cover_grouped_latest6':dict(DEFAULTS,history='latest_generated'),
    'random_grouped6':dict(DEFAULTS,mode='random'),
}


def validate_options(options):
    if set(options)!=set(DEFAULTS) or options['mode'] not in ('cover','random','fixed'):
        raise ValueError('Explicit grouped COVER v2 configuration required')
    if options['history'] not in ('all_generated','real_only','latest_generated'):
        raise ValueError('Unknown coverage-history policy')
    if type(options['random_seed']) is not int or options!=dict(DEFAULTS,mode=options['mode'],
            history=options['history'],random_seed=options['random_seed']):
        raise ValueError('Grouped v2 preserves the official score, pool and generation budget')


def build_pool(cameras,plan,round_index,options,distance=.5):
    validate_options(options)
    # Reuse the exact v1 proposals and their candidate identities/noise seeds.
    compatible=dict(original_pool.DEFAULTS,mode=options['mode'],random_seed=options['random_seed'])
    candidates,fixed=original_pool.build_pool(cameras,plan,round_index,compatible,distance)
    groups=target_groups(candidates,fixed)
    if len(groups)!=len(plan['targets']):raise ValueError('Target budget changed')
    return candidates,fixed


def target_groups(candidates,fixed_indices):
    if len(set(fixed_indices))!=len(fixed_indices):raise ValueError('Duplicate default target')
    expected=[candidates[i]['target_index'] for i in fixed_indices]
    if len(set(expected))!=len(expected):raise ValueError('Default cameras must have one slot per target')
    if [c.get('candidate_index') for c in candidates]!=list(range(len(candidates))):
        raise ValueError('Candidate order/indices changed')
    if len({c['candidate_id'] for c in candidates})!=len(candidates):raise ValueError('Duplicate candidate identity')
    groups={key:[] for key in expected}
    for i,row in enumerate(candidates):
        if row['target_index'] not in groups:raise ValueError('Unknown target group')
        groups[row['target_index']].append(i)
    return groups


def history_rows(cameras,previous_rounds,options):
    validate_options(options)
    if options['history']=='real_only':retained=[]
    elif options['history']=='latest_generated':retained=previous_rounds[-1:]
    else:retained=previous_rounds
    return original_pool.history_rows(cameras,retained)


def indices_from_scores(candidates,records,options,round_index,fixed_indices):
    """Use official k=1 selector within each target; no custom score formula."""
    validate_options(options);groups=target_groups(candidates,fixed_indices)
    if [r['candidate_id'] for r in records]!=[c['candidate_id'] for c in candidates]:
        raise ValueError('Missing or reordered scores')
    values=[]
    for record in records:
        value=record['score'];pixels=record['valid_pixels']
        if type(pixels) is not int or pixels<0 or ((value is None)!=(pixels==0)):
            raise ValueError('Invalid empty-view evidence')
        if value is not None and (not np.isfinite(value) or not 0<=value<=1.00001):
            raise ValueError('Invalid coverage score')
        values.append(float('inf') if value is None else value)
    class CachedModel:
        device='cpu'
        def update_view_attributes(self,cameras):raise RuntimeError('Coverage must be built once before group selection')
        def view_metric_score_for_camera(self,camera,intrinsics_scale=1.):
            return torch.tensor(values[camera.row['candidate_index']],dtype=torch.float64)
    namespace=selectors(CachedModel,random.Random(options['random_seed']+round_index))
    model=CachedModel();manager=SimpleNamespace(train_dataset=SimpleNamespace(cameras=Cameras(candidates,1,1)))
    cover=namespace['VanillaViewSelector'](view_metric='coverage',use_kdtree_filter=False,intrinsics_scale=1.)
    uniform=namespace['RandomViewSelector'](use_kdtree_filter=False)
    selected=[]
    for default,(target,indices) in zip(fixed_indices,groups.items()):
        eligible=[i for i in indices if np.isfinite(values[i])]
        if not eligible:raise RuntimeError(f'No nonempty candidate for target {target}; no cross-target fallback')
        if options['mode']=='cover':
            chosen=cover.select_views([],eligible,1,model=model,datamanager=manager)
        elif options['mode']=='random':chosen=uniform.select_views([],eligible,1)
        else:chosen=[default]
        if len(chosen)!=1 or chosen[0] not in eligible:raise RuntimeError('Invalid grouped selection')
        selected.extend(chosen)
    if len(selected)!=len(fixed_indices) or len(set(selected))!=len(selected):
        raise RuntimeError('Generation budget or group uniqueness violated')
    return selected


@torch.no_grad()
def rank(scene,history,candidates,width,height,options,round_index,fixed_indices):
    validate_options(options)
    model=Model(scene,options)
    model.update_view_attributes([Camera(row,width,height) for row in history])
    for row in candidates:model.view_metric_score_for_camera(Camera(row,width,height))
    indices=indices_from_scores(candidates,model.calls,options,round_index,fixed_indices)
    diagnostics=dict(gaussians=len(model.means),direction_bins=128,history_cameras=len(history),
        observed_direction_cells=int((model.view_attributes>0).sum().item()),scores=model.calls,
        selected_target_count=len({candidates[i]['target_index'] for i in indices}),
        history_policy=options['history'],selection_constraint='one_per_target')
    return indices,diagnostics
