"""Replay model action bounds and numerical evidence before independent evaluation."""
import gc
from pathlib import Path
import numpy as np
import torch

from ...protocol import ROOT,read_json,write_json,sha256
from ...engine import Scene
from ..cover_planning.pool import DEFAULTS as POOL_OPTIONS,build_pool,selected_views,history_rows
from ..cover_grouped.policy import target_groups,rank,DEFAULTS as COVER_OPTIONS
from .geometry import Evidence,critic,scaled_camera
from .policy import parse_response,guard_actions,cap_level,validate_options

def audit(run):
    run=Path(run);identity=read_json(run/'agentic_config.json');options=identity['options'];validate_options(options)
    for name,digest in identity['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Agent source changed: '+name)
    cfg=read_json(run/'config.json');training=read_json(run/'training_manifest.json');plan=read_json(run/'view_targets.json')
    prepared=Path(read_json(run/'provenance.json')['prepared']);memory=read_json(run/'agentic/memory.json')
    if len(memory['rounds'])!=6:raise ValueError('Incomplete agent memory')
    evidence=Evidence(training,prepared,options['feature_width'],options['reference_count']);expected={};summary=[]
    for index in range(1,7):
        folder=run/'agentic'/f'round_{index}';record=read_json(run/f'round_{index}/planning.json')
        features=read_json(folder/'features.json');request=read_json(folder/'request.json');response=read_json(folder/'response.json')
        for filename,key in [('features.json','features_sha256'),('request.json','request_sha256'),('response.json','response_sha256'),('contact_sheet.jpg','contact_sheet_sha256')]:
            if sha256(folder/filename)!=record[key]:raise ValueError('Agent evidence changed: '+filename)
        candidates,fixed=build_pool(training['cameras'],plan,index,dict(POOL_OPTIONS),cfg['official_shift_distance'])
        groups=target_groups(candidates,fixed)
        if candidates!=record['candidates'] or fixed!=record['fixed']:raise ValueError('Candidate pool changed')
        history=request['memory']
        if history!=[dict(round=r['round'],cap_level=r['cap_level'],feedback=r['feedback'],targets=r['targets']) for r in memory['rounds'][max(0,index-3):index-1]]:
            raise ValueError('Model memory differs from real recorded feedback')
        level=cap_level(history,options)
        actions,_=parse_response(response['raw'],groups)
        indices,bounds=guard_actions(actions,features,fixed,groups,level,options)
        if indices!=record['selected_indices'] or indices!=response['selected'] or bounds!=response['bounds']:
            raise ValueError('Model actions/cap cannot be replayed')
        if not response.get('actual_model_inference') or request.get('test_rgb_used') is not False or record.get('test_rgb_used') is not False:
            raise ValueError('Invalid model/held-out RGB identity')
        if record['generation_seeds']!=[cfg['seed']+10000*index+i for i in range(len(fixed))]:raise ValueError('Target-paired noise changed')
        parent=run/f'R{index-1}/model.pt'
        if record['parent_sha256']!=sha256(parent):raise ValueError('Wrong generation parent')
        scene=Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg);scene.load(parent,restore_rng=False)
        if index>1:
            previous=memory['rounds'][index-2];saved=np.load(run/'agentic'/f'round_{index-1}/evidence.npz')
            previous_views=read_json(run/f'round_{index-1}/selected_views.json')['views']
            for slot,view in enumerate(previous_views):
                reference=saved['expected'][slot];mask=saved['valid'][slot]
                camera=scaled_camera(view,reference.shape[1],reference.shape[0],training['width'],training['height'])
                rgb,_,_=scene.render_numpy(camera,reference.shape[1],reference.shape[0])
                error=float(np.abs(rgb[mask]-reference[mask]).mean()) if mask.any() else 1.
                if not np.isclose(error,previous['targets'][slot]['after_reference_error'],atol=1e-5,rtol=0):raise ValueError('Post-optimization feedback changed')
        history_cameras=history_rows(training['cameras'],[expected[index-1]] if index>1 else [])
        _,coverage=rank(scene,history_cameras,candidates,training['width'],training['height'],dict(COVER_OPTIONS),index,fixed)
        replay,cache,_=evidence.features(scene,candidates,fixed,plan,coverage['scores'])
        for saved,actual in zip(features,replay):
            for key,value in actual.items():
                if isinstance(value,float):
                    if not np.isclose(value,saved[key],atol=1e-5,rtol=0):raise ValueError('Numerical feature replay differs: '+key)
                elif saved[key]!=value:raise ValueError('Reference identity changed')
        views=selected_views(candidates,indices,index);expected[index]=views
        selected=read_json(run/f'round_{index}/selected_views.json')
        if selected['selection']['planning_sha256']!=sha256(run/f'round_{index}/planning.json'):raise ValueError('Planning file changed')
        for actual,wanted in zip(selected['views'],views):
            if any(actual.get(k)!=v for k,v in wanted.items()):raise ValueError('Selected pose differs from guarded model decision')
        generated=read_json(run/f'round_{index}/generated_views.json')['views']
        feedback=read_json(folder/'generation_feedback.json')
        if feedback['evidence_sha256']!=sha256(folder/'evidence.npz'):raise ValueError('Reference warp evidence changed')
        for slot,(view,i) in enumerate(zip(generated,indices)):
            color,mask=cache[i];actual=critic(view['image'],color,mask,options['min_support'],options['max_critic_error'])
            if any(actual[k]!=feedback['rows'][slot][k] for k in actual):raise ValueError('Generated observation critic changed')
        summary.append(dict(round=index,cap_fraction=bounds['cap_fraction'],changed=bounds['actual_changes'],
            actual_model_inference=True,numerical_features_replayed=True))
        del scene;gc.collect();torch.cuda.empty_cache()
    write_json(run/'agentic_audit.json',dict(passed=True,rounds=summary,test_rgb_used=False,
        numerical_feature_replay=True,action_bounds_replayed=True,unchanged_baseline_training=True))
    return expected
