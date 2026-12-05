"""Replay trajectories, numerical evidence, model reasons and paired feedback."""
import copy
import gc
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from ...protocol import ROOT,read_json,write_json,sha256
from ...engine import Scene
from ..cover_planning.pool import selected_views,history_rows
from ..cover_grouped.policy import target_groups,rank,DEFAULTS as COVER
from .trajectory import build_pool
from .geometry import Evidence
from .features import calibrate
from .policy_v2 import validate_options,cap_level,decision_context,parse_response,guard_actions,summarize_feedback
from .generation_v2 import update_post,image_error
from .resolution import replay as replay_decisions,target_trace

def equal(actual,expected,label):
    if isinstance(expected,dict):
        if set(actual)!=set(expected):raise ValueError('Keys differ: '+label)
        for key in expected:equal(actual[key],expected[key],label+'/'+str(key))
    elif isinstance(expected,list):
        if len(actual)!=len(expected):raise ValueError('Length differs: '+label)
        for i,(a,b) in enumerate(zip(actual,expected)):equal(a,b,label+'/'+str(i))
    elif isinstance(expected,float):
        if not np.isclose(actual,expected,atol=1e-5,rtol=0):raise ValueError('Numerical replay differs: '+label)
    elif actual!=expected:raise ValueError('Value differs: '+label)

def draft_changes(raw):
    decoder=json.JSONDecoder()
    for i,char in enumerate(raw):
        if char!='{':continue
        try:value,_=decoder.raw_decode(raw[i:])
        except ValueError:continue
        if isinstance(value,dict) and isinstance(value.get('changes'),list):return value['changes']
    return []

def audit(run):
    run=Path(run);identity=read_json(run/'agentic_config.json');options=identity['options'];validate_options(options)
    for name,digest in identity['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Agent source changed: '+name)
    cfg=read_json(run/'config.json');training=read_json(run/'training_manifest.json');plan=read_json(run/'view_targets.json')
    prepared=Path(read_json(run/'provenance.json')['prepared']);memory=read_json(run/'agentic/memory.json')
    if memory['schema']!=2 or len(memory['rounds'])!=6:raise ValueError('Incomplete v2 memory')
    evidence=Evidence(training,prepared,options['feature_width'],options['reference_count']);expected={};summaries=[];previous=None
    for index in range(1,7):
        folder=run/'agentic'/f'round_{index}';record=read_json(run/f'round_{index}/planning.json')
        request=read_json(folder/'request.json');response=read_json(folder/'response.json');features=read_json(folder/'features.json')
        before=read_json(folder/'memory_before.json')
        for filename,key in [('memory_before.json','memory_before_sha256'),('features.json','features_sha256'),('request.json','request_sha256'),('response.json','response_sha256'),('contact_sheet.jpg','contact_sheet_sha256')]:
            if sha256(folder/filename)!=record[key]:raise ValueError('Evidence changed: '+filename)
        equal(before['rounds'],memory['rounds'][:index-1],'memory_before')
        candidates,fixed=build_pool(training['cameras'],plan,index,options,cfg['official_shift_distance'],previous)
        if candidates!=record['candidates'] or fixed!=record['fixed']:raise ValueError('Stateful trajectory cannot be replayed')
        groups=target_groups(candidates,fixed);level=cap_level(before['rounds'],options)
        if memory['rounds'][index-1]['cap_level']!=level or request['cap_level']!=level:raise ValueError('Adaptive cap transition differs')
        context=decision_context(features,fixed,groups,level,before['rounds'],index,options)
        if context!=request['context']:raise ValueError('Model context or factual memory differs')
        if not response['actual_model_inference'] or not response['semantic_validation_passed'] or request['test_rgb_used'] is not False:
            raise ValueError('Invalid model/test RGB identity')
        if request['features']!=features or request['fixed']!=fixed or {int(k):v for k,v in request['groups'].items()}!=groups:
            raise ValueError('Resolution input differs from replayed scene evidence')
        actions,indices,bounds,resolution=replay_decisions(response['drafts'],request)
        if response['raw']!=response['drafts'][-1]['raw'] or response['attempts']!=len(response['drafts']):
            raise ValueError('Final raw model output or attempt count differs')
        if {int(k):v for k,v in response['actions'].items()}!=actions or response['resolution']!=resolution:
            raise ValueError('Executed action rejection cannot be replayed')
        if indices!=record['selected_indices'] or indices!=response['selected'] or bounds!=response['bounds'] or record['bounds']!=bounds:
            raise ValueError('Executed actions do not match validated model output')
        if record['generation_seeds']!=[cfg['seed']+10000*index+i for i in range(len(fixed))]:raise ValueError('Diffusion seed pairing changed')
        parent=run/f'R{index-1}/model.pt'
        if sha256(parent)!=record['parent_sha256']:raise ValueError('Wrong parent checkpoint')
        scene=Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg);scene.load(parent,restore_rng=False)
        _,coverage=rank(scene,history_rows(training['cameras'],[previous] if previous else []),candidates,training['width'],training['height'],dict(COVER,history='latest_generated'),index,fixed)
        replay,cache,_=evidence.features(scene,candidates,fixed,plan,coverage['scores'])
        replay,scales=calibrate(replay,candidates,fixed,before['rounds'],index,options)
        equal(features,replay,'features')
        views=selected_views(candidates,indices,index);expected[index]=views;previous=views
        selected=read_json(run/f'round_{index}/selected_views.json')
        if selected['selection']['planning_sha256']!=sha256(run/f'round_{index}/planning.json'):raise ValueError('Planning identity changed')
        if len(selected['views'])!=len(views):raise ValueError('Generation budget changed')
        for actual,wanted in zip(selected['views'],views):
            if any(actual.get(k)!=v for k,v in wanted.items()):raise ValueError('Executed pose metadata differs')
        feedback=read_json(folder/'generation_feedback.json');arrays=np.load(folder/'evidence.npz')
        if sha256(folder/'evidence.npz')!=feedback['evidence_sha256']:raise ValueError('Paired reference evidence changed')
        generated=read_json(run/f'round_{index}/generated_views.json')['views']
        for slot,(view,i) in enumerate(zip(generated,indices)):
            expected_rgb,mask=cache[i];goal,goal_mask=cache[fixed[slot]]
            for a,b in [(arrays['selected_expected'][slot],expected_rgb),(arrays['selected_valid'][slot],mask),
                        (arrays['goal_expected'][slot],goal),(arrays['goal_valid'][slot],goal_mask)]:
                if not np.array_equal(a,b):raise ValueError('Real-reference warp differs')
            image=np.asarray(Image.open(view['image']).convert('RGB').resize((evidence.width,evidence.height),Image.Resampling.BILINEAR),dtype=np.float32)/255
            error=image_error(image,expected_rgb,mask);row=feedback['targets'][slot];base=features[fixed[slot]]
            equal(row['generated_error'],error,'critic_error')
            equal(row['before_selected_error'],features[i]['render_reference_error'],'selected_before')
            equal(row['generated_gain'],features[i]['render_reference_error']-error,'generated_gain')
            equal(row['before_goal_error'],base['render_reference_error'],'goal_before')
            safe=error<=features[i]['render_reference_error']+max(.005,.5*base['multi_reference_error']) and features[i]['support']>=max(options['min_absolute_support'],base['support']*options['min_relative_support'])
            if row['safe']!=bool(safe) or row['executed_action']!=candidates[i]['motion_action'] or row['modified']!=(i!=fixed[slot]):raise ValueError('Factual action feedback changed')
            proposed,veto=target_trace(response,slot,candidates,i)
            if row['proposed_action']!=proposed or row['veto_reason']!=veto or row['reason']!=(actions[slot]['reason'] if slot in actions else 'KEEP_BASELINE'):
                raise ValueError('Proposed/executed/vetoed memory trace differs')
        equal(feedback['summary'],summarize_feedback(feedback['targets']),'generation_summary')
        post_memory=copy.deepcopy(before);entry=copy.deepcopy(memory['rounds'][index-1]);entry['targets']=copy.deepcopy(feedback['targets']);entry['feedback']=feedback['summary'];post_memory['rounds'].append(entry)
        scene.load(run/f'R{index}/model.pt',restore_rng=False);update_post(scene,training,run/'agentic',post_memory,write=False)
        equal(post_memory['rounds'][-1],memory['rounds'][index-1],'paired_post_feedback')
        if index==6 and indices!=fixed:raise ValueError('Final baseline endpoint refresh missing')
        summaries.append(dict(round=index,cap_fraction=options['cap_levels'][level],changed=bounds['actual_changes'],
            model_attempts=response['attempts'],semantic_reasons_verified=True,continuous_trajectory_verified=True,
            numeric_features_replayed=True,paired_goal_feedback_replayed=True))
        del scene;gc.collect();torch.cuda.empty_cache()
    write_json(run/'agentic_audit.json',dict(passed=True,version=2,rounds=summaries,test_rgb_used=False,
        final_baseline_endpoint_refreshed=True,unmodified_optimizer_loss_generator=True))
    return expected
