"""Agent-owned camera plans; only syntax, resources and camera validity are enforced."""
import copy
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from ...protocol import validate_pose
from ...view_targets import estimated_to_reference
from .camera_identity import validate_selection

DEFAULTS=dict(version=4,feature_width=160,reference_count=3,max_turns=16,max_candidates_factor=3,max_proposal_per_turn=12,
    max_inspect_per_turn=12,max_recall_rounds=2,max_recall_targets=12,inspect_widths=[160,256,320],model='Qwen/Qwen3.5-27B',
    model_decoding=dict(do_sample=True,temperature=.7,top_p=.8,top_k=20,repetition_penalty=1.0),
    model_tokens=6144,max_context_tokens=65536,model_image_max_pixels=262144,model_timeout_seconds=1200,seed=42)

def validate_options(options):
    if options!=DEFAULTS:raise ValueError('Explicit autonomous API4 configuration required')

def no_duplicate_keys(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError('Duplicate JSON key: '+key)
        value[key]=item
    return value

def parse(raw):
    value=json.loads(raw,object_pairs_hook=no_duplicate_keys)
    if not isinstance(value,dict):raise ValueError('One JSON object required')
    return value

def schema(state):
    ids=list(state['candidate_ids']);inspect_ids=list(state['observation_ids'])+ids;n=state['budget'];refs=len(state['real'])
    number=dict(type='number');vector=dict(type='array',items=number,minItems=3,maxItems=3)
    integer=lambda maximum:dict(type='integer',enum=list(range(maximum+1)))
    # Integer enums and anchor-specific alternatives express identifier validity
    # to the decoder; numeric min/max alone are not enforced by every backend.
    variants=[]
    for anchor,count in [('real',refs),('target',len(state['targets'])),('previous',len(state['previous'])),('candidate',len(ids))]:
        if count:
            variants.append(dict(type='object',additionalProperties=False,required=['anchor','anchor_id','target','reference','offset','yaw_pitch_roll'],properties=dict(
                anchor=dict(type='string',enum=[anchor]),anchor_id=integer(count-1),
                target=integer(len(state['targets'])-1),reference=integer(refs-1),offset=vector,yaw_pitch_roll=vector)))
    view=dict(oneOf=variants)
    assessment=dict(type='object',additionalProperties=False,required=['observations','allocation_strategy','pose_strategy','risk'],properties=dict(
        observations=dict(type='array',items=dict(type='string',minLength=1,maxLength=200),minItems=2,maxItems=4),
        allocation_strategy=dict(type='string',minLength=1,maxLength=600),pose_strategy=dict(type='string',minLength=1,maxLength=600),risk=dict(type='string',minLength=1,maxLength=400)))
    def command(action,properties,required):
        return dict(type='object',additionalProperties=False,required=['assessment','action','intent']+required,
            properties=dict(assessment=assessment,action=dict(type='string',enum=[action]),intent=dict(type='string',minLength=1,maxLength=280),**properties))
    remaining=n*state['options']['max_candidates_factor']-state['proposed_count']
    propose=command('propose',dict(views=dict(type='array',items=view,minItems=1,uniqueItems=True,maxItems=max(1,min(n,state['options']['max_proposal_per_turn'],remaining)))),['views'])
    inspect=command('inspect',dict(view_ids=dict(type='array',items=dict(type='string',enum=inspect_ids),minItems=1,
        maxItems=min(len(inspect_ids),state['options']['max_inspect_per_turn']),uniqueItems=True),
        width=dict(type='integer',enum=state['options']['inspect_widths'])),['view_ids','width'])
    select=command('select',dict(view_ids=dict(type='array',items=dict(type='string',enum=ids),minItems=n,maxItems=n,uniqueItems=True)),['view_ids'])
    recall=command('recall',dict(rounds=dict(type='array',items=dict(type='integer',enum=state.get('past_round_ids',[])),minItems=1,maxItems=state['options']['max_recall_rounds'],uniqueItems=True),
        targets=dict(type='array',items=integer(n-1),minItems=1,maxItems=min(n,state['options']['max_recall_targets']),uniqueItems=True)),['rounds','targets'])
    if state.get('turn',1)>=state['turn_limit'] and len(ids)>=n:return dict(oneOf=[select])
    return dict(oneOf=([propose] if remaining>0 else [])+[inspect]+([select] if len(ids)>=n else [])+([recall] if state.get('past_round_ids') else []))

def validate_action(value,state):
    action=value.get('action')
    if action not in ('propose','inspect','select','recall'):raise ValueError('action must be propose, inspect, recall or select')
    if state.get('turn',1)>=state['turn_limit'] and len(state['candidate_ids'])>=state['budget'] and action!='select':raise ValueError('Final interaction requires the Agent to submit its own complete select command')
    expected={'assessment','action','intent'}|({'views'} if action=='propose' else {'view_ids','width'} if action=='inspect' else {'rounds','targets'} if action=='recall' else {'view_ids'})
    if set(value)!=expected or not isinstance(value.get('intent'),str) or not value['intent'].strip() or len(value['intent'])>280:raise ValueError('Exact action fields and nonempty intent of at most 280 characters required')
    analysis=value['assessment']
    if not isinstance(analysis,dict) or set(analysis)!={'observations','allocation_strategy','pose_strategy','risk'}:raise ValueError('Structured Agent assessment required')
    if not isinstance(analysis['observations'],list) or not 2<=len(analysis['observations'])<=4 or any(not isinstance(s,str) or not s.strip() or len(s)>200 for s in analysis['observations']):raise ValueError('assessment.observations needs 2..4 evidence statements of at most 200 characters each')
    if any(not isinstance(analysis[k],str) or not analysis[k].strip() or len(analysis[k])>maximum for k,maximum in [('allocation_strategy',600),('pose_strategy',600),('risk',400)]):raise ValueError('Assessment strategy/risk exceeds its declared text resource limit')
    if action=='propose':
        views=value['views']
        maximum=min(state['budget'],state['options']['max_proposal_per_turn'])
        if not isinstance(views,list) or not 1<=len(views)<=maximum:raise ValueError(f'Proposal batch requires 1..{maximum} cameras; propose in several batches and then explicitly select the final budget')
        if state['proposed_count']+len(views)>state['budget']*state['options']['max_candidates_factor']:raise ValueError('Candidate measurement resource budget exhausted; select from measured IDs')
        for slot,v in enumerate(views):
            if not isinstance(v,dict) or set(v)!={'anchor','anchor_id','target','reference','offset','yaw_pitch_roll'}:raise ValueError(f'views[{slot}] needs exactly anchor, anchor_id, target, reference, offset, yaw_pitch_roll')
            if v['anchor'] not in ('real','target','previous','candidate'):raise ValueError('Unknown anchor frame')
            count=len(state['real']) if v['anchor']=='real' else len(state['previous']) if v['anchor']=='previous' else len(state['candidate_ids']) if v['anchor']=='candidate' else len(state['targets'])
            for field,total in [('anchor_id',count),('target',len(state['targets'])),('reference',len(state['real']))]:
                if type(v[field]) is not int or not 0<=v[field]<total:raise ValueError(f'views[{slot}].{field}={v[field]} outside 0..{total-1} for {v["anchor"]}')
            for field in ('offset','yaw_pitch_roll'):
                if not isinstance(v[field],list) or len(v[field])!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in v[field]):raise ValueError(f'views[{slot}].{field} must be three finite numbers')
    elif action=='recall':
        for field,valid,maximum in [('rounds',state.get('past_round_ids',[]),state['options']['max_recall_rounds']),('targets',list(range(state['budget'])),state['options']['max_recall_targets'])]:
            values=value[field]
            if not isinstance(values,list) or not 1<=len(values)<=maximum or any(type(v) is not int or v not in valid for v in values) or len(set(values))!=len(values):raise ValueError('Invalid recall '+field)
    else:
        ids=value['view_ids']
        available=state['candidate_ids'] if action=='select' else state['observation_ids']+state['candidate_ids']
        if not isinstance(ids,list) or any(not isinstance(i,str) or i not in available for i in ids):raise ValueError('Use measured p IDs for selection; g IDs are observation probes only')
        if len(set(ids))!=len(ids):raise ValueError('view_ids contains duplicate IDs; each selected observation must have a unique ID')
        if action=='select' and len(ids)!=state['budget']:raise ValueError(f'select requires exactly {state["budget"]} unique IDs; received {len(ids)}')
        if action=='select':
            by={r['candidate_id']:r for r in state['candidate_rows']}
            validate_selection([by[cid] for cid in ids],state['spacing'])
        if action=='inspect' and (not 1<=len(ids)<=state['options']['max_inspect_per_turn'] or type(value['width']) is not int or value['width'] not in state['options']['inspect_widths']):raise ValueError('Invalid inspection width or request size')
    return value

def spacing(cameras):
    centers=np.asarray([r['c2w'] for r in cameras])[:,:3,3];d=np.linalg.norm(centers[:,None]-centers[None],axis=-1)
    np.fill_diagonal(d,np.inf);return max(float(np.median(d.min(1))),1e-6)

def initial_state(training,plan,index,previous,options):
    validate_options(options)
    real=training['cameras'];centers=np.asarray([r['c2w'] for r in real])[:,:3,3];goals=[]
    for slot,target in enumerate(plan['targets']):
        pose=np.asarray(target['c2w']);ref=real[int(np.argmin(np.linalg.norm(centers-pose[:3,3],axis=1)))]
        goals.append(dict(candidate_id=f'g{slot:03d}',candidate_index=slot,selection_policy='observation_only',
            target_name=target['name'],target_index=slot,reference_name=ref['name'],K=ref['K'],c2w=pose.tolist(),
            planning_c2w=target['reference_c2w'],proposal_source='known_target_observation_only',generation_slot=None))
    return dict(budget=len(plan['targets']),real=training['cameras'],targets=plan['targets'],previous=previous or [],
        goals=goals,observation_ids=[r['candidate_id'] for r in goals],candidate_ids=[],proposed_count=0,
        options=options,spacing=spacing(training['cameras']),round=index,turn_limit=options['max_turns'])

def bind_views(views,state,plan):
    result=[]
    for spec in views:
        bank=state['real'] if spec['anchor']=='real' else state['targets'] if spec['anchor']=='target' else state['candidate_rows'] if spec['anchor']=='candidate' else state['previous']
        anchor=np.asarray(bank[spec['anchor_id']]['c2w'],dtype=float);pose=anchor.copy()
        pose[:3,3]+=anchor[:3,:3]@np.asarray(spec['offset'],dtype=float)*state['spacing']
        pose[:3,:3]=anchor[:3,:3]@Rotation.from_euler('yxz',spec['yaw_pitch_roll'],degrees=True).as_matrix();validate_pose(pose)
        with np.errstate(over='ignore'):
            if not np.isfinite(pose.astype(np.float32)).all():raise ValueError('Camera pose cannot be represented by the renderer float32 dtype')
        ref=state['real'][spec['reference']];target=state['targets'][spec['target']]
        result.append(dict(candidate_id=f'p{state["proposed_count"]+len(result):03d}',candidate_index=len(state['candidate_ids'])+len(result),
            selection_policy='agentic_autonomous',target_name=target['name'],target_index=spec['target'],
            reference_name=ref['name'],K=ref['K'],c2w=pose.tolist(),planning_c2w=estimated_to_reference(pose,plan['alignment']).tolist(),
            start_name=f'agent_anchor:{spec["anchor"]}:{spec["anchor_id"]}',start_planning_c2w=estimated_to_reference(anchor,plan['alignment']).tolist(),
            shift_distance=None,motion_action='AGENT_PROPOSED',proposal_source='agent_continuous_parameters',agent_spec=copy.deepcopy(spec),generation_slot=None))
    return result

def selected_views(candidates,ids,index):
    by={r['candidate_id']:r for r in candidates}
    return [dict(copy.deepcopy(by[cid]),id=f'r{index}_target{slot:03d}',generation_slot=slot) for slot,cid in enumerate(ids)]
