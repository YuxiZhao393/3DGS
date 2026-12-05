"""Independent replay of autonomous tool calls, camera poses and raw measurements."""
import copy
import gc
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from ...protocol import ROOT,read_json,write_json,sha256
from ...engine import Scene
from .autonomous_contract import initial_state,parse,validate_action,bind_views,schema,selected_views,validate_options,spacing
from .autonomous_measure import Measurements
from .autonomous_session import observation,history_entry
from .generation_v4 import error,update_post
from .camera_identity import POLICY,validate_proposal,validate_selection,rejected_action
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

def replay_decision(folder,training,plan,index,previous,options,memory,measurements=None):
    folder=Path(folder);decision=read_json(folder/'decision.json');state=initial_state(training,plan,index,previous,options)
    candidates=[];state.update(candidate_rows=candidates,memory=memory,past_round_ids=[r['round'] for r in memory['rounds']]);first=read_json(folder/'turn_1_request.json')
    saved_table=first['observation']['raw_measurements']
    raw=measurements.measure(state['goals']) if measurements else [dict(zip(saved_table['columns'],r)) for r in saved_table['rows']]
    images=[str(folder/'real_observations.jpg'),str(folder/'target_observations.jpg')];history=[];last=None;committed=None
    for slot,entry in enumerate(decision['transcript'],1):
        state['turn']=slot
        request=read_json(folder/f'turn_{slot}_request.json');response=read_json(folder/f'turn_{slot}_response.json');saved=read_json(folder/f'turn_{slot}_tool.json')
        if entry['turn']!=slot or entry['response']!=response or entry['result']!=saved or response.get('actual_model_inference') is not True:raise ValueError('Autonomous transcript differs')
        if request['schema']!=schema(state) or request['options']!=options or request['seed']!=options['seed']+10000*index+slot:raise ValueError('Autonomous schema or seed differs')
        if request.get('previous_response')!=(decision['transcript'][slot-2]['response']['raw'] if slot>1 else None):raise ValueError('Agent conversational feedback link differs')
        expected=observation(state,candidates,raw,memory,history,images,last);equal(request['observation'],expected,'autonomous_observation')
        command=None;facts=None;rows=None
        try:
            command=parse(response['raw']);validate_action(command,state)
            if command['action']=='propose':
                rows=bind_views(command['views'],state,plan)
                validate_proposal(rows,candidates,state['spacing'])
                facts=measurements.measure(rows) if measurements else saved['measurements']
            elif command['action']=='inspect':
                by={r['candidate_id']:r for r in state['goals']+candidates};rows=[by[i] for i in command['view_ids']]
                facts=measurements.measure(rows,command['width']) if measurements else saved['measurements']
        except (ValueError,KeyError,TypeError) as exc:
            rejection=rejected_action(exc,state)
            equal(saved,rejection,'rejected_action')
        else:
            if not saved['accepted'] or saved['action']!=command['action']:raise ValueError('Valid command was not executed')
            if command['action']=='propose':
                equal(saved['measurements'],facts,'proposed_measurements')
                if saved['new_ids']!=[r['candidate_id'] for r in rows]:raise ValueError('Proposed candidate IDs differ')
                candidates.extend(rows);raw.extend(facts);state['candidate_ids'].extend(r['candidate_id'] for r in rows);state['proposed_count']+=len(rows)
            elif command['action']=='inspect':equal(saved['measurements'],facts,'inspection_measurements')
            elif command['action']=='recall':
                expected_entries=[]
                for entry_memory in memory['rounds']:
                    if entry_memory['round'] in command['rounds']:
                        expected_entries.append(dict(round=entry_memory['round'],agent_intent=entry_memory['agent_intent'],
                            selected_feedback=[r for r in entry_memory['selected_feedback'] if r['target_index'] in command['targets']],
                            target_feedback=[r for r in entry_memory['target_feedback'] if r['target_index'] in command['targets']]))
                equal(saved['recalled_rounds'],expected_entries,'recalled_memory')
            else:
                if saved['selected_ids']!=command['view_ids'] or slot!=len(decision['transcript']):raise ValueError('Final batch differs from Agent selection')
                committed=command['view_ids']
        if command!=entry['command']:raise ValueError('Parsed command differs from raw model response')
        history.append(history_entry(slot,command,response,saved))
        last={k:v for k,v in saved.items() if k!='contact_sheets'}
        if saved.get('contact_sheets'):images=[str(folder/'real_observations.jpg'),str(folder/'target_observations.jpg')]+saved['contact_sheets']
    if committed is None or committed!=decision['selected_ids'] or candidates!=decision['candidates']:raise ValueError('Autonomous final cameras cannot be replayed')
    if len(decision['transcript'])>state['turn_limit']:raise ValueError('Planning exceeded bounded repair turns')
    validate_selection([next(r for r in candidates if r['candidate_id']==cid) for cid in committed],state['spacing'])
    equal(decision['raw_measurements'],raw,'all_raw_measurements')
    if decision['automatic_fallback'] or decision['program_rankings_used'] or decision['program_replacement_cap_used']:raise ValueError('A programmed selection policy was used')
    return decision

def audit(run):
    run=Path(run);identity=read_json(run/'agentic_config.json');options=identity['options'];validate_options(options)
    for name,digest in identity['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Autonomous source changed: '+name)
    cfg=read_json(run/'config.json');training=read_json(run/'training_manifest.json');plan=read_json(run/'view_targets.json')
    prepared=Path(read_json(run/'provenance.json')['prepared']);memory=read_json(run/'agentic/memory.json')
    if memory['schema']!=4 or len(memory['rounds'])!=cfg['rounds']:raise ValueError('Incomplete autonomous memory')
    expected={};previous=None;summaries=[]
    for index in range(1,cfg['rounds']+1):
        folder=run/'agentic'/f'round_{index}';record=read_json(run/f'round_{index}/planning.json');before=read_json(folder/'memory_before.json')
        equal(before['rounds'],memory['rounds'][:index-1],'memory_before')
        for name,digest in record['transcript_files_sha256'].items():
            if sha256(folder/name)!=digest:raise ValueError('Autonomous evidence file changed: '+name)
        parent=run/f'R{index-1}/model.pt'
        if sha256(parent)!=record['parent_sha256']:raise ValueError('Wrong planning parent checkpoint')
        scene=Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg);scene.load(parent,restore_rng=False)
        measurements=Measurements(scene,training,prepared,options,previous)
        decision=replay_decision(folder,training,plan,index,previous,options,before,measurements)
        if record['selected_ids']!=decision['selected_ids'] or record['candidates']!=decision['candidates'] or sha256(folder/'decision.json')!=record['decision_sha256']:raise ValueError('Executed plan differs from Agent decision')
        views=selected_views(decision['candidates'],decision['selected_ids'],index)
        identity_summary=validate_selection(views,spacing(training['cameras']))
        expected[index]=views;previous=views
        actual=read_json(run/f'round_{index}/selected_views.json')
        if actual['selection']['planning_sha256']!=sha256(run/f'round_{index}/planning.json'):raise ValueError('Selected plan identity differs')
        for row,wanted in zip(actual['views'],views):
            if any(row.get(k)!=v for k,v in wanted.items()):raise ValueError('Executed camera differs from Agent camera')
        if len(actual['views'])!=len(views) or len(views)!=len(plan['targets']):raise ValueError('Generation budget changed')
        validate_selection(actual['views'],spacing(training['cameras']))
        if record.get('camera_identity')!=identity_summary:raise ValueError('Selected physical camera identity changed')
        if record['generation_seeds']!=[cfg['seed']+10000*index+i for i in range(len(views))]:raise ValueError('Generation seeds changed')
        feedback=read_json(folder/'generation_feedback.json');arrays=np.load(folder/'evidence.npz');generated=read_json(run/f'round_{index}/generated_views.json')['views']
        by_raw={r['candidate_id']:r for r in decision['raw_measurements']}
        for kind,ids,rows in [('selected',decision['selected_ids'],feedback['selected_feedback']),('goal',record['goal_ids'],feedback['target_feedback'])]:
            for slot,(cid,row) in enumerate(zip(ids,rows)):
                image,valid=measurements.cache[cid]
                if not np.array_equal(arrays[kind+'_expected'][slot],image) or not np.array_equal(arrays[kind+'_valid'][slot],valid):raise ValueError('Reference projection evidence changed')
                equal(row['before_error'],by_raw[cid]['render_reference_error'],'before_error')
                if kind=='selected':
                    rgb=np.asarray(Image.open(generated[slot]['image']).convert('RGB').resize((image.shape[1],image.shape[0]),Image.Resampling.BILINEAR),dtype=np.float32)/255
                    equal(row['generated_error'],error(rgb,image,valid),'generated_error')
        test_memory=dict(schema=4,rounds=[copy.deepcopy(feedback)])
        scene.load(run/f'R{index}/model.pt',restore_rng=False);update_post(scene,training,run/'agentic',test_memory,write=False)
        equal(test_memory['rounds'][0],memory['rounds'][index-1],'autonomous_post_feedback')
        summaries.append(dict(round=index,planning_turns=len(decision['transcript']),candidate_count=len(decision['candidates']),
            agent_proposed_selected=sum(v['proposal_source']=='agent_continuous_parameters' for v in views),
            distinct_target_count=len({v['target_index'] for v in views}),
            unique_pose_count=identity_summary['unique_pose_count'],
            unique_camera_count=identity_summary['unique_camera_count'],
            unique_camera_reference_pairs=identity_summary['unique_camera_reference_pairs'],
            duplicate_pose_reference_groups=identity_summary['duplicate_pose_reference_groups'],
            all_planning_actions_replayed=True))
        del scene,measurements;gc.collect();torch.cuda.empty_cache()
    write_json(run/'agentic_audit.json',dict(passed=True,version=4,rounds=summaries,test_rgb_used=False,
        program_rankings_used=False,program_replacement_cap_used=False,identity_policy=POLICY,
        agent_owned_proposals_and_allocation=True,unmodified_optimizer_loss_generator=True))
    return expected
