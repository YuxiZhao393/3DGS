"""Autonomous tool-calling view planning around unchanged six-round optimization."""
import copy
import gc
import os
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from ... import pipeline
from ...protocol import ROOT,read_json,write_json,sha256
from .autonomous_contract import selected_views,spacing
from .camera_identity import validate_selection
from .autonomous_measure import Measurements
from .autonomous_session import plan_round
from .geometry import scaled_camera

def error(image,expected,mask):
    return float(np.abs(image[mask]-expected[mask]).mean()) if mask.any() else None

def update_post(scene,training,root,memory,write=True):
    if not memory['rounds'] or memory['rounds'][-1]['post_optimization_measured']:return memory
    entry=memory['rounds'][-1];index=entry['round'];folder=root/f'round_{index}';data=np.load(folder/'evidence.npz')
    record=read_json(root.parent/f'round_{index}/planning.json');by={r['candidate_id']:r for r in record['observation_probes']+record['candidates']}
    for kind,rows in [('selected',entry['selected_feedback']),('goal',entry['target_feedback'])]:
        for slot,row in enumerate(rows):
            camera=by[row['candidate_id']];expected=data[kind+'_expected'][slot];valid=data[kind+'_valid'][slot]
            scaled=scaled_camera(camera,expected.shape[1],expected.shape[0],training['width'],training['height'])
            rgb,_,_=scene.render_numpy(scaled,expected.shape[1],expected.shape[0]);after=error(rgb,expected,valid)
            row['after_error']=after;row['measured_error_reduction']=row['before_error']-after if row['before_error'] is not None and after is not None else None
    entry['post_optimization_measured']=True
    if write:write_json(folder/'post_feedback.json',entry);write_json(root/'memory.json',memory)
    return memory

def finalize_feedback(run):
    from ...engine import Scene
    run=Path(run);root=run/'agentic';memory=read_json(root/'memory.json')
    if memory['rounds'][-1]['post_optimization_measured']:return
    training=read_json(run/'training_manifest.json');cfg=read_json(run/'config.json');prepared=Path(read_json(run/'provenance.json')['prepared'])
    scene=Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg);scene.load(run/'R6/model.pt',restore_rng=False)
    update_post(scene,training,root,memory);del scene;gc.collect();torch.cuda.empty_cache()

def generate(original,scene,manifest,cfg,prepared,output,round_index,checkpoint,view_plan=None,previous_views=None,*,options,resources):
    started=time.monotonic();output=Path(output);root=output.parent/'agentic';root.mkdir(exist_ok=True);folder=root/f'round_{round_index}';folder.mkdir(exist_ok=False)
    memory=read_json(root/'memory.json') if (root/'memory.json').exists() else dict(schema=4,dataset=manifest['dataset'],rounds=[])
    if len(memory['rounds'])!=round_index-1:raise ValueError('Autonomous memory timeline differs')
    update_post(scene,manifest,root,memory);write_json(folder/'memory_before.json',memory)
    measurements=Measurements(scene,manifest,prepared,options,previous_views);gc.collect();torch.cuda.empty_cache()
    decision=plan_round(scene,manifest,view_plan,round_index,previous_views,options,resources,memory,folder,measurements)
    candidates=decision['candidates'];ids=decision['selected_ids'];chosen=selected_views(candidates,ids,round_index)
    # Defence at the diffusion boundary, including callers bypassing dispatch.
    identity=validate_selection(chosen,spacing(manifest['cameras']))
    goal_ids=[f'g{i:03d}' for i in range(len(view_plan['targets']))]
    record=dict(version=4,round=round_index,candidates=candidates,observation_probes=decision['observation_probes'],selected_ids=ids,goal_ids=goal_ids,
        parent_sha256=sha256(checkpoint),memory_before_sha256=sha256(folder/'memory_before.json'),decision_sha256=sha256(folder/'decision.json'),
        options=options,camera_identity=identity,all_planning_choices_owned_by_agent=True,test_rgb_used=False,
        generation_seeds=[cfg['seed']+10000*round_index+i for i in range(len(ids))],
        transcript_files_sha256={str(p.relative_to(folder)):sha256(p) for p in folder.glob('*') if p.is_file() and p.name!='model.log'})
    def select(*args,**kwargs):
        write_json(output/'planning.json',record)
        return copy.deepcopy(chosen),dict(policy='agentic_autonomous',selected=len(ids),candidates=len(candidates),
            planning_sha256=sha256(output/'planning.json'),test_rgb_used=False,agent_chosen_target_allocation=True)
    with patch.object(pipeline,'select_official_views',select):
        generated,stats=original(scene,manifest,cfg,prepared,output,round_index,checkpoint,view_plan=view_plan,previous_views=previous_views)
    by_raw={r['candidate_id']:r for r in decision['raw_measurements']};selected_feedback=[];target_feedback=[];arrays={}
    for kind,camera_ids in [('selected',ids),('goal',goal_ids)]:
        expected_all=[];valid_all=[]
        for slot,cid in enumerate(camera_ids):
            expected,valid=measurements.cache[cid];row=dict(candidate_id=cid,before_error=by_raw[cid]['render_reference_error'])
            if kind=='selected':
                rgb=np.asarray(Image.open(generated[slot]['image']).convert('RGB').resize((expected.shape[1],expected.shape[0]),Image.Resampling.BILINEAR),dtype=np.float32)/255
                row.update(generation_slot=slot,target_index=chosen[slot]['target_index'],generated_error=error(rgb,expected,valid),
                    proposal=chosen[slot].get('agent_spec'),source=chosen[slot]['proposal_source'])
                selected_feedback.append(row)
            else:row['target_index']=slot;target_feedback.append(row)
            expected_all.append(expected);valid_all.append(valid)
        arrays[kind+'_expected']=np.stack(expected_all);arrays[kind+'_valid']=np.stack(valid_all)
    np.savez_compressed(folder/'evidence.npz',**arrays)
    entry=dict(round=round_index,agent_intent=decision['transcript'][-1]['command']['intent'],selected_ids=ids,
        selected_feedback=selected_feedback,target_feedback=target_feedback,post_optimization_measured=False,
        counterfactual_baseline_available=False,feedback_scope='Measured real-reference before/after joint update; not causal or held-out quality',
        decision_sha256=sha256(folder/'decision.json'))
    write_json(folder/'generation_feedback.json',entry);memory['rounds'].append(entry);write_json(root/'memory.json',memory)
    stats.update(planner='autonomous_agent_v4',agent_actual_model_inference=True,agent_tool_turns=len(decision['transcript']),
        agent_proposed_views=sum(r['proposal_source']=='agent_continuous_parameters' for r in chosen),
        agent_retained_legacy_views=0,
        agent_distinct_target_count=len({r['target_index'] for r in chosen}),planning_candidates=len(candidates),
        agent_unique_pose_count=identity['unique_pose_count'],
        agent_unique_camera_count=identity['unique_camera_count'],
        agent_unique_camera_reference_pairs=identity['unique_camera_reference_pairs'],
        planning_and_feedback_seconds=time.monotonic()-started-stats['forward_seconds'])
    return generated,stats
