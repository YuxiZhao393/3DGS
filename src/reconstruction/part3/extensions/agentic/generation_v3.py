"""Stateful, evidence-checked camera planning around unchanged GeoQuery training."""
import copy
import gc
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image,ImageDraw

from ... import pipeline
from ...protocol import ROOT,read_json,write_json,sha256
from ..cover_planning.pool import selected_views,history_rows
from ..cover_grouped.policy import target_groups,rank,DEFAULTS as COVER_OPTIONS
from .geometry import Evidence,scaled_camera
from .trajectory_v3 import build_pool
from .features_v3 import calibrate
from .policy_v3 import cap_level,decision_context,summarize_feedback

def image_error(image,expected,valid):
    return float(np.abs(image[valid]-expected[valid]).mean()) if valid.any() else 1.

def contact_sheet(path,context,previews):
    cards=context['targets'];tiles=[]
    for card in cards:
        indices=[card['baseline']]+[x['candidate'] for x in card['options']]
        tile=Image.new('RGB',(288,92),'white');draw=ImageDraw.Draw(tile)
        draw.text((2,1),f'Target {card["target"]}: baseline | eligible alternatives',fill='black')
        for col,i in enumerate(indices):
            tile.paste(Image.fromarray(previews[i]).resize((96,60)),(col*96,18))
            draw.text((col*96+2,80),f'candidate {i}',fill='black')
        tiles.append(tile)
    if not tiles:tiles=[Image.new('RGB',(288,92),'white')]
    sheet=Image.new('RGB',(288*3,92*math.ceil(len(tiles)/3)),(220,220,220))
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*288,(i//3)*92))
    sheet.save(path)

def update_post(scene,manifest,root,memory,write=True):
    if not memory['rounds']:return memory
    last=memory['rounds'][-1];index=last['round'];folder=root/f'round_{index}'
    arrays=np.load(folder/'evidence.npz');planning=read_json(root.parent/f'round_{index}/planning.json')
    views=read_json(root.parent/f'round_{index}/selected_views.json')['views']
    for slot,view in enumerate(views):
        errors=[]
        for camera,expected,mask in [(view,arrays['selected_expected'][slot],arrays['selected_valid'][slot]),
            (planning['candidates'][planning['fixed'][slot]],arrays['goal_expected'][slot],arrays['goal_valid'][slot])]:
            scaled=scaled_camera(camera,expected.shape[1],expected.shape[0],manifest['width'],manifest['height'])
            rendered,_,_=scene.render_numpy(scaled,expected.shape[1],expected.shape[0])
            errors.append(image_error(rendered,expected,mask))
        target=last['targets'][slot];target.update(after_selected_error=errors[0],after_goal_error=errors[1],
            goal_gain=target['before_goal_error']-errors[1])
        target['helpful']=bool(target['safe'] and target['generated_gain']>max(.001,target['before_selected_error']*.02)
            and target['goal_gain']>max(.001,target['before_goal_error']*.02))
    last['feedback']=summarize_feedback(last['targets'],post=True)
    if write:
        write_json(folder/'post_feedback.json',dict(targets=last['targets'],summary=last['feedback']))
        write_json(root/'memory.json',memory)
    return memory

def finalize_feedback(run):
    from ...engine import Scene
    run=Path(run);root=run/'agentic';memory=read_json(root/'memory.json')
    if memory['rounds'][-1]['feedback']['post_optimization_measured']:return
    training=read_json(run/'training_manifest.json');cfg=read_json(run/'config.json');prepared=Path(read_json(run/'provenance.json')['prepared'])
    scene=Scene(dict(np.load(prepared/'initial_splats.npz')),training['cameras'],cfg);scene.load(run/'R6/model.pt',restore_rng=False)
    update_post(scene,training,root,memory);del scene;gc.collect();torch.cuda.empty_cache()

def generate(original,scene,manifest,cfg,prepared,output,round_index,checkpoint,
             view_plan=None,previous_views=None,*,options,resources):
    started=time.perf_counter();output=Path(output);root=output.parent/'agentic';root.mkdir(exist_ok=True)
    folder=root/f'round_{round_index}';folder.mkdir(exist_ok=False)
    memory=read_json(root/'memory.json') if (root/'memory.json').exists() else dict(schema=3,dataset=manifest['dataset'],rounds=[])
    if len(memory['rounds'])!=round_index-1:raise ValueError('Memory timeline mismatch')
    update_post(scene,manifest,root,memory)
    write_json(folder/'memory_before.json',memory);level=cap_level(memory['rounds'],options)
    candidates,fixed=build_pool(manifest['cameras'],view_plan,round_index,options,cfg['official_shift_distance'],previous_views)
    groups=target_groups(candidates,fixed)
    history=history_rows(manifest['cameras'],[previous_views] if previous_views else [])
    _,coverage=rank(scene,history,candidates,manifest['width'],manifest['height'],dict(COVER_OPTIONS,history='latest_generated'),round_index,fixed)
    evidence=Evidence(manifest,prepared,options['feature_width'],options['reference_count'])
    features,cache,previews=evidence.features(scene,candidates,fixed,view_plan,coverage['scores'])
    features,scales=calibrate(features,candidates,fixed,memory['rounds'],round_index,options)
    context=decision_context(features,fixed,groups,level,memory['rounds'],round_index,options)
    write_json(folder/'features.json',features);write_json(folder/'coverage.json',coverage);write_json(folder/'calibration.json',scales)
    contact_sheet(folder/'contact_sheet.jpg',context,previews)
    request=dict(dataset=manifest['dataset'],round=round_index,seed=cfg['seed']+round_index,model_directory=resources['directory'],
        memory_database=str(root/'state.sqlite'),options=options,context=context,features=features,fixed=fixed,groups=groups,
        cap_level=level,contact_sheet=str(folder/'contact_sheet.jpg'),test_rgb_used=False)
    write_json(folder/'request.json',request)
    source=Path(os.environ.get('CV_PART3_SOURCE_ROOT',ROOT));command=['bash',str(ROOT/'portable/agent_runtime.sh'),
        str(source/'operations/agentic_model_worker.py'),'--request',str(folder/'request.json'),'--response',str(folder/'response.json')]
    gc.collect();torch.cuda.empty_cache()
    with (folder/'model.log').open('x') as log:subprocess.run(command,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
    response=read_json(folder/'response.json')
    if not response['semantic_validation_passed'] or (bool(context['targets']) != response.get('actual_model_inference')):raise ValueError('Unvalidated model decision or unjustified inference skip')
    indices=response['selected'];chosen=selected_views(candidates,indices,round_index)
    record=dict(version=3,round=round_index,options=options,candidates=candidates,fixed=fixed,selected_indices=indices,
        parent_sha256=sha256(checkpoint),memory_before_sha256=sha256(folder/'memory_before.json'),features_sha256=sha256(folder/'features.json'),
        request_sha256=sha256(folder/'request.json'),response_sha256=sha256(folder/'response.json'),contact_sheet_sha256=sha256(folder/'contact_sheet.jpg'),
        bounds=response['bounds'],generation_seeds=[cfg['seed']+10000*round_index+i for i in range(len(fixed))],test_rgb_used=False)
    def select(*args,**kwargs):
        write_json(output/'planning.json',record)
        return copy.deepcopy(chosen),dict(policy='agentic_pool_v3',selected=len(indices),candidates=len(candidates),
            planning_sha256=sha256(output/'planning.json'),test_rgb_used=False,**response['bounds'])
    with patch.object(pipeline,'select_official_views',select):
        generated,stats=original(scene,manifest,cfg,prepared,output,round_index,checkpoint,view_plan=view_plan,previous_views=previous_views)
    rows=[];selected_expected=[];selected_valid=[];goal_expected=[];goal_valid=[]
    actions={int(k):v for k,v in response['actions'].items()}
    for slot,(view,index) in enumerate(zip(generated,indices)):
        expected,valid=cache[index];goal,goal_mask=cache[fixed[slot]]
        rgb=np.asarray(Image.open(view['image']).convert('RGB').resize((evidence.width,evidence.height),Image.Resampling.BILINEAR),dtype=np.float32)/255
        error=image_error(rgb,expected,valid);before=features[index]['render_reference_error'];base=features[fixed[slot]]
        noise=max(.005,.5*base['multi_reference_error']);modified=index!=fixed[slot]
        proposed,veto=candidates[index]['motion_action'],None
        rows.append(dict(target=slot,modified=modified,proposed_action=proposed,executed_action=candidates[index]['motion_action'],veto_reason=veto,
            candidate=index,reason=actions[slot]['reason'] if slot in actions else 'KEEP_BASELINE',
            before_selected_error=before,before_goal_error=base['render_reference_error'],generated_error=error,generated_gain=before-error,
            safe=bool(error<=before+noise and features[index]['support']>=max(options['min_absolute_support'],base['support']*options['min_relative_support'])),
            trajectory_progress=candidates[index]['trajectory_progress'],progress_deadline=candidates[index]['progress_deadline']))
        selected_expected.append(expected);selected_valid.append(valid);goal_expected.append(goal);goal_valid.append(goal_mask)
    np.savez_compressed(folder/'evidence.npz',selected_expected=np.stack(selected_expected),selected_valid=np.stack(selected_valid),
        goal_expected=np.stack(goal_expected),goal_valid=np.stack(goal_valid))
    summary=summarize_feedback(rows);write_json(folder/'generation_feedback.json',dict(targets=rows,summary=summary,evidence_sha256=sha256(folder/'evidence.npz')))
    memory['rounds'].append(dict(round=round_index,cap_level=level,decision=response['bounds'],feedback=summary,targets=rows,
        selected_indices=indices,model_response_sha256=sha256(folder/'response.json')))
    write_json(root/'memory.json',memory)
    stats.update(planner='memory_agent_v3',agent_actual_model_inference=response['actual_model_inference'],agent_cap_fraction=options['cap_levels'][level],
        agent_modified_views=response['bounds']['actual_changes'],planning_candidates=len(candidates),agent_model_attempts=response['attempts'],
        planning_and_feedback_seconds=time.perf_counter()-started-stats['forward_seconds'])
    return generated,stats
