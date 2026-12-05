"""One real-reference evidence pass and one actual planner decision per round."""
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
from ..cover_planning.pool import DEFAULTS as POOL_OPTIONS,build_pool,selected_views,digest,history_rows
from ..cover_grouped.policy import target_groups,rank
from ..cover_grouped.policy import DEFAULTS as COVER_OPTIONS
from .geometry import Evidence,critic,scaled_camera
from .policy import cap_level,summarize_feedback

def contact_sheet(path,groups,features,previews):
    lookup={r['candidate_index']:r for r in features};tiles=[]
    for target,indices in groups.items():
        tile=Image.new('RGB',(288,86),'white');draw=ImageDraw.Draw(tile)
        draw.text((2,1),'Target '+str(target)+' | '+','.join(str(i) for i in indices),fill='black')
        for col,i in enumerate(indices):
            tile.paste(Image.fromarray(previews[i]).resize((96,60)),(col*96,16))
            draw.text((col*96+2,76),f'{i}: f={lookup[i]["proposal_factor"]:g}',fill='black')
        tiles.append(tile)
    sheet=Image.new('RGB',(288*4,86*math.ceil(len(tiles)/4)),(210,210,210))
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%4)*288,(i//4)*86))
    sheet.save(path)

def update_optimization_feedback(scene,manifest,root,memory):
    if not memory['rounds']:return
    last=memory['rounds'][-1];folder=root/f'round_{last["round"]}'
    arrays=np.load(folder/'evidence.npz');after=[];before=[]
    views=read_json(root.parent/f'round_{last["round"]}/selected_views.json')['views']
    for slot,view in enumerate(views):
        expected=arrays['expected'][slot];valid=arrays['valid'][slot]
        camera=scaled_camera(view,expected.shape[1],expected.shape[0],manifest['width'],manifest['height'])
        rendered,_,_=scene.render_numpy(camera,expected.shape[1],expected.shape[0])
        error=float(np.abs(rendered[valid]-expected[valid]).mean()) if valid.any() else 1.
        last['targets'][slot]['after_reference_error']=error
        after.append(error);before.append(last['targets'][slot]['before_reference_error'])
    summary=dict(median_before=float(np.median(before)),median_after=float(np.median(after)),
        optimization_degraded=bool(np.median(after)>np.median(before)*1.05+.005),
        scope='Batch-level diagnostic against real-reference warps; not per-view causal credit or held-out evaluation')
    last['feedback'].update(summary);write_json(folder/'post_optimization_feedback.json',summary)

def generate(original,scene,manifest,cfg,prepared,output,round_index,checkpoint,
             view_plan=None,previous_views=None,*,options,resources):
    started=time.perf_counter();output=Path(output);root=output.parent/'agentic';root.mkdir(exist_ok=True)
    folder=root/f'round_{round_index}';folder.mkdir(exist_ok=False)
    memory=read_json(root/'memory.json') if (root/'memory.json').exists() else dict(schema=1,dataset=manifest['dataset'],rounds=[])
    if len(memory['rounds'])!=round_index-1:raise ValueError('Agent memory timeline mismatch')
    update_optimization_feedback(scene,manifest,root,memory)
    level=cap_level(memory['rounds'],options)
    candidates,fixed=build_pool(manifest['cameras'],view_plan,round_index,dict(POOL_OPTIONS),cfg['official_shift_distance'])
    groups=target_groups(candidates,fixed)
    # COVER is only a secondary information signal; use actual current training support.
    history=history_rows(manifest['cameras'],[previous_views] if previous_views else [])
    _,coverage=rank(scene,history,candidates,manifest['width'],manifest['height'],dict(COVER_OPTIONS),round_index,fixed)
    evidence=Evidence(manifest,prepared,options['feature_width'],options['reference_count'])
    features,cache,previews=evidence.features(scene,candidates,fixed,view_plan,coverage['scores'])
    write_json(folder/'features.json',features);write_json(folder/'coverage.json',coverage)
    contact_sheet(folder/'contact_sheet.jpg',groups,features,previews)
    memory_summary=[dict(round=r['round'],cap_level=r['cap_level'],feedback=r['feedback'],targets=r['targets']) for r in memory['rounds'][-2:]]
    request=dict(dataset=manifest['dataset'],round=round_index,seed=cfg['seed']+round_index,
        model_directory=resources['directory'],memory_database=str(root/'state.sqlite'),
        options=options,features=features,fixed=fixed,groups=groups,cap_level=level,
        max_changes=math.floor(len(fixed)*options['cap_levels'][level]),memory=memory_summary,
        contact_sheet=str(folder/'contact_sheet.jpg'),test_rgb_used=False)
    write_json(folder/'request.json',request)
    source=Path(os.environ.get('CV_PART3_SOURCE_ROOT',ROOT));command=['bash',str(ROOT/'portable/agent_runtime.sh'),
        str(source/'operations/agentic_model_worker.py'),'--request',str(folder/'request.json'),'--response',str(folder/'response.json')]
    gc.collect();torch.cuda.empty_cache()
    with (folder/'model.log').open('x') as log:
        subprocess.run(command,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
    response=read_json(folder/'response.json')
    if response.get('actual_model_inference') is not True:raise ValueError('Planner did not run the language model')
    indices=response['selected'];chosen=selected_views(candidates,indices,round_index)
    record=dict(version=1,round=round_index,options=options,candidates=candidates,fixed=fixed,selected_indices=indices,
        parent_sha256=sha256(checkpoint),features_sha256=sha256(folder/'features.json'),
        request_sha256=sha256(folder/'request.json'),response_sha256=sha256(folder/'response.json'),
        contact_sheet_sha256=sha256(folder/'contact_sheet.jpg'),bounds=response['bounds'],
        generation_seeds=[cfg['seed']+10000*round_index+i for i in range(len(fixed))],
        seed_scope='same target slot uses the baseline seed, independent of candidate choice',test_rgb_used=False)
    def select(*args,**kwargs):
        write_json(output/'planning.json',record)
        return copy.deepcopy(chosen),dict(policy='agentic_pool',selected=len(indices),candidates=len(candidates),
            planning_sha256=sha256(output/'planning.json'),test_rgb_used=False,**response['bounds'])
    # The original generator, loss, sampling, real-only control and densification stay intact.
    # Its unmodified slot-based seeds pair noise with the fixed baseline.
    with patch.object(pipeline,'select_official_views',select):
        generated,stats=original(scene,manifest,cfg,prepared,output,round_index,checkpoint,
            view_plan=view_plan,previous_views=previous_views)
    feedback=[];expected=[];valid=[]
    for slot,(view,index) in enumerate(zip(generated,indices)):
        color,mask=cache[index];row=critic(view['image'],color,mask,options['min_support'],options['max_critic_error'])
        row.update(target=slot,candidate=index,proposal_factor=candidates[index]['proposal_factor'],
            before_reference_error=features[index]['render_reference_error'])
        feedback.append(row);expected.append(color);valid.append(mask)
    np.savez_compressed(folder/'evidence.npz',expected=np.stack(expected),valid=np.stack(valid))
    summary=summarize_feedback(feedback,fixed,indices,options)
    write_json(folder/'generation_feedback.json',dict(rows=feedback,summary=summary,evidence_sha256=sha256(folder/'evidence.npz')))
    memory['rounds'].append(dict(round=round_index,cap_level=level,feedback=summary,targets=feedback,
        selected_indices=indices,model_response_sha256=sha256(folder/'response.json')))
    write_json(root/'memory.json',memory)
    stats.update(planner='qwen3_vl_memory_agent',agent_actual_model_inference=True,agent_cap_fraction=options['cap_levels'][level],
        agent_modified_views=response['bounds']['actual_changes'],planning_candidates=len(candidates),
        planning_and_feedback_seconds=time.perf_counter()-started-stats['forward_seconds'])
    return generated,stats
