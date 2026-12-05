"""Agent-driven propose/inspect/select loop, preserving every request and result."""
import copy
import os
from pathlib import Path
import queue
import threading
import sqlite3
import subprocess
import time
import json
from ...protocol import ROOT,write_json
from .autonomous_contract import initial_state,parse,validate_action,bind_views,schema
from .autonomous_measure import camera_bank,compact,sheet,real_sheet
from .camera_identity import POLICY,identity_facts,validate_proposal,rejected_action

class Bridge:
    def __init__(self,folder,resources,options):
        self.log=(folder/'model.log').open('x');source=Path(os.environ.get('CV_PART3_SOURCE_ROOT',ROOT));self.options=options
        self.process=subprocess.Popen(['bash',str(source/'scripts/part3/agentic_runtime.sh'),str(source/'scripts/part3/agent/model_server.py'),
            '--model-directory',resources['directory']],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,cwd=ROOT)
        self.lines=queue.Queue()
        def read_lines():
            for line in self.process.stdout:self.lines.put(line)
            self.lines.put(None)
        threading.Thread(target=read_lines,daemon=True).start()
    def infer(self,request):
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush();deadline=time.monotonic()+self.options['model_timeout_seconds']
        while time.monotonic()<deadline:
            try:line=self.lines.get(timeout=1)
            except queue.Empty:line=''
            if line is None:raise RuntimeError('Model server exited before responding')
            if line:
                if line.startswith('AGENT_RESPONSE '):return json.loads(line[len('AGENT_RESPONSE '):])
                self.log.write(line);self.log.flush()
            if self.process.poll() is not None:raise RuntimeError('Model server exited '+str(self.process.returncode))
        raise TimeoutError('Model turn exceeded runtime resource limit')
    def close(self):
        if self.process.poll() is None:
            try:self.process.stdin.write('{"close":true}\n');self.process.stdin.flush();self.process.wait(timeout=20)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.terminate()
                try:self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.log.close()

def dispatch(command,state,candidates,measurements,raw,plan,folder,turn):
    validate_action(command,state);action=command['action']
    if action=='propose':
        rows=bind_views(command['views'],state,plan)
        # Atomic precheck: a bad proposal consumes no IDs, candidate slots,
        # measurements or diffusion calls. The Agent must change parameters.
        validate_proposal(rows,candidates,state['spacing'])
        facts=measurements.measure(rows)
        candidates.extend(rows);raw.extend(facts);state['candidate_ids'].extend(r['candidate_id'] for r in rows);state['proposed_count']+=len(rows)
        image=folder/f'tool_{turn}_proposals.jpg';sheet(image,rows,measurements.previews,state['options']['feature_width'])
        return dict(action=action,accepted=True,new_ids=[r['candidate_id'] for r in rows],measurements=facts,contact_sheets=[str(image)])
    if action=='inspect':
        by={r['candidate_id']:r for r in state['goals']+candidates};rows=[by[c] for c in command['view_ids']];facts=measurements.measure(rows,command['width'])
        image=folder/f'tool_{turn}_inspection.jpg';sheet(image,rows,measurements.previews,command['width'])
        return dict(action=action,accepted=True,measurements=facts,contact_sheets=[str(image)])
    if action=='recall':
        entries=[]
        for entry in state['memory']['rounds']:
            if entry['round'] not in command['rounds']:continue
            entries.append(dict(round=entry['round'],agent_intent=entry['agent_intent'],
                selected_feedback=[r for r in entry['selected_feedback'] if r['target_index'] in command['targets']],
                target_feedback=[r for r in entry['target_feedback'] if r['target_index'] in command['targets']]))
        return dict(action=action,accepted=True,recalled_rounds=entries,contact_sheets=[])
    return dict(action='select',accepted=True,selected_ids=command['view_ids'],contact_sheets=[])

def table(rows):
    available=list(dict.fromkeys(k for r in rows for k in r))
    keys=[k for k in ['candidate_id','target','target_index','reference','reference_index'] if k in available]
    keys += [k for k in available if k not in keys]
    return dict(columns=keys,rows=[[r.get(k) for k in keys] for r in rows])

def history_entry(turn,command,response,result):
    item=dict(turn=turn,action=command.get('action') if command else None,intent=command.get('intent') if command else None,
        assessment=command.get('assessment') if command else None,
        accepted=result['accepted'],error=result.get('error'),new_ids=result.get('new_ids'),selected_ids=result.get('selected_ids'))
    if not result['accepted']:item['invalid_command']=command;item['invalid_output_tail']=response['raw'][-1500:]
    return item

def memory_overview(memory):
    entries=[]
    for entry in memory.get('rounds',[])[-2:]:
        selected=[{k:r.get(k) for k in ['candidate_id','target_index','before_error','generated_error','after_error','measured_error_reduction']} for r in entry['selected_feedback']]
        goals=[{k:r.get(k) for k in ['target_index','before_error','after_error','measured_error_reduction']} for r in entry['target_feedback']]
        entries.append(dict(round=entry['round'],agent_intent=entry['agent_intent'],selected_feedback=table(selected),target_feedback=table(goals),
            full_details_available_via_recall=True,counterfactual_baseline_available=False))
    return entries

def observation(state,candidates,raw,memory,history,images,last):
    banks=dict(real=camera_bank(state['real'],state),target=camera_bank(state['targets'],state),
        previous=camera_bank(state['previous'],state))
    origin=sum((__import__('numpy').asarray(r['c2w'])[:3,3] for r in state['real']))/len(state['real'])
    positions=[];real_matches=[]
    for row in candidates:
        import numpy as np
        pose=np.asarray(row['c2w']);target=np.asarray(state['targets'][row['target_index']]['c2w']);reference=next(r for r in state['real'] if r['name']==row['reference_name'])
        angle=float(np.degrees(np.arccos(np.clip((np.trace(target[:3,:3].T@pose[:3,:3])-1)/2,-1,1))))
        positions.append(dict(candidate_id=row['candidate_id'],index=row['candidate_index'],target=row['target_index'],reference_index=next(i for i,r in enumerate(state['real']) if r['name']==row['reference_name']),
            center=((pose[:3,3]-origin)/state['spacing']).round(4).tolist(),forward=pose[:3,2].round(4).tolist(),right=pose[:3,0].round(4).tolist(),
            distance_to_tagged_target_spacing=float(np.linalg.norm(pose[:3,3]-target[:3,3])/state['spacing']),angle_to_tagged_target_degrees=angle,
            distance_to_chosen_real_reference_spacing=float(np.linalg.norm(pose[:3,3]-np.asarray(reference['c2w'])[:3,3])/state['spacing'])))
        if any(np.allclose(pose,r['c2w'],atol=1e-8,rtol=0) for r in state['real']):real_matches.append(row['candidate_id'])
    identity=identity_facts(candidates,state['spacing'])
    return compact(dict(round=state['round'],generation_budget=state['budget'],turns_remaining=state['turn_limit']-len(history),
        proposed_camera_count=len(candidates),additional_candidates_needed_before_select=max(0,state['budget']-identity['unique_camera_reference_pairs']),
        camera_identity_facts=dict(identity,policy=POLICY,
            proposal_ids_at_existing_real_poses=real_matches,note='Repeated same-round pose/K/reference proposals are rejected atomically before measurement. Different target labels do not change camera geometry. Near-duplicates are diagnostic only; the Agent chooses all revisions.'),
        final_batch_requires_explicit_select=True,
        maximum_proposals_per_command=state['options']['max_proposal_per_turn'],
        candidate_measurement_slots_remaining=state['budget']*state['options']['max_candidates_factor']-state['proposed_count'],
        coordinate_convention='OpenCV camera: right +X, down +Y, forward +Z; centers in shared estimated-world frame relative to mean real center, divided by real camera spacing',
        probe_reference_note='Observation g cameras use the nearest-position real reference only to measure current reconstruction; this is not a recommendation. The final generation reference is chosen explicitly by the Agent.',
        anchor_banks=banks,candidates=table(positions),observation_probe_ids=state['observation_ids'],raw_measurements=table(raw),measured_history=memory_overview(memory),
        planning_history=history,last_tool_result=last,contact_sheets=images,test_RGB_available=False,
        policy_owner='Agent; no score ranking, target quota, fixed motion radius or replacement percentage'))

def plan_round(scene,training,plan,index,previous,options,resources,memory,folder,measurements,runner=None):
    state=initial_state(training,plan,index,previous,options);candidates=[];state.update(candidate_rows=candidates,memory=memory,past_round_ids=[r['round'] for r in memory['rounds']]);raw=measurements.measure(state['goals'])
    base_image=folder/'target_observations.jpg';sheet(base_image,state['goals'],measurements.previews,options['feature_width'])
    train_image=folder/'real_observations.jpg';real_sheet(train_image,training);images=[str(train_image),str(base_image)]
    history=[];last=None;transcript=[];bridge=runner or Bridge(folder,resources,options)
    connection=sqlite3.connect(folder.parent/'autonomous_memory.sqlite');connection.execute('CREATE TABLE IF NOT EXISTS turns (round INTEGER, turn INTEGER, request TEXT, response TEXT, tool TEXT, PRIMARY KEY(round,turn))')
    try:
        state['turn']=0
        while state['turn']<state['turn_limit']:
            state['turn']+=1;turn=state['turn']
            obs=observation(state,candidates,raw,memory,history,images,last)
            request=dict(observation=obs,schema=schema(state),options=options,seed=options['seed']+10000*index+turn,
                previous_response=transcript[-1]['response']['raw'] if transcript else None)
            write_json(folder/f'turn_{turn}_request.json',request);response=bridge.infer(request);write_json(folder/f'turn_{turn}_response.json',response)
            if response.get('actual_model_inference') is not True:raise RuntimeError('Actual autonomous model inference failed: '+str(response.get('error')))
            command=None
            try:
                command=parse(response['raw']);result=dispatch(command,state,candidates,measurements,raw,plan,folder,turn)
            except (ValueError,KeyError,TypeError) as exc:result=rejected_action(exc,state)
            write_json(folder/f'turn_{turn}_tool.json',result);transcript.append(dict(turn=turn,response=response,command=command,result=result))
            connection.execute('INSERT INTO turns VALUES (?,?,?,?,?)',(index,turn,json.dumps(request),json.dumps(response),json.dumps(result)));connection.commit()
            history.append(history_entry(turn,command,response,result))
            last={k:v for k,v in result.items() if k!='contact_sheets'}
            if result.get('contact_sheets'):images=[str(train_image),str(base_image)]+result['contact_sheets']
            print('AUTONOMOUS_TURN',index,turn,result.get('action'),result['accepted'],result.get('error',''),flush=True)
            if result.get('action')=='select' and result['accepted']:
                record=dict(schema=4,selected_ids=result['selected_ids'],candidates=candidates,observation_probes=state['goals'],raw_measurements=raw,transcript=transcript,
                    actual_model_inference=True,automatic_fallback=False,program_rankings_used=False,program_replacement_cap_used=False,
                    candidate_count=len(candidates),generation_budget=state['budget'])
                write_json(folder/'decision.json',record);return record
        raise RuntimeError('Agent did not commit a valid batch within the planning-turn resource budget; checkpoint preserved, no silent baseline fallback')
    finally:
        connection.close()
        if runner is None:bridge.close()
