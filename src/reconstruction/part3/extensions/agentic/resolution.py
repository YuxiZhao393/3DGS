"""Replayable strict validation followed by rejection of individual invalid actions.

No candidate, reason, history fact, or numerical threshold is invented/repaired here.
Only model-proposed actions passing the original parser AND geometry guard execute.
"""
import collections
import json

from .policy_v2 import parse_response,guard_actions

def payload(raw):
    decoder=json.JSONDecoder()
    for pos,char in enumerate(raw):
        if char!='{':continue
        try:value,_=decoder.raw_decode(raw[pos:])
        except ValueError:continue
        if isinstance(value,dict) and isinstance(value.get('changes'),list):return value
    raise ValueError('Return one JSON object containing reflection and changes')

def changes(raw):
    try:return payload(raw)['changes']
    except ValueError:return []

def strict(raw,request):
    actions=parse_response(raw,request['context'])
    selected,bounds=guard_actions(actions,request['features'],request['fixed'],
        {int(k):v for k,v in request['groups'].items()},request['context'])
    return actions,selected,bounds

def partial(raw,request):
    """Keep valid rows from the LAST attempt; globally invalid plans keep baseline."""
    accepted=[];rejected=[];global_error=None
    try:
        value=payload(raw)
        # History and budget are global contracts: neither is corrected/truncated.
        parse_response(json.dumps(dict(value,changes=[])),request['context'])
        if len(value['changes'])>request['context']['max_changes']:raise ValueError('Modification budget exceeded')
        counts=collections.Counter(r.get('target') for r in value['changes']
            if isinstance(r,dict) and type(r.get('target')) is int)
        for index,row in enumerate(value['changes']):
            try:
                if isinstance(row,dict) and type(row.get('target')) is int and counts[row['target']]>1:
                    raise ValueError('Duplicate target: reject every conflicting row')
                one=dict(value,changes=[row]);strict(json.dumps(one),request)
                accepted.append(row)
            except (ValueError,KeyError,TypeError) as exc:
                rejected.append(dict(row_index=index,change=row,error=str(exc)))
    except (ValueError,KeyError,TypeError) as exc:
        global_error=str(exc)
        rejected=[dict(row_index=i,change=r,error=global_error) for i,r in enumerate(changes(raw))]
        accepted=[]
    # Build an execution contract using verified request history, not model prose.
    # A wrong model history has already caused ALL its actions to be rejected.
    selected_payload=dict(reflection=request['context']['reflection'],changes=accepted)
    actions,selected,bounds=strict(json.dumps(selected_payload),request)
    return actions,selected,bounds,dict(mode='partial' if actions else 'baseline',
        global_error=global_error,rejected=rejected,accepted_changes=len(actions),
        raw_model_output_preserved=True,thresholds_relaxed=False,reason_relabelled=False)

def replay(drafts,request):
    """Reconstruct final executed actions and accounting from unedited raw drafts."""
    if not drafts or len(drafts)>request['options']['max_model_attempts']:raise ValueError('Invalid model attempt count')
    for index,draft in enumerate(drafts):
        if draft['attempt']!=index+1 or draft['changes']!=changes(draft['raw']):raise ValueError('Draft transcript changed')
        try:strict(draft['raw'],request)
        except (ValueError,KeyError,TypeError) as exc:
            if draft['valid'] or draft['error']!=str(exc):raise ValueError('Invalid draft validation record')
        else:
            if not draft['valid'] or draft['error'] or index!=len(drafts)-1:raise ValueError('Valid draft transcript differs')
    last=drafts[-1]
    if last['valid']:
        actions,selected,bounds=strict(last['raw'],request)
        resolution=dict(mode='strict',global_error=None,rejected=[],accepted_changes=len(actions),
            raw_model_output_preserved=True,thresholds_relaxed=False,reason_relabelled=False)
    else:
        if len(drafts)!=request['options']['max_model_attempts']:raise ValueError('Fallback before critique attempts exhausted')
        actions,selected,bounds,resolution=partial(last['raw'],request)
    # Earlier invalid attempts were rejected as full plans. On the last attempt,
    # partial acceptance rejects only the invalid rows, avoiding inflated history.
    bounds.update(proposed_changes=sum(len(r['changes']) for r in drafts),
        veto_count=sum(len(r['changes']) for r in drafts[:-1])+len(resolution['rejected']),
        invalid_plan_attempts=sum(not r['valid'] for r in drafts),
        partial_fallback=resolution['mode']!='strict',final_rejected_changes=len(resolution['rejected']))
    return actions,selected,bounds,resolution

def target_trace(response,target,candidates,index):
    proposed=candidates[index]['motion_action'];veto=None
    for draft in response['drafts']:
        if draft['valid']:continue
        for change in draft['changes']:
            if isinstance(change,dict) and type(change.get('target')) is int and change['target']==target:
                option=change.get('candidate')
                proposed=candidates[option]['motion_action'] if type(option) is int and 0<=option<len(candidates) else 'ILLEGAL_CANDIDATE'
                veto=draft['error']
    # A later valid/partially accepted choice is an executed choice, not a veto.
    if str(target) in response['actions'] or target in response['actions']:
        proposed=candidates[index]['motion_action'];veto=None
    return proposed,veto
