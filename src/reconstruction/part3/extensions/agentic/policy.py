"""Auditable action bounds and quality-driven 50/75/100 percent budgets."""
import json
import math

DEFAULTS=dict(version=1,cap_levels=[.5,.75,1.],feature_width=160,reference_count=3,
    min_support=.55,min_reliability_ratio=.85,allowed_regret=.015,
    upgrade_reliable_fraction=.8,downgrade_reliable_fraction=.6,
    max_critic_error=.12,upgrade_error_ratio=1.15,max_model_attempts=2,
    model='Qwen/Qwen3-VL-8B-Instruct',model_tokens=2304,seed=42)

def validate_options(options):
    if options!=DEFAULTS:raise ValueError('Explicit frozen Agentic v1 options required')

def cap_level(history,options=DEFAULTS):
    if not history:return 0
    previous=history[-1]['cap_level'];last=history[-1]['feedback']
    if last.get('optimization_degraded',False) or (last['changed_count'] and last['reliable_fraction']<options['downgrade_reliable_fraction']):
        return max(0,previous-1)
    recent=history[-2:]
    if len(recent)==2 and all(r['cap_level']==previous and r['feedback']['changed_count']>0
        and r['feedback']['reliable_fraction']>=options['upgrade_reliable_fraction']
        and not r['feedback'].get('optimization_degraded',False)
        and r['feedback']['median_critic_error']<=options['max_critic_error']
        and r['feedback']['median_critic_error']<=max(.04,r['feedback']['canonical_median_error'])*options['upgrade_error_ratio']
        for r in recent):return min(2,previous+1)
    return previous

def utility(feature):
    need=.6*min(feature['render_reference_error']/.15,1)+.4*min(feature['depth_error']/.3,1)
    return feature['reliability']*(.6*need+.15*feature['novelty']+.25*feature['progress'])

def parse_response(text,groups):
    decoder=json.JSONDecoder();parsed=None
    for pos,char in enumerate(text):
        if char!='{':continue
        try:value,_=decoder.raw_decode(text[pos:])
        except ValueError:continue
        if isinstance(value,dict) and isinstance(value.get('actions'),list):parsed=value;break
    if parsed is None:raise ValueError('No JSON action object')
    result={}
    for row in parsed['actions']:
        target=row.get('target');candidate=row.get('candidate');confidence=row.get('confidence')
        if type(target) is not int or target not in groups or target in result:raise ValueError('Invalid/duplicate target')
        if type(candidate) is not int or candidate not in groups[target]:raise ValueError('Candidate outside its target group')
        if type(confidence) not in (float,int) or not math.isfinite(confidence) or not 0<=confidence<=1:
            raise ValueError('Invalid confidence')
        result[target]=dict(candidate=candidate,confidence=float(confidence))
    if set(result)!=set(groups):raise ValueError('Exactly one action per target required')
    return result,str(parsed.get('summary',''))[:2000]

def guard_actions(actions,features,fixed,groups,level,options=DEFAULTS):
    """The model chooses; deterministic checks enforce support and the cap."""
    by_index={f['candidate_index']:f for f in features};chosen=list(fixed);eligible=[];veto=[]
    for slot,default in enumerate(fixed):
        target=by_index[default]['target_index'];proposal=actions[target]['candidate']
        if proposal not in groups[target]:raise ValueError('Illegal model action')
        if proposal==default:continue
        alt,base=by_index[proposal],by_index[default];reason=None
        if alt['support']<options['min_support']:reason='insufficient_real_reference_support'
        elif alt['reliability']<base['reliability']*options['min_reliability_ratio']:reason='reliability_drop'
        elif alt['utility']<base['utility']-options['allowed_regret']:reason='negative_expected_utility'
        if reason:veto.append(dict(target=target,proposed=proposal,reason=reason));continue
        priority=alt['utility']-base['utility']+.03*(actions[target]['confidence']-.5)
        eligible.append((priority,slot,proposal))
    budget=math.floor(len(fixed)*options['cap_levels'][level])
    for _,slot,proposal in sorted(eligible,key=lambda r:(-r[0],r[1]))[:budget]:chosen[slot]=proposal
    return chosen,dict(cap_level=level,cap_fraction=options['cap_levels'][level],max_changes=budget,
        actual_changes=sum(a!=b for a,b in zip(chosen,fixed)),vetoes=veto)

def summarize_feedback(rows,fixed,indices,options=DEFAULTS):
    import statistics
    modified=[r for r,a,b in zip(rows,fixed,indices) if a!=b]
    canonical=[r['error'] for r,a,b in zip(rows,fixed,indices) if a==b]
    median=lambda values:statistics.median(values) if values else 0.
    return dict(changed_count=len(modified),reliable_fraction=sum(r['reliable'] for r in modified)/max(1,len(modified)),
        median_critic_error=median([r['error'] for r in modified]),canonical_median_error=median(canonical),
        feedback_scope='generation-to-real-reference consistency; not held-out quality or per-view causal training gain')
