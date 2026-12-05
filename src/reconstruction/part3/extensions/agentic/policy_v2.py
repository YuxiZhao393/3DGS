"""Evidence-checked sparse decisions, paired feedback and adaptive budgets."""
import json
import math
import statistics

DEFAULTS=dict(version=2,cap_levels=[.5,.75,1.],feature_width=160,reference_count=3,
    progress_deadlines=[.45,.70,.86,.95,.985,1.],lateral_spacing=.08,lateral_last_round=3,
    min_relative_support=.85,min_absolute_support=.20,min_relative_reliability=.85,
    minimum_gain=-.005,upgrade_helpful_fraction=.6,upgrade_safe_fraction=.8,
    downgrade_safe_fraction=.5,max_model_attempts=3,max_options_per_target=2,
    model='Qwen/Qwen3-VL-8B-Instruct',model_tokens=1800,seed=42)

def validate_options(options):
    if options!=DEFAULTS:raise ValueError('Explicit Agentic v2 configuration required')

def cap_level(history,options=DEFAULTS):
    if not history:return 0
    level=history[-1]['cap_level'];last=history[-1]['feedback']
    if last['changed_count'] and (last.get('goal_degraded',False) or last['safe_fraction']<options['downgrade_safe_fraction']):
        return max(0,level-1)
    recent=history[-2:]
    if len(recent)==2 and all(r['cap_level']==level and r['feedback']['changed_count']>0
        and r['feedback'].get('post_optimization_measured',False)
        and not r['feedback'].get('goal_degraded',False)
        and r['feedback']['safe_fraction']>=options['upgrade_safe_fraction']
        and r['feedback']['helpful_fraction']>=options['upgrade_helpful_fraction'] for r in recent):
        return min(2,level+1)
    return level

def reflection_facts(history):
    if not history:return dict(previous_proposed=0,previous_executed=0,previous_vetoed=0,previous_helpful=0)
    last=history[-1]
    return dict(previous_proposed=last['decision']['proposed_changes'],previous_executed=last['decision']['actual_changes'],
        previous_vetoed=last['decision']['veto_count'],previous_helpful=sum(bool(t.get('helpful',False)) for t in last['targets'] if t['modified']))

def decision_context(features,fixed,groups,level,history,round_index,options=DEFAULTS):
    by_index={f['candidate_index']:f for f in features};cards=[]
    for default in fixed:
        base=by_index[default];target=base['target_index'];available=[]
        for index in groups[target]:
            row=by_index[index]
            if index==default or not row['eligible']:continue
            available.append(dict(candidate=index,action=row['motion_action'],allowed_reasons=row['valid_reasons'],
                gain=round(row['gain'],5),support_delta=round(row['support']-base['support'],4),
                reliability_delta=round(row['reliability']-base['reliability'],4),
                achieved_progress=round(row['progress'],4),progress_from_previous=round(row['progress']-row['previous_progress'],4),
                rgb_error_delta=round(row['render_reference_error']-base['render_reference_error'],5),
                depth_error_delta=round(row['depth_error']-base['depth_error'],5)))
        available.sort(key=lambda row:(-row['gain'],row['candidate']))
        if available:
            previous=[]
            for old in history[-2:]:
                row=old['targets'][target]
                previous.append(dict(round=old['round'],proposed=row['proposed_action'],executed=row['executed_action'],
                    veto=row['veto_reason'],safe=row['safe'],helpful=row.get('helpful'),
                    generated_gain=round(row['generated_gain'],5),goal_gain=round(row['goal_gain'],5) if row.get('goal_gain') is not None else None))
            cards.append(dict(target=target,baseline=default,previous_progress=round(base['previous_progress'],4),
                deadline=base['deadline'],options=available[:options['max_options_per_target']],history=previous))
    cards.sort(key=lambda row:(-row['options'][0]['gain'],row['target']))
    maximum=math.floor(len(fixed)*options['cap_levels'][level]);shortlist=cards[:maximum]
    return dict(round=round_index,max_changes=maximum,reflection=reflection_facts(history),targets=shortlist,
        evaluated_targets=len(fixed),eligible_targets=len(cards),intrinsics_unchanged=True,
        motion_semantics='Half/large advance from the LAST EXECUTED pose toward THIS round fixed-baseline pose. Intrinsics/focal length never change.',
        terminal_refresh=(round_index==6))

def parse_response(text,context):
    parsed=None;decoder=json.JSONDecoder()
    for pos,char in enumerate(text):
        if char!='{':continue
        try:value,_=decoder.raw_decode(text[pos:])
        except ValueError:continue
        if isinstance(value,dict) and isinstance(value.get('changes'),list):parsed=value;break
    if parsed is None:raise ValueError('Return one JSON object containing reflection and changes')
    reflection=parsed.get('reflection')
    if reflection!=context['reflection'] or not isinstance(reflection,dict) or any(type(v) is not int for v in reflection.values()):
        raise ValueError('Reflection counts contradict executed history; copy the supplied reflection exactly')
    if len(parsed['changes'])>context['max_changes']:raise ValueError('Modification budget exceeded')
    cards={r['target']:r for r in context['targets']};actions={}
    for row in parsed['changes']:
        if not isinstance(row,dict):raise ValueError('Each change must be an object with target, candidate and reason')
        target=row.get('target');index=row.get('candidate');reason=row.get('reason')
        if type(target) is not int or target not in cards or target in actions:raise ValueError('Unknown or duplicate target; use shortlist targets only')
        available={r['candidate']:r for r in cards[target]['options']}
        if type(index) is not int or index not in available:raise ValueError('Candidate is not an eligible option for this target')
        if reason not in available[index]['allowed_reasons']:
            option=available[index]
            raise ValueError(f"target={target} candidate={index}: reason={reason!r} has no supporting numerical evidence; "
                f"gain={option.get('gain')}; allowed_reasons={option['allowed_reasons']}. "
                'Copy one allowed reason for this exact candidate, or omit this change; no minimum quota.')
        actions[target]=dict(candidate=index,reason=reason)
    return actions

def guard_actions(actions,features,fixed,groups,context):
    by_index={r['candidate_index']:r for r in features};chosen=list(fixed)
    if len(actions)>context['max_changes']:raise ValueError('Budget violation')
    for slot,base in enumerate(fixed):
        target=by_index[base]['target_index']
        if target not in actions:continue
        row=actions[target];index=row['candidate']
        if index not in groups[target] or not by_index[index]['eligible'] or row['reason'] not in by_index[index]['valid_reasons']:
            raise ValueError('Invalid guarded action')
        chosen[slot]=index
    return chosen,dict(cap_fraction=context['max_changes']/len(fixed),max_changes=context['max_changes'],
        proposed_changes=len(actions),actual_changes=sum(a!=b for a,b in zip(chosen,fixed)),veto_count=0,
        semantics='All numerical/semantic vetoes are fed back before execution, not silently applied afterward')

def summarize_feedback(rows,post=False):
    modified=[r for r in rows if r['modified']]
    med=lambda values:float(statistics.median(values)) if values else None
    return dict(changed_count=len(modified),safe_fraction=sum(r['safe'] for r in modified)/len(modified) if modified else None,
        helpful_fraction=sum(r.get('helpful',False) for r in modified)/len(modified) if modified and post else None,
        post_optimization_measured=post,median_generated_gain=med([r['generated_gain'] for r in modified]),
        median_goal_gain=med([r['goal_gain'] for r in modified]) if modified and post else None,
        goal_degraded=bool(modified and post and med([r['goal_gain'] for r in modified])<-.001),
        scope='Paired within-target, fixed-pixel real-reference proxies; no test RGB and no per-view causal attribution')
