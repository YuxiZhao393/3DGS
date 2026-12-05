"""One constrained model choice per target; facts and budgets belong to tools."""
import json
import math
from .policy_v2 import cap_level,reflection_facts,summarize_feedback,guard_actions

DEFAULTS=dict(version=3,cap_levels=[.5,.75,1.],feature_width=160,reference_count=3,
    progress_deadlines=[.45,.70,.86,.95,.985,1.],lateral_spacing=.08,lateral_last_round=6,
    local_radius_schedule=[1.,1.,.85,.7,.6,.5],reference_pull_fractions=[.1,.2],
    max_goal_offset_spacing=.35,max_goal_rotation_degrees=12.,
    min_relative_support=.85,min_absolute_support=.20,min_relative_reliability=.85,
    minimum_gain=.001,upgrade_helpful_fraction=.6,upgrade_safe_fraction=.8,downgrade_safe_fraction=.5,
    max_model_attempts=1,max_options_per_target=2,model='Qwen/Qwen3-VL-8B-Instruct',model_tokens=256,seed=42)

def validate_options(options):
    if options!=DEFAULTS:raise ValueError('Explicit Agentic v3 options required')

def decision_context(features,fixed,groups,level,history,round_index,options=DEFAULTS):
    by={r['candidate_index']:r for r in features};cards=[]
    for default in fixed:
        base=by[default];target=base['target_index'];available=[]
        for index in groups[target]:
            row=by[index]
            if index==default or not row['eligible']:continue
            available.append(dict(candidate=index,action=row['motion_action'],allowed_reasons=row['valid_reasons'],
                gain=round(row['gain'],5),support_delta=round(row['support']-base['support'],4),
                reliability_delta=round(row['reliability']-base['reliability'],4),
                rgb_error_delta=round(row['render_reference_error']-base['render_reference_error'],5),
                depth_error_delta=round(row['depth_error']-base['depth_error'],5),goal_offset_spacing=round(row['goal_offset_spacing'],4)))
        available.sort(key=lambda row:(-row['gain'],row['candidate']))
        if not available:continue
        recent=[]
        for old in history[-2:]:
            row=old['targets'][target];recent.append(dict(round=old['round'],executed=row['executed_action'],safe=row['safe'],
                helpful=row.get('helpful'),goal_gain=round(row['goal_gain'],5) if row.get('goal_gain') is not None else None))
        cards.append(dict(target=target,baseline=default,options=available[:options['max_options_per_target']],history=recent))
    cards.sort(key=lambda row:(-row['options'][0]['gain'],row['target']))
    maximum=math.floor(len(fixed)*options['cap_levels'][level])
    return dict(round=round_index,max_changes=maximum,targets=cards[:maximum],evaluated_targets=len(fixed),eligible_targets=len(cards),
        reflection=reflection_facts(history),intrinsics_unchanged=True,terminal_refresh=False,
        decision_schema='choices[i] corresponds to targets[i]; 0 keeps baseline; 1 or 2 selects that option. No target IDs, reasons or counters to invent.',
        motion_semantics='Bounded reference-supported alternatives around the current canonical goal remain available after that goal is reached.')

def parse_choices(raw,context):
    value=json.loads(raw)
    if set(value)!={'choices'} or not isinstance(value['choices'],list):raise ValueError('Return only the choices array')
    choices=value['choices']
    if len(choices)!=len(context['targets']):raise ValueError('Exactly one choice per supplied target required')
    actions={}
    for choice,card in zip(choices,context['targets']):
        if type(choice) is not int or not 0<=choice<=len(card['options']):raise ValueError('Choice is outside this target options')
        if choice:
            row=card['options'][choice-1]
            if not row['allowed_reasons']:raise ValueError('Candidate has no measured evidence')
            actions[card['target']]=dict(candidate=row['candidate'],reason=row['allowed_reasons'][0])
    return actions

def resolve(raw,request):
    actions=parse_choices(raw,request['context'])
    selected,bounds=guard_actions(actions,request['features'],request['fixed'],{int(k):v for k,v in request['groups'].items()},request['context'])
    bounds.update(proposed_changes=len(actions),veto_count=0,invalid_plan_attempts=0)
    return actions,selected,bounds

def token_schedule(tokenizer,context):
    """A linear grammar, including target-specific option limits and fixed length."""
    def literal(text):return [[i] for i in tokenizer.encode(text,add_special_tokens=False)]
    digits={i:tokenizer.encode(str(i),add_special_tokens=False) for i in range(3)}
    if any(len(ids)!=1 for ids in digits.values()):raise ValueError('Choice digits must be atomic tokens')
    schedule=literal('{"choices":[')
    for index,card in enumerate(context['targets']):
        if index:schedule+=literal(',')
        schedule.append([digits[i][0] for i in range(len(card['options'])+1)])
    schedule+=literal(']}')
    return schedule
