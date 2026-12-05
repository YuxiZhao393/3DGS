"""Current-reconstruction need and real-reference reliability for bounded actions."""
import math
import numpy as np

def calibrate(features,candidates,fixed,history,round_index,options):
    by={r['candidate_index']:r for r in features}
    scales=dict(rgb=max(float(np.median([by[i]['render_reference_error'] for i in fixed])),.01),
        depth=max(float(np.median([by[i]['depth_error'] for i in fixed])),.01))
    for row,candidate in zip(features,candidates):
        row.pop('utility',None)
        row.update(motion_action=candidate['motion_action'],progress=candidate['trajectory_progress'],
            previous_progress=candidate['previous_progress'],deadline=candidate['progress_deadline'],
            goal_offset_spacing=candidate['goal_offset_spacing'],goal_rotation_degrees=candidate['goal_rotation_degrees'])
        row['need']=.65*row['render_reference_error']/(row['render_reference_error']+scales['rgb'])+.35*row['depth_error']/(row['depth_error']+scales['depth'])
    for row in features:
        base=by[fixed[row['target_index']]];action=row['motion_action']
        if action=='BASELINE':
            row.update(gain=0.,eligible=True,valid_reasons=['KEEP_BASELINE'],veto_reasons=[]);continue
        quality=row['reliability']-base['reliability'];need=row['need']-base['need'];novelty=row['novelty']-base['novelty']
        curriculum=.5*max(quality,0) if round_index<=2 and base['render_reference_error']>=scales['rgb'] else 0.
        parallax=.025*base['need'] if action.startswith('LOCAL_') and row['reliability']>=base['reliability']*.95 else 0.
        repeat=0.
        for old in history[-2:]:
            last=old['targets'][row['target_index']]
            if last['modified'] and last['executed_action']==action and last.get('helpful') is False:repeat+=.025
        gain=.35*need+.35*quality+.15*novelty+curriculum+parallax-.02*row['goal_offset_spacing']-repeat
        reasons=[];veto=[]
        if row['support']>=base['support']+.025:reasons.append('MORE_REAL_SUPPORT')
        if quality>=.025:reasons.append('LOWER_GENERATION_RISK')
        if gain>=.003:reasons.append('POSITIVE_TOOL_GAIN')
        if parallax>0:reasons.append('SUPPORTED_NEW_PARALLAX')
        if curriculum>.005:reasons.append('SUPPORTED_EARLY_CURRICULUM')
        if row['support']<max(options['min_absolute_support'],base['support']*options['min_relative_support']):veto.append('INSUFFICIENT_SUPPORT')
        if row['reliability']<base['reliability']*options['min_relative_reliability']:veto.append('RISK_INCREASE')
        if row['goal_offset_spacing']>options['max_goal_offset_spacing'] or row['goal_rotation_degrees']>options['max_goal_rotation_degrees']:veto.append('OUTSIDE_GOAL_NEIGHBORHOOD')
        if gain<options['minimum_gain']:veto.append('NEGATIVE_PAIRED_GAIN')
        if not reasons:veto.append('NO_SUPPORTED_REASON')
        row.update(gain=float(gain),eligible=not veto,valid_reasons=reasons,veto_reasons=veto)
        if not math.isfinite(gain):raise ValueError('Nonfinite current-model gain')
    return features,scales
