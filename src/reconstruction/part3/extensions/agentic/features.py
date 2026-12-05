"""Relative, non-saturating planning evidence and verifiable reason codes."""
import math
import numpy as np

def calibrate(features,candidates,fixed,history,round_index,options):
    by_index={r['candidate_index']:r for r in features};scales=dict(
        rgb=max(float(np.median([by_index[i]['render_reference_error'] for i in fixed])),.01),
        depth=max(float(np.median([by_index[i]['depth_error'] for i in fixed])),.01))
    for row,candidate in zip(features,candidates):
        row.pop('utility',None)  # Discard the legacy hard-clipped score; only calibrated gain is used.
        row.update(motion_action=candidate['motion_action'],progress=candidate['trajectory_progress'],
            previous_progress=candidate['previous_progress'],deadline=candidate['progress_deadline'])
        row['need']=.65*row['render_reference_error']/(row['render_reference_error']+scales['rgb'])+.35*row['depth_error']/(row['depth_error']+scales['depth'])
    for row in features:
        base=by_index[fixed[row['target_index']]];action=row['motion_action']
        if action=='BASELINE':
            row.update(gain=0.,eligible=True,valid_reasons=['KEEP_BASELINE'],veto_reasons=[]);continue
        quality_delta=row['reliability']-base['reliability'];need_delta=row['need']-base['need']
        progress_delta=row['progress']-base['progress'];novelty_delta=row['novelty']-base['novelty']
        curriculum=(.5*max(quality_delta,0)) if round_index<=2 and base['render_reference_error']>=scales['rgb'] else 0.
        lateral=.04*base['need'] if action.startswith('LOCAL_') and row['reliability']>=base['reliability']*.95 else 0.
        repetition=0.
        for old in history[-2:]:
            previous=old['targets'][row['target_index']]
            if previous['executed_action']==action and previous['modified'] and previous.get('helpful') is False:repetition+=.025
        gain=.4*need_delta+.3*quality_delta+.15*progress_delta+.15*novelty_delta+curriculum+lateral-repetition
        reasons=[];veto=[]
        if row['support']>=base['support']+.025:reasons.append('MORE_REAL_SUPPORT')
        if quality_delta>=.025:reasons.append('LOWER_GENERATION_RISK')
        if gain>=.003:reasons.append('POSITIVE_TOOL_GAIN')
        if action.startswith('LOCAL_') and lateral>0:reasons.append('SUPPORTED_NEW_PARALLAX')
        if curriculum>.005:reasons.append('SUPPORTED_EARLY_CURRICULUM')
        if row['support']<max(options['min_absolute_support'],base['support']*options['min_relative_support']):veto.append('INSUFFICIENT_SUPPORT')
        if row['reliability']<base['reliability']*options['min_relative_reliability']:veto.append('RISK_INCREASE')
        if row['progress']+1e-7<max(row['deadline'],row['previous_progress']):veto.append('TRAJECTORY_REGRESSION')
        if gain<options['minimum_gain']:veto.append('NEGATIVE_PAIRED_GAIN')
        if not reasons:veto.append('NO_SUPPORTED_REASON')
        row.update(gain=float(gain),eligible=not veto,valid_reasons=reasons,veto_reasons=veto)
        if not math.isfinite(gain):raise ValueError('Nonfinite planning gain')
    return features,scales
