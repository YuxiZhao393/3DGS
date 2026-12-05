"""Persistent, bounded alternatives around every canonical target trajectory."""
import copy
import numpy as np

from ...views import official_interpolator
from ...view_targets import estimated_to_reference,reference_to_estimated
from ..cover_planning.pool import canonical_views,scaled_pose
from .trajectory import gap,progress

def build_pool(cameras,plan,round_index,options,distance=.5,previous_views=None):
    if not 1<=round_index<=6 or (round_index==1)!=(previous_views is None):raise ValueError('Actual previous poses required')
    defaults=canonical_views(cameras,plan,round_index,distance);first=canonical_views(cameras,plan,1,distance)
    if previous_views is not None and [v['target_index'] for v in previous_views]!=list(range(len(defaults))):raise ValueError('Incomplete previous trajectories')
    real={c['name']:c for c in cameras};poses=np.stack([estimated_to_reference(c['c2w'],plan['alignment']) for c in cameras])
    centers=poses[:,:3,3];d=np.linalg.norm(centers[:,None]-centers[None],axis=-1);np.fill_diagonal(d,np.inf)
    spacing=max(float(np.median(d.min(1))),1e-6);interpolator=official_interpolator();candidates=[];states=[]
    decay=options['local_radius_schedule'][round_index-1]
    for slot,base in enumerate(defaults):
        origin=np.asarray(first[slot]['start_planning_c2w']);current=np.asarray(previous_views[slot]['planning_c2w']) if previous_views else origin
        goal=np.asarray(base['planning_c2w']);normalizer=max(gap(origin,goal,spacing),.25)
        states.append((origin,current,goal,normalizer))
        row=copy.deepcopy(base);row.update(candidate_index=slot,candidate_id=f'r{round_index}_BASELINE_t{slot:03d}',selection_policy='agentic_pool_v3',
            motion_action='BASELINE',proposal_factor=1.,trajectory_origin=origin.tolist(),trajectory_previous=current.tolist(),
            baseline_goal_c2w=goal.tolist(),trajectory_progress=1.,previous_progress=progress(current,origin,goal,spacing),
            progress_deadline=options['progress_deadlines'][round_index-1],goal_offset_spacing=0.,goal_rotation_degrees=0.)
        candidates.append(row)
    for slot,base in enumerate(defaults):
        origin,current,goal,normalizer=states[slot];proposals=[]
        if gap(current,goal,spacing)>1e-8:
            for action,fraction in [('ADVANCE_HALF',.5),('ADVANCE_LARGE',.8)]:
                proposals.append((action,scaled_pose(current,goal,fraction),fraction))
        # These proposals do not depend on an uncompleted path to the goal.
        # Thus reaching the baseline endpoint never removes exploration.
        anchor=estimated_to_reference(real[base['reference_name']]['c2w'],plan['alignment'])
        for amount in options['reference_pull_fractions']:
            proposals.append(('REFERENCE_PULL_'+str(amount),scaled_pose(goal,anchor,amount*decay),1-amount*decay))
        for name,axis,sign in [('LOCAL_LEFT',0,-1),('LOCAL_RIGHT',0,1),('LOCAL_DOWN',1,-1),('LOCAL_UP',1,1)]:
            pose=goal.copy();pose[:3,3]+=sign*goal[:3,axis]*options['lateral_spacing']*spacing*decay
            proposals.append((name,pose,1.))
        for action,pose,factor in proposals:
            offset=float(np.linalg.norm(pose[:3,3]-goal[:3,3])/spacing)
            if offset>options['max_goal_offset_spacing']:continue
            if any(c['target_index']==slot and np.allclose(c['planning_c2w'],pose,atol=1e-8,rtol=0) for c in candidates):continue
            ref_id=int(interpolator.find_nearest_assignments(poses,pose[None])[0]);ref=cameras[ref_id]
            angle=float(np.degrees(np.arccos(np.clip((np.trace(goal[:3,:3].T@pose[:3,:3])-1)/2,-1,1))))
            if angle>options['max_goal_rotation_degrees']:continue
            row=copy.deepcopy(candidates[slot]);row.update(candidate_index=len(candidates),candidate_id=f'r{round_index}_{action}_t{slot:03d}',
                c2w=reference_to_estimated(pose,plan['alignment']).tolist(),planning_c2w=pose.tolist(),reference_name=ref['name'],K=ref['K'],
                start_name=previous_views[slot]['id'] if previous_views else first[slot]['start_name'],start_planning_c2w=current.tolist(),
                motion_action=action,proposal_factor=factor,trajectory_progress=float(np.clip(1-gap(pose,goal,spacing)/normalizer,0,1)),
                goal_offset_spacing=offset,goal_rotation_degrees=angle,shift_distance=None,
                target_reached=bool(np.allclose(pose,plan['targets'][slot]['reference_c2w'],atol=1e-8,rtol=0)))
            candidates.append(row)
    if any(not any(c['target_index']==slot and c['motion_action']!='BASELINE' for c in candidates) for slot in range(len(defaults))):
        raise ValueError('Persistent pool lost alternatives for a target')
    return candidates,list(range(len(defaults)))
