"""Stateful camera motions that catch up with the canonical baseline endpoint."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation

from ...views import official_interpolator
from ...view_targets import estimated_to_reference,reference_to_estimated
from ..cover_planning.pool import canonical_views,scaled_pose

ACTIONS=('ADVANCE_HALF','ADVANCE_LARGE','LOCAL_LEFT','LOCAL_RIGHT')

def gap(a,b,spacing):
    a,b=np.asarray(a),np.asarray(b)
    rotation=Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()
    return float(np.linalg.norm(a[:3,3]-b[:3,3])/spacing+.25*rotation)

def progress(pose,origin,goal,spacing):
    initial=gap(origin,goal,spacing)
    return float(np.clip(1-gap(pose,goal,spacing)/max(initial,1e-8),0,1)) if initial>1e-8 else 1.

def build_pool(cameras,plan,round_index,options,distance=.5,previous_views=None):
    if not 1<=round_index<=len(options['progress_deadlines']) or (round_index==1 and previous_views is not None) or (round_index>1 and previous_views is None):
        raise ValueError('Stateful rounds require their actual previous execution')
    defaults=canonical_views(cameras,plan,round_index,distance)
    first=canonical_views(cameras,plan,1,distance)
    real={c['name']:c for c in cameras}
    poses=np.stack([estimated_to_reference(c['c2w'],plan['alignment']) for c in cameras])
    centers=poses[:,:3,3];distances=np.linalg.norm(centers[:,None]-centers[None],axis=-1)
    np.fill_diagonal(distances,np.inf);spacing=max(float(np.median(distances.min(1))),1e-6)
    if previous_views is not None and [v['target_index'] for v in previous_views]!=list(range(len(defaults))):
        raise ValueError('Previous executed trajectories are incomplete')
    deadline=options['progress_deadlines'][round_index-1]
    states=[];candidates=[]
    for slot,base in enumerate(defaults):
        origin=np.asarray(first[slot]['start_planning_c2w'])
        current=np.asarray(previous_views[slot]['planning_c2w']) if previous_views else origin
        goal=np.asarray(base['planning_c2w']);initial=gap(origin,goal,spacing)
        state=dict(origin=origin,current=current,goal=goal,initial=initial,
            previous_progress=progress(current,origin,goal,spacing))
        states.append(state)
        row=copy.deepcopy(base);row.update(selection_policy='agentic_pool_v2',candidate_id=f'r{round_index}_BASELINE_t{slot:03d}',
            candidate_index=slot,proposal_factor=1.,motion_action='BASELINE',pose_step_fraction=1.,
            trajectory_previous=current.tolist(),trajectory_origin=origin.tolist(),baseline_goal_c2w=goal.tolist(),
            trajectory_progress=1.,previous_progress=state['previous_progress'],progress_deadline=deadline)
        candidates.append(row)
    if round_index==len(options['progress_deadlines']):return candidates,list(range(len(defaults)))
    interpolator=official_interpolator()
    for action in ACTIONS:
        for slot,base in enumerate(defaults):
            state=states[slot];origin,current,goal=state['origin'],state['current'],state['goal']
            remaining=gap(current,goal,spacing)
            if remaining<1e-8:continue
            required=max(0.,1-(1-deadline)*state['initial']/remaining)
            fraction=max(.5 if action=='ADVANCE_HALF' else .8,required)
            fraction=min(1.,fraction);pose=scaled_pose(current,goal,fraction)
            if action.startswith('LOCAL_'):
                if round_index>options['lateral_last_round']:continue
                available=max(0.,(1-deadline)*state['initial']-gap(pose,goal,spacing))
                radius=min(options['lateral_spacing']*spacing*.6**(round_index-1),available*spacing*.45)
                if radius<1e-7:continue
                direction=goal[:3,3]-current[:3,3];right=pose[:3,0].copy()
                if np.linalg.norm(direction)>1e-8:
                    direction/=np.linalg.norm(direction);right-=right.dot(direction)*direction
                if np.linalg.norm(right)<1e-8:continue
                right/=np.linalg.norm(right);pose[:3,3]+=right*radius*(1 if action=='LOCAL_RIGHT' else -1)
            value=progress(pose,origin,goal,spacing)
            if value+1e-7<max(deadline,state['previous_progress']):continue
            if any(c['target_index']==slot and np.allclose(c['planning_c2w'],pose,atol=1e-8,rtol=0) for c in candidates):continue
            ref_id=int(interpolator.find_nearest_assignments(poses,pose[None])[0]);ref=cameras[ref_id]
            row=copy.deepcopy(base);row.update(c2w=reference_to_estimated(pose,plan['alignment']).tolist(),planning_c2w=pose.tolist(),
                K=ref['K'],reference_name=ref['name'],start_name=previous_views[slot]['id'] if previous_views else first[slot]['start_name'],
                start_planning_c2w=current.tolist(),shift_distance=None,target_reached=bool(np.allclose(pose,plan['targets'][slot]['reference_c2w'],atol=1e-8,rtol=0)),
                selection_policy='agentic_pool_v2',candidate_id=f'r{round_index}_{action}_t{slot:03d}',candidate_index=len(candidates),
                proposal_factor=fraction,motion_action=action,pose_step_fraction=fraction,trajectory_previous=current.tolist(),
                trajectory_origin=origin.tolist(),baseline_goal_c2w=goal.tolist(),trajectory_progress=value,
                previous_progress=state['previous_progress'],progress_deadline=deadline)
            candidates.append(row)
    return candidates,list(range(len(defaults)))
