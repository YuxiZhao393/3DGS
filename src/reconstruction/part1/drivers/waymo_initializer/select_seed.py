"""Select a non-planar, well-conditioned SfM seed using images/calibration only.

Reads only COLMAP cameras/images/keypoints/two_view_geometries. No reference or
previous reconstructed poses are accepted. Rules are frozen before fresh runs.
"""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np

PAIR_BASE=2147483647
POLICY=dict(calibrated_config=2,min_matches=200,min_frame_gap=8,min_positive_fraction=.95,
            min_median_parallax_deg=2.0,max_forward_fraction=.995,max_homography_fraction=.80,
            max_bootstrap_rotation_deg=1.0,max_bootstrap_translation_deg=5.0,
            bootstrap_trials=3,bootstrap_seed=42,max_pair_samples=1500,
            ranking='median parallax * sqrt(inlier count) * (1 - homography support)')


def rays(points,K):
    x=np.column_stack((points,np.ones(len(points))))@np.linalg.inv(K).T
    return x/np.linalg.norm(x,axis=1)[:,None]


def rotation_angle(a,b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a@b.T)-1)/2,-1,1))))


def pair_diagnostics(E,a,b,K):
    # Large finite-distance gate avoids treating far but valid points as negative depth.
    _,R,t,mask=cv2.recoverPose(E,a,b,K,distanceThresh=10000.)[:4]
    parallax=np.degrees(np.arccos(np.clip(np.sum((rays(a,K)@R.T)*rays(b,K),axis=1),-1,1)))
    _,hmask=cv2.findHomography(a,b,cv2.RANSAC,2.,maxIters=2000,confidence=.999)
    if hmask is None:
        raise ValueError('Cannot evaluate homography support')
    result=dict(median_parallax_deg=float(np.median(parallax)),p25_parallax_deg=float(np.quantile(parallax,.25)),
                positive_fraction=float((mask.ravel()!=0).mean()),forward_fraction=abs(float(t[2,0])),
                homography_fraction=float(hmask.mean()))
    return result,R,t


def bootstrap(a,b,K,R,t):
    rng=np.random.default_rng(POLICY['bootstrap_seed'])
    rows=[]
    for _ in range(POLICY['bootstrap_trials']):
        index=rng.choice(len(a),min(len(a)//2,500),replace=False)
        E,_=cv2.findEssentialMat(a[index],b[index],K,method=cv2.RANSAC,prob=.999,threshold=1.,maxIters=2000)
        if E is None:
            return None
        _,r,tt,_=cv2.recoverPose(E[:3],a,b,K,distanceThresh=10000.)[:4]
        rows.append(dict(rotation_deg=rotation_angle(r,R),
                         translation_direction_deg=float(np.degrees(np.arccos(np.clip(np.dot(tt[:,0],t[:,0]),-1,1))))))
    return rows


def select(database):
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    start=time.perf_counter()
    rejection={}
    def reject(reason):
        rejection[reason]=rejection.get(reason,0)+1
    with sqlite3.connect('file:'+str(Path(database).resolve())+'?mode=ro',uri=True) as db:
        cameras={}
        for camera_id,model,w,h,blob in db.execute('SELECT camera_id,model,width,height,params FROM cameras'):
            if model!=1:
                raise ValueError('This selector requires fixed PINHOLE calibration')
            fx,fy,cx,cy=np.frombuffer(blob,np.float64)
            cameras[camera_id]=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        image_rows=list(db.execute('SELECT image_id,name,camera_id FROM images'))
        images={i:(name,camera) for i,name,camera in image_rows}
        order={name:i for i,name in enumerate(sorted(row[1] for row in image_rows))}
        points={i:np.frombuffer(blob,np.float32).reshape(n,c)[:,:2].astype(float)
                for i,n,c,blob in db.execute('SELECT image_id,rows,cols,data FROM keypoints')}
        candidates=[]
        for pair_id,count,blob,config,E_blob in db.execute('SELECT pair_id,rows,data,config,E FROM two_view_geometries ORDER BY pair_id'):
            if config!=POLICY['calibrated_config']:
                reject('configuration_'+str(config));continue
            if count<POLICY['min_matches']:
                reject('insufficient_matches');continue
            i,j=divmod(pair_id,PAIR_BASE)
            ni,ci=images[i];nj,cj=images[j]
            if abs(order[ni]-order[nj])<POLICY['min_frame_gap']:
                reject('short_temporal_separation');continue
            if ci!=cj:
                raise ValueError('Only shared calibrated camera is supported')
            K=cameras[ci]
            matches=np.frombuffer(blob,np.uint32).reshape(count,2)
            if len(matches)>POLICY['max_pair_samples']:
                matches=matches[np.linspace(0,count-1,POLICY['max_pair_samples']).astype(int)]
            a=points[i][matches[:,0]];b=points[j][matches[:,1]]
            E=np.frombuffer(E_blob,np.float64).reshape(3,3)
            if not np.isfinite(E).all() or np.linalg.norm(E)<1e-10:
                reject('invalid_E');continue
            details,R,t=pair_diagnostics(E,a,b,K)
            reason=None
            if details['median_parallax_deg']<POLICY['min_median_parallax_deg']:reason='low_parallax'
            elif details['positive_fraction']<POLICY['min_positive_fraction']:reason='cheirality'
            elif details['forward_fraction']>=POLICY['max_forward_fraction']:reason='almost_pure_forward_motion'
            elif details['homography_fraction']>POLICY['max_homography_fraction']:reason='homography_dominated'
            if reason:
                reject(reason);continue
            score=details['median_parallax_deg']*np.sqrt(count)*(1-details['homography_fraction'])
            candidates.append((float(score),dict(image_ids=[i,j],names=[ni,nj],configuration=config,
                                                  matches=count,score=float(score),**details),a,b,K,R,t))
        candidates.sort(key=lambda row:(-row[0],row[1]['names']))
        inspected=[];chosen=None
        for _,record,a,b,K,R,t in candidates:
            trials=bootstrap(a,b,K,R,t)
            record['bootstrap']=trials
            stable=trials is not None and all(r['rotation_deg']<=POLICY['max_bootstrap_rotation_deg']
                          and r['translation_direction_deg']<=POLICY['max_bootstrap_translation_deg'] for r in trials)
            record['bootstrap_passed']=stable
            inspected.append(record)
            if stable:
                chosen=record;break
            reject('unstable_bootstrap')
    if chosen is None:
        raise ValueError('No stable calibrated/non-planar seed passes the frozen policy')
    return dict(chosen=chosen,policy=POLICY,examined_candidate_pairs=inspected,
                prefiltered_candidate_count=len(candidates),rejected_counts=rejection,
                reference_poses_read=False,previous_reconstructed_poses_read=False,
                input_tables=['cameras','images','keypoints','two_view_geometries'],
                selection_seconds=time.perf_counter()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result=select(args.database)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['chosen'],indent=2),flush=True)
