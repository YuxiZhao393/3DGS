"""Low-resolution evidence from registered real RGB/DA3 only; no test image access."""
from pathlib import Path
import numpy as np
from PIL import Image
from ...protocol import read_json,sha256

def scaled_camera(row,width,height,source_width,source_height):
    camera=dict(row);K=np.array(row['K'],dtype=float).copy();sx=width/source_width;sy=height/source_height
    K[0,:]*=sx;K[1,:]*=sy;K[0,2]+=(sx-1)/2;K[1,2]+=(sy-1)/2
    camera['K']=K.tolist();return camera

def warp(rgb,depth,reference,candidate,width,height):
    """Z-buffered forward warp in integer-center OpenCV coordinates."""
    y,x=np.mgrid[:height,:width];ray=np.stack([x,y,np.ones_like(x)],axis=-1).reshape(-1,3)
    ref=np.asarray(reference['c2w']);view=np.asarray(candidate['c2w']);K=np.asarray(candidate['K'])
    xyz=(ray@np.linalg.inv(np.asarray(reference['K'])).T)*depth.reshape(-1,1)
    xyz=(xyz@ref[:3,:3].T+ref[:3,3]-view[:3,3])@view[:3,:3]
    z=xyz[:,2];project=xyz@K.T
    u=np.rint(project[:,0]/np.maximum(z,1e-8)).astype(int);v=np.rint(project[:,1]/np.maximum(z,1e-8)).astype(int)
    valid=np.isfinite(xyz).all(1)&np.isfinite(depth.reshape(-1))&(depth.reshape(-1)>0)&(z>.01)&(u>=0)&(u<width)&(v>=0)&(v<height)
    idx=v[valid]*width+u[valid];z=z[valid];colors=rgb.reshape(-1,3)[valid]
    zbuffer=np.full(width*height,np.inf);np.minimum.at(zbuffer,idx,z)
    visible=z<=zbuffer[idx]*1.02;idx=idx[visible];colors=colors[visible]
    sums=np.zeros((width*height,3));counts=np.zeros(width*height)
    np.add.at(sums,idx,colors);np.add.at(counts,idx,1)
    image=(sums/np.maximum(counts[:,None],1)).reshape(height,width,3).astype(np.float32)
    return image,np.isfinite(zbuffer).reshape(height,width),zbuffer.reshape(height,width).astype(np.float32)

class Evidence:
    def __init__(self,manifest,prepared,width=160,reference_count=3):
        self.manifest=manifest;self.width=width;self.height=round(manifest['height']*width/manifest['width'])
        self.reference_count=reference_count;self.refs=[]
        provenance=read_json(Path(prepared)/'reference_depths/provenance.json')
        if provenance['training_sha256']!=sha256(Path(prepared)/'training.json'):raise ValueError('Reference-depth training identity changed')
        for row in manifest['cameras']:
            if row['name'] in manifest['excluded_test_names']:raise ValueError('Test image in reference evidence')
            camera=scaled_camera(row,self.width,self.height,manifest['width'],manifest['height'])
            rgb=np.asarray(Image.open(row['image']).convert('RGB').resize((self.width,self.height),Image.Resampling.BILINEAR),dtype=np.float32)/255
            depth_path=Path(prepared)/'reference_depths'/(Path(row['name']).stem+'.npy')
            if sha256(depth_path)!=provenance['images'][row['name']]['sha256']:raise ValueError('Reference depth changed: '+row['name'])
            depth=np.load(depth_path)
            depth=np.asarray(Image.fromarray(depth).resize((self.width,self.height),Image.Resampling.NEAREST))
            self.refs.append((camera,rgb,depth))
        centers=np.array([r[0]['c2w'] for r in self.refs])[:,:3,3]
        distances=np.linalg.norm(centers[:,None]-centers[None],axis=-1);np.fill_diagonal(distances,np.inf)
        self.spacing=max(float(np.median(distances.min(1))),1e-6)

    def project(self,row):
        camera=scaled_camera(row,self.width,self.height,self.manifest['width'],self.manifest['height'])
        position=np.asarray(row['c2w'])[:3,3]
        primary=next(i for i,r in enumerate(self.refs) if r[0]['name']==row['reference_name'])
        nearest=sorted(range(len(self.refs)),key=lambda i:np.linalg.norm(np.asarray(self.refs[i][0]['c2w'])[:3,3]-position))
        selected=[primary]+[i for i in nearest if i!=primary][:self.reference_count-1]
        projections=[warp(rgb,depth,ref,camera,self.width,self.height) for ref,rgb,depth in [self.refs[i] for i in selected]]
        color,valid,z=projections[0];support=valid.copy();expected=color.copy();total=valid.astype(float)
        errors=[];geometry=[]
        for image,mask,depth in projections[1:]:
            common=valid&mask
            if common.any():
                agreement=np.abs(depth[common]-z[common])/np.maximum(z[common],1e-6)
                geometry.extend(agreement.tolist())
                consistent=common.copy();consistent[common]=agreement<.15
                if consistent.any():errors.extend(np.abs(image[consistent]-color[consistent]).mean(1).tolist())
            else:consistent=np.zeros_like(mask)
            expected[consistent]+=image[consistent];total[consistent]+=1
        expected/=np.maximum(total[...,None],1)
        return camera,expected,support,z,dict(support=float(valid.mean()),
            multi_reference_error=float(np.median(errors)) if errors else .15,
            multi_geometry_error=float(np.median(geometry)) if geometry else .3,
            primary_name=row['reference_name'],evidence_reference_names=[self.refs[i][0]['name'] for i in selected])

    def features(self,scene,candidates,fixed,plan,coverage):
        records=[];cache={};previews=[];by_score={r['candidate_id']:r for r in coverage}
        for row in candidates:
            camera,expected,valid,z,quality=self.project(row)
            rendered,depth,_=scene.render_numpy(camera,self.width,self.height)
            error=float(np.abs(rendered[valid]-expected[valid]).mean()) if valid.any() else 1.
            depth_error=float(np.median(np.abs(depth[valid]-z[valid])/np.maximum(z[valid],1e-6))) if valid.any() else 1.
            primary=next(r[0] for r in self.refs if r[0]['name']==row['reference_name'])
            pose=np.asarray(row['c2w']);reference=np.asarray(primary['c2w']);target=np.asarray(plan['targets'][row['target_index']]['c2w'])
            angle=float(np.degrees(np.arccos(np.clip((np.trace(reference[:3,:3].T@pose[:3,:3])-1)/2,-1,1))))
            distance=float(np.linalg.norm(reference[:3,3]-pose[:3,3])/self.spacing)
            initial=max(float(np.linalg.norm(target[:3,3]-reference[:3,3])),self.spacing*.1)
            progress=float(np.clip(1-np.linalg.norm(target[:3,3]-pose[:3,3])/initial,0,1))
            reliability=quality['support']*np.exp(-2*quality['multi_reference_error']-quality['multi_geometry_error']-.15*distance-angle/120)
            score=by_score[row['candidate_id']]['score']
            record=dict(candidate_index=row['candidate_index'],candidate_id=row['candidate_id'],target_index=row['target_index'],
                proposal_factor=row['proposal_factor'],render_reference_error=error,depth_error=float(depth_error),
                reliability=float(reliability),novelty=1-score if score is not None else 0.,progress=progress,
                distance_spacing=distance,rotation_degrees=angle,**quality)
            from .policy import utility
            record['utility']=utility(record);records.append(record)
            cache[row['candidate_index']]=(expected,valid)
            previews.append(np.round(np.clip(rendered,0,1)*255).astype(np.uint8))
        return records,cache,previews

def critic(image,expected,valid,support_threshold=.55,max_error=.12):
    image=np.asarray(Image.open(image).convert('RGB').resize((expected.shape[1],expected.shape[0]),Image.Resampling.BILINEAR),dtype=np.float32)/255
    error=float(np.abs(image[valid]-expected[valid]).mean()) if valid.any() else 1.
    return dict(error=error,support=float(valid.mean()),reliable=bool(valid.mean()>=support_threshold and error<=max_error))
