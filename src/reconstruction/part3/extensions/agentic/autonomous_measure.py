"""Raw observations for Agent judgment: no weighted utility, ranking or vetoes."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .geometry import Evidence,scaled_camera,warp

def project(evidence,row):
    camera=scaled_camera(row,evidence.width,evidence.height,evidence.manifest['width'],evidence.manifest['height'])
    position=np.asarray(row['c2w'])[:3,3]
    primary=next(i for i,r in enumerate(evidence.refs) if r[0]['name']==row['reference_name'])
    nearest=sorted(range(len(evidence.refs)),key=lambda i:np.linalg.norm(np.asarray(evidence.refs[i][0]['c2w'])[:3,3]-position))
    refs=[primary]+[i for i in nearest if i!=primary][:evidence.reference_count-1]
    images=[warp(rgb,depth,ref,camera,evidence.width,evidence.height) for ref,rgb,depth in [evidence.refs[i] for i in refs]]
    color,valid,z=images[0];expected=color.copy();total=valid.astype(float);rgb_errors=[];geometry=[];common_count=0
    for image,mask,depth in images[1:]:
        common=valid&mask;common_count+=int(common.sum())
        if not common.any():continue
        disagreement=np.abs(depth[common]-z[common])/np.maximum(z[common],1e-6);geometry.extend(disagreement.tolist())
        consistent=common.copy();consistent[common]=disagreement<.15
        if consistent.any():rgb_errors.extend(np.abs(image[consistent]-color[consistent]).mean(1).tolist())
        expected[consistent]+=image[consistent];total[consistent]+=1
    expected/=np.maximum(total[...,None],1)
    return camera,expected,valid,z,dict(real_reference_support=float(valid.mean()),
        multi_reference_rgb_disagreement=float(np.median(rgb_errors)) if rgb_errors else None,
        multi_reference_depth_disagreement=float(np.median(geometry)) if geometry else None,
        cross_reference_overlap_samples=common_count,reference_names=[evidence.refs[i][0]['name'] for i in refs])

class Measurements:
    def __init__(self,scene,training,prepared,options,previous=None):
        self.scene=scene;self.training=training;self.prepared=prepared;self.options=options;self.evidence={};self.cache={};self.previews={}
        from ..cover_planning.scorer import Model,Camera
        self.coverage=Model(scene,{})
        history=[dict(c2w=r['c2w'],K=r['K'],candidate_id=f'real_{i}') for i,r in enumerate(training['cameras'])]+list(previous or [])
        self.coverage.update_view_attributes([Camera(row,training['width'],training['height']) for row in history])
    def measure(self,rows,width=None):
        width=width or self.options['feature_width']
        if width not in self.evidence:self.evidence[width]=Evidence(self.training,self.prepared,width,self.options['reference_count'])
        evidence=self.evidence[width];result=[]
        for row in rows:
            camera,expected,valid,z,raw=project(evidence,row);rgb,depth,alpha=self.scene.render_numpy(camera,evidence.width,evidence.height)
            finite=valid&np.isfinite(depth)&np.isfinite(z)
            raw.update(candidate_id=row['candidate_id'],target=row['target_index'],reference=row['reference_name'],measurement_width=width,
                reference_index=next(i for i,r in enumerate(self.training['cameras']) if r['name']==row['reference_name']),
                render_reference_error=float(np.abs(rgb[valid]-expected[valid]).mean()) if valid.any() else None,
                relative_depth_error=float(np.median(np.abs(depth[finite]-z[finite])/np.maximum(z[finite],1e-6))) if finite.any() else None,
                rendered_opacity_coverage=float((alpha>=.5).mean()))
            from ..cover_planning.scorer import Camera
            self.coverage.view_metric_score_for_camera(Camera(row,self.training['width'],self.training['height']))
            raw['observed_direction_coverage']=self.coverage.calls[-1]['score']
            result.append(raw)
            self.previews[(row['candidate_id'],width)]=np.round(np.clip(rgb,0,1)*255).astype(np.uint8)
            if width==self.options['feature_width']:self.cache[row['candidate_id']]=(expected,valid)
        return result

def sheet(path,rows,previews,width):
    tiles=[]
    for row in rows:
        tile=Image.new('RGB',(192,132),'white');draw=ImageDraw.Draw(tile)
        draw.text((3,2),f'{row["candidate_id"]} target={row["target_index"]}',fill='black')
        tile.paste(Image.fromarray(previews[(row['candidate_id'],width)]).resize((192,108)),(0,20));tiles.append(tile)
    if not tiles:tiles=[Image.new('RGB',(192,132),'white')]
    out=Image.new('RGB',(192*3,132*((len(tiles)+2)//3)),(220,220,220))
    for i,tile in enumerate(tiles):out.paste(tile,((i%3)*192,(i//3)*132))
    out.save(path)

def real_sheet(path,training):
    tiles=[]
    for i,row in enumerate(training['cameras']):
        tile=Image.new('RGB',(192,132),'white');draw=ImageDraw.Draw(tile);draw.text((3,2),f'real {i}: {row["name"]}',fill='black')
        tile.paste(Image.open(row['image']).convert('RGB').resize((192,108)),(0,20));tiles.append(tile)
    out=Image.new('RGB',(192*3,132*((len(tiles)+2)//3)),(220,220,220))
    for i,tile in enumerate(tiles):out.paste(tile,((i%3)*192,(i//3)*132))
    out.save(path)

def camera_bank(rows,state):
    origin=np.mean(np.asarray([r['c2w'] for r in state['real']])[:,:3,3],axis=0)
    return [dict(index=i,name=row.get('name',row.get('id',row.get('candidate_id',''))),
        center=((np.asarray(row['c2w'])[:3,3]-origin)/state['spacing']).round(4).tolist(),
        forward=np.asarray(row['c2w'])[:3,2].round(4).tolist(),right=np.asarray(row['c2w'])[:3,0].round(4).tolist()) for i,row in enumerate(rows)]

def compact(value):
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
    if isinstance(value,list):return [compact(v) for v in value]
    if isinstance(value,float):return round(value,6)
    return value
