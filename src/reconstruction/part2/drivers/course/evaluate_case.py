"""Post-hoc GT-only global Sim(3) pose/NVS evaluation of frozen i3dgs models."""
from reconstruction.common.paths import asset_root, case_root
import argparse,json,sys,os,math,time,traceback,csv,hashlib
from pathlib import Path
import numpy as np
R=case_root()
# Evaluation only: reference poses never enter run_case or the official reconstruction.
from pose_reference import reference,umeyama,align_poses,angle_degrees,stats
p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('setting');p.add_argument('--smoke',action='store_true');p.add_argument('--case-tag');cli=p.parse_args()
case=R/('smoke_run' if cli.smoke else 'runs/'+cli.dataset+'/'+(cli.case_tag or cli.setting))
os.chdir(case/'work')
manifest=json.loads((R/'data'/cli.dataset/'manifest.json').read_text())
for name in manifest['test_names']:
 assert hashlib.sha256((R/'data'/cli.dataset/'evaluation/images'/name).read_bytes()).hexdigest()==manifest['hashes'][name]['prepared_sha256'],'Evaluation RGB changed: '+name
ref_names,ref,refmeta=reference(cli.dataset);ref_by=dict(zip(ref_names,ref))
(case/'reference_provenance.json').write_text(json.dumps(refmeta,indent=2))
import torch,torch.nn.functional as F
from scene.scene_model import SceneModel
from args import get_args
from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
from fused_ssim import fused_ssim
from PIL import Image
import lpips
sys.argv=['train.py','-s',str(R/'data'/cli.dataset/cli.setting),'-m',str(case/'evaluation'),'--viewer_mode','none'];args=get_args()
metric=lpips.LPIPS(net='vgg').cuda().eval()
K=np.array(manifest['K']);w=manifest['width'];h=manifest['height']

def camera_array(metadata):
 rows=metadata['keyframes'];names=[r['info']['name'] for r in rows];assert len(set(names))==len(names)
 poses=np.linalg.inv(np.asarray([r['Rt'] for r in rows],float))
 chronological={n:i for i,n in enumerate(ref_names)};order=sorted(range(len(names)),key=lambda i:chronological[names[i]])
 return [names[i] for i in order],poses[order],[rows[i] for i in order]

@torch.no_grad()
def render(scene,c2w,coverage=False):
 view=torch.tensor(np.linalg.inv(c2w).T,dtype=torch.float32,device='cuda').contiguous()
 center=torch.tensor(c2w[:3,3],dtype=torch.float32,device='cuda')
 scene.hierarchy.update_cut_for_test(center,scene.render_tau)
 xyz,op,dc,rest,logscale,rot=scene._prepare_render_params(False,1)
 # Full calibrated pinhole projection, including pixel-center convention.
 znear=.01;zfar=10000.;P=torch.zeros(4,4,device='cuda')
 P[0,0]=2*K[0,0]/w;P[1,1]=2*K[1,1]/h
 P[0,2]=(2*K[0,2]-(w-1))/w;P[1,2]=(2*K[1,2]-(h-1))/h
 P[2,2]=zfar/(zfar-znear);P[2,3]=-zfar*znear/(zfar-znear);P[3,2]=1
 settings=GaussianRasterizationSettings(image_height=h,image_width=w,tanfovx=w/(2*K[0,0]),tanfovy=h/(2*K[1,1]),bg=torch.zeros(3,device='cuda'),scale_modifier=1.,projmatrix=P.T.contiguous(),sh_degree=scene.active_sh_degree,campos=center,prefiltered=False,debug=False)
 raster=GaussianRasterizer(settings)
 im,idepth,_,_=raster(xyz,torch.zeros_like(xyz),torch.sigmoid(op),dc,rest,torch.exp(logscale),F.normalize(rot,dim=-1),view)
 alpha=None
 if coverage:
  alpha_dc=torch.full_like(dc,.5/.28209479177387814)
  alpha_im,_,_,_=raster(xyz,torch.zeros_like(xyz),torch.sigmoid(op),alpha_dc,torch.zeros_like(rest),torch.exp(logscale),F.normalize(rot,dim=-1),view)
  alpha=alpha_im[0].clamp(0,1)
 return im.clamp(0,1),idepth,alpha

from validate_model import validate_model
failures=[]
folders=[case/'native']
for folder in folders:
 out=case/'evaluation'/folder.name;out.mkdir(parents=True,exist_ok=True)
 result={}
 try:
  integrity=validate_model(folder)
  start=time.perf_counter();metadata=json.loads((folder/'metadata.json').read_text());names,est,rows=camera_array(metadata)
  train=[i for i,r in enumerate(rows) if not r['info']['is_test'] and names[i] in ref_by]
  assert len(train)>=3
  target=np.array([ref_by[names[i]] for i in train]);s,rotation,translation,singular=umeyama(est[train,:3,3],target[:,:3,3])
  aligned=align_poses(est,s,rotation,translation);truth=np.array([ref_by[n] for n in names])
  ate=np.linalg.norm(aligned[:,:3,3]-truth[:,:3,3],axis=1)
  re=angle_degrees(np.swapaxes(truth[:,:3,:3],1,2)@aligned[:,:3,:3])
  shared=[i for i,n in enumerate(names) if n in manifest['sparse_names']]
  result={'dataset':cli.dataset,'setting':cli.setting,'checkpoint':folder.name,'status':'completed','input_count':(json.loads((case/'status.json').read_text())['input_count'] if cli.smoke else len(manifest['original_names'] if cli.setting=='full' else manifest['sparse_names'])),'registered_count':len(names),'train_alignment_count':len(train),'test_count':len(manifest['test_names']),'ate':stats(ate),'rotation_degrees':stats(re),'registered_sparse_subset_ate':stats(ate[shared]) if shared else None,'registered_sparse_subset_count':len(shared),'scale':s,'alignment_rotation':rotation.tolist(),'alignment_translation':translation.tolist(),'alignment_singular_values':singular.tolist(),'units':refmeta['units'],'test_pose_refinement':False,'test_exposure_fit':False,'geometry_metric':'rendered opacity coverage proxy; no ground-truth geometry supplied'}
  result['ate_train_registered']=stats(ate[train])
  test_ids=[i for i,r in enumerate(rows) if r['info']['is_test']]
  result['ate_test_registered']=stats(ate[test_ids]) if test_ids else None
  result['model_parameter_integrity']=integrity
  result['pose_metric_scope']='Native registered cameras only; train/test ATE separated; cross-setting comparison requires actual common names; no supplemental localization'
  result['estimated_focal_pixels']=float(metadata['config']['f']);result['reference_mean_focal_pixels']=float((K[0,0]+K[1,1])/2);result['focal_relative_error']=abs(result['estimated_focal_pixels']/result['reference_mean_focal_pixels']-1)
  with (out/'pose_errors.csv').open('w') as f:
   writer=csv.writer(f);writer.writerow(['name','ate','rotation_degrees','is_test']);writer.writerows((n,float(ate[i]),float(re[i]),rows[i]['info']['is_test']) for i,n in enumerate(names))
  np.savez_compressed(out/'trajectory.npz',names=np.array(names),is_train=np.array([not r['info']['is_test'] for r in rows]),truth=truth,aligned=aligned,reference_all=ref,reference_names=np.array(ref_names))
  scene=SceneModel.from_scene(str(folder),args);assert scene.n_active_gaussians>0
  images=out/'renders';images.mkdir(exist_ok=True);per=[]
  for name in manifest['test_names']:
   pose=ref_by[name].copy();pose[:3,:3]=rotation.T@pose[:3,:3];pose[:3,3]=rotation.T@(pose[:3,3]-translation)/s
   image,idepth,alpha=render(scene,pose,coverage=True)
   gt=torch.tensor(np.array(Image.open(R/'data'/cli.dataset/'evaluation/images'/name).convert('RGB')).copy(),device='cuda').permute(2,0,1).float()/255
   mse=(image-gt).square().mean();psnr=float(-10*torch.log10(mse.clamp_min(1e-12)))
   row={'name':name,'PSNR':psnr,'SSIM':float(fused_ssim(image[None],gt[None],train=False)),'LPIPS':float(metric(image[None],gt[None],normalize=True)),'opacity_coverage_0.5':float((alpha>.5).float().mean()),'opacity_coverage_0.01':float((alpha>.01).float().mean()),'valid_inverse_depth_coverage':float((torch.isfinite(idepth)&(idepth>0)).float().mean())}
   assert all(np.isfinite(v) for k,v in row.items() if k!='name');per.append(row)
   Image.fromarray((image.permute(1,2,0).cpu().numpy()*255).round().astype('uint8')).save(images/name)
   np.savez_compressed(images/(Path(name).stem+'_geometry.npz'),inverse_depth=idepth.cpu().numpy().astype(np.float32),inverse_depth_reference_units=(idepth/s).cpu().numpy().astype(np.float32),alpha=alpha.cpu().numpy().astype(np.float32))
  with (out/'per_view.csv').open('w') as f:
   writer=csv.DictWriter(f,fieldnames=list(per[0]));writer.writeheader();writer.writerows(per)
  for k in per[0]:
   if k!='name':result[k]=float(np.mean([row[k] for row in per]))
  result['evaluation_seconds']=time.perf_counter()-start;result['n_active_gaussians']=scene.n_active_gaussians
  (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
  del scene;torch.cuda.empty_cache()
 except BaseException as e:
  failure={**result,'status':'failed','checkpoint':folder.name,'error':str(e),'traceback':traceback.format_exc()};(out/'metrics.json').write_text(json.dumps(failure,indent=2));failures.append(failure);print(traceback.format_exc(),flush=True)
if failures:raise RuntimeError('Evaluation failure(s): '+str([x['checkpoint'] for x in failures]))
