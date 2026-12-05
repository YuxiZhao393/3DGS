"""Native-camera scores plus a separate common-reference-camera rendering table."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from argparse import Namespace
from experiment import ROOT,manifest,dump,reference,reference_in_model
from scene import Scene,GaussianModel
from scene.cameras import MiniCam
from gaussian_renderer import render
from utils.loss_utils import ssim
from utils.graphics_utils import getProjectionMatrix
from lpipsPyTorch import lpips
from plyfile import PlyData
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SEPARATE=True
except ImportError:
    SEPARATE=False


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('method')
    p.add_argument('--case',type=Path,required=True);p.add_argument('--iterations',type=int,nargs='+',required=True)
    args=p.parse_args();case=args.case;m=manifest(args.scene)
    metrics=[];start=time.perf_counter()
    pose=json.loads((case/'pose_metrics.json').read_text())
    refnames,refposes,refmeta=reference(args.scene);ref=dict(zip(refnames,refposes));K=np.asarray(refmeta['K'])
    width,height=m['width'],m['height']
    config=Namespace(sh_degree=3,model_path=str(case/'model'),source_path=str(case/'scene'),images='images',
        depths='',resolution=1,white_background=False,train_test_exp=False,data_device='cpu',eval=True)
    pipe=Namespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    background=torch.zeros(3,device='cuda')
    def score(image,gt):
        image=image.clamp(0,1)
        values=dict(PSNR=float(-10*torch.log10((image-gt).square().mean().clamp_min(1e-12))),
                    SSIM=float(ssim(image,gt)),LPIPS=float(lpips(image[None]*2-1,gt[None]*2-1,net_type='vgg')))
        assert all(math.isfinite(v) for v in values.values())
        return values
    def save_image(image,path):
        a=(image.clamp(0,1).permute(1,2,0).cpu().numpy()*255).round().astype('uint8')
        Image.fromarray(a).save(path)
    for iteration in args.iterations:
        model=GaussianModel(3)
        native=Scene(config,model,load_iteration=iteration,shuffle=False)
        ply=case/'model/point_cloud'/('iteration_'+str(iteration))/'point_cloud.ply'
        vertices=PlyData.read(ply,mmap='r')['vertex']
        assert len(vertices)>0
        for name in vertices.data.dtype.names:
            if vertices[name].dtype.kind=='f':assert np.isfinite(vertices[name]).all(),name
        activated=np.exp(np.stack([vertices['scale_'+str(i)] for i in range(3)],axis=1))
        assert np.isfinite(activated).all() and (activated>0).all()
        quaternions=np.stack([vertices['rot_'+str(i)] for i in range(4)],axis=1)
        assert (np.linalg.norm(quaternions.astype(float),axis=1)>1e-10).all()
        rows=[];out=case/'evaluation'/('iteration_'+str(iteration));out.mkdir(parents=True)
        native_dir=out/'native_camera_renders';native_dir.mkdir()
        for camera in native.getTestCameras():
            image=render(camera,model,pipe,background,separate_sh=SEPARATE)['render'].clamp(0,1)
            gt=camera.original_image.cuda()
            row=dict(name=camera.image_name,protocol='native_estimated_test_camera',**score(image,gt));rows.append(row)
            save_image(image,native_dir/(camera.image_name+'.png'))
        assert rows, 'No native test cameras'
        native_summary={k:float(np.mean([r[k] for r in rows])) for k in ['PSNR','SSIM','LPIPS']}
        native_summary['views']=len(rows)
        with (out/'native_per_view.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        common_rows=[];images=out/'common_reference_renders';images.mkdir()
        znear,zfar=.01,100.
        fovx=2*math.atan(width/(2*K[0,0]));fovy=2*math.atan(height/(2*K[1,1]))
        projection=getProjectionMatrix(znear,zfar,fovx,fovy).T.cuda()
        projection[2,0]=(2*K[0,2]-(width-1))/width
        projection[2,1]=(2*K[1,2]-(height-1))/height
        # Released reference PINHOLE cameras are centered; assert the assumption.
        assert abs(K[0,2]-width/2)<1e-4 and abs(K[1,2]-height/2)<1e-4
        for name in m['test_names']:
            c2w=reference_in_model(ref[name],pose['render_sim3'])
            view=torch.tensor(np.linalg.inv(c2w).T,device='cuda',dtype=torch.float32)
            camera=MiniCam(width,height,fovy,fovx,znear,zfar,view,view@projection)
            image=render(camera,model,pipe,background,separate_sh=SEPARATE)['render'].clamp(0,1)
            gt=torch.from_numpy(np.asarray(Image.open(ROOT/'data'/args.scene/'evaluation/images'/name).convert('RGB')).copy()).permute(2,0,1).cuda().float()/255
            common_rows.append(dict(name=name,protocol='common_reference_train_only_sim3',**score(image,gt)))
            save_image(image,images/(Path(name).stem+'.png'))
        with (out/'common_per_view.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(common_rows[0]));writer.writeheader();writer.writerows(common_rows)
        common_summary={k:float(np.mean([r[k] for r in common_rows])) for k in ['PSNR','SSIM','LPIPS']}
        common_summary['views']=len(common_rows)
        row=dict(iteration=iteration,native=native_summary,common_reference=common_summary,
                 gaussians=len(vertices),saved_parameters_finite=True,
                 LPIPS_input='RGB [0,1] mapped to [-1,1] before LPIPS-v0.1 VGG',
                 scoring='Float RGB before PNG quantization; no per-test pose or exposure fitting')
        metrics.append(row);dump(out/'metrics.json',row)
        del native,model;torch.cuda.empty_cache()
    dump(case/'evaluation/metrics.json',dict(passed=True,scene=args.scene,method=args.method,checkpoints=metrics,
         evaluation_wall_seconds=time.perf_counter()-start))


if __name__=='__main__':main()
