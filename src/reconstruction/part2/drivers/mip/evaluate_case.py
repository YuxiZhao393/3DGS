"""Evaluate native poses and all common test views after reconstruction is frozen."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import lpips
from fused_ssim import fused_ssim
from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
from scene.scene_model import SceneModel
from args import get_args
from experiment import ROOT,manifest,dump,evaluate_poses,reference_in_model
import sys


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('setting');p.add_argument('--case',type=Path,required=True)
    cli=p.parse_args();case=cli.case;m=manifest(cli.scene)
    os.chdir(case/'work');start=time.perf_counter()
    out=case/'evaluation';out.mkdir()
    metadata=json.loads((case/'native/metadata.json').read_text())
    rows=sorted(metadata['keyframes'],key=lambda k:k['info']['name'])
    names=[k['info']['name'] for k in rows]
    estimated=np.linalg.inv(np.asarray([k['Rt'] for k in rows],float))
    poses,ref,refmeta=evaluate_poses(cli.scene,names,estimated,out)
    sys.argv=['train.py','-s',str(ROOT/'data'/cli.scene/cli.setting),'-m',str(out),'--viewer_mode','none']
    args=get_args();scene=SceneModel.from_scene(str(case/'native'),args)
    metric=lpips.LPIPS(net='vgg').cuda().eval()
    K=np.asarray(refmeta['K']);w,h=m['width'],m['height']
    images=out/'common_reference_renders';images.mkdir()
    records=[]
    for name in m['test_names']:
        c2w=reference_in_model(ref[name],poses['render_sim3'])
        view=torch.tensor(np.linalg.inv(c2w).T,dtype=torch.float32,device='cuda').contiguous()
        center=torch.tensor(c2w[:3,3],dtype=torch.float32,device='cuda')
        scene.hierarchy.update_cut_for_test(center,scene.render_tau)
        xyz,op,dc,rest,scale,rot=scene._prepare_render_params(False,1)
        near,far=.01,10000.
        P=torch.zeros(4,4,device='cuda');P[0,0]=2*K[0,0]/w;P[1,1]=2*K[1,1]/h
        P[0,2]=(2*K[0,2]-(w-1))/w;P[1,2]=(2*K[1,2]-(h-1))/h
        P[2,2]=far/(far-near);P[2,3]=-far*near/(far-near);P[3,2]=1
        settings=GaussianRasterizationSettings(image_height=h,image_width=w,tanfovx=w/(2*K[0,0]),
            tanfovy=h/(2*K[1,1]),bg=torch.zeros(3,device='cuda'),scale_modifier=1.,
            projmatrix=P.T.contiguous(),sh_degree=scene.active_sh_degree,campos=center,prefiltered=False,debug=False)
        raster=GaussianRasterizer(settings)
        image,depth,_,_=raster(xyz,torch.zeros_like(xyz),torch.sigmoid(op),dc,rest,
                               torch.exp(scale),F.normalize(rot,dim=-1),view)
        image=image.clamp(0,1)
        alpha_image,_,_,_=raster(xyz,torch.zeros_like(xyz),torch.sigmoid(op),
            torch.full_like(dc,.5/.28209479177387814),torch.zeros_like(rest),torch.exp(scale),F.normalize(rot,dim=-1),view)
        gt=torch.from_numpy(np.asarray(Image.open(ROOT/'data'/cli.scene/'evaluation/images'/name).convert('RGB')).copy()).permute(2,0,1).cuda().float()/255
        row=dict(name=name,PSNR=float(-10*torch.log10((image-gt).square().mean().clamp_min(1e-12))),
                 SSIM=float(fused_ssim(image[None],gt[None],train=False)),
                 LPIPS=float(metric(image[None],gt[None],normalize=True)),
                 opacity_coverage_0_5=float((alpha_image[0]>.5).float().mean()),
                 valid_inverse_depth_coverage=float((torch.isfinite(depth)&(depth>0)).float().mean()))
        assert all(math.isfinite(v) for k,v in row.items() if k!='name')
        records.append(row)
        Image.fromarray((image.permute(1,2,0).cpu().numpy()*255).round().astype('uint8')).save(images/(Path(name).stem+'.png'))
        # Keep geometry diagnostics at three predeclared views, avoiding large redundant arrays.
        if name in {m['test_names'][0],m['test_names'][len(m['test_names'])//2],m['test_names'][-1]}:
            np.savez_compressed(images/(Path(name).stem+'_geometry.npz'),inverse_depth=depth.cpu().numpy().astype('float32'),alpha=alpha_image[0].cpu().numpy().astype('float32'))
    with (out/'per_view.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    summary={k:float(np.mean([r[k] for r in records])) for k in records[0] if k!='name'}
    dump(out/'metrics.json',dict(passed=True,scene=cli.scene,setting=cli.setting,common_reference=summary,
        views=len(records),pose=poses,evaluation_seconds=time.perf_counter()-start,
        protocol='All fixed reference test views, one non-test-camera Sim(3), no per-test pose/exposure fitting; float RGB metrics',
        geometry_note='Projected opacity/depth support are proxies, not measured surface completeness.',
        native_internal_metrics={k:metadata.get(k) for k in ['PSNR','SSIM','LPIPS','time']},
        native_test_keyframes=sum(k['info']['is_test'] for k in rows)))


if __name__=='__main__':main()
