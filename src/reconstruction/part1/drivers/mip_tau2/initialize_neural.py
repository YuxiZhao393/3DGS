"""Official pretrained prediction/export policies; only binary-format adaptation."""
import argparse
import ast
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from experiment import ROOT, CV, manifest, dump
from foundation_geometry import write_colmap


def official_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene'); p.add_argument('method', choices=['vggt','vggt-omega'])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    m = manifest(args.scene)
    names = m['original_names']
    paths = [str(ROOT/'data'/args.scene/'full/images'/n) for n in names]
    width, height = m['width'], m['height']
    seed = 42
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    vendor = CV/'vendor'/args.method
    sys.path.insert(0, str(vendor))
    begin = time.perf_counter()
    load_begin = time.perf_counter()
    if args.method == 'vggt':
        torch.backends.cudnn.enabled=True
        torch.backends.cudnn.benchmark=True
        torch.backends.cudnn.deterministic=False
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images_square
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.helper import randomly_limit_trues
        checkpoint = CV/'checkpoints/vggt/model.pt'
        model = VGGT()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model = model.cuda().eval()
        images, original_coords = load_and_preprocess_images_square(paths, 1024)
        images = images.cuda()
        run = official_function(vendor/'demo_colmap.py', 'run_VGGT',
            dict(torch=torch,F=F,pose_encoding_to_extri_intri=pose_encoding_to_extri_intri))
        torch.cuda.synchronize(); load_seconds=time.perf_counter()-load_begin
        torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        # Execute the unchanged official no-BA camera/depth forward function.
        with torch.inference_mode():
            extrinsics, intrinsics, depth, conf = run(model, images, torch.bfloat16, 518)
        torch.cuda.synchronize(); inference_seconds=time.perf_counter()-start
        points = unproject_depth_map_to_point_map(depth, extrinsics, intrinsics)
        colors = (F.interpolate(images, size=(518,518), mode='bilinear', align_corners=False)
                  .cpu().numpy()*255).astype(np.uint8).transpose(0,2,3,1)
        mask = randomly_limit_trues(conf >= 2.0, 100000)
        points, colors = points[mask], colors[mask]
        # Matches official rename_colmap_recons_and_rescale_camera: recenter PP.
        intrinsics = intrinsics.copy()
        intrinsics[:,:2,:] *= max(width,height)/518
        intrinsics[:,0,2] = width/2
        intrinsics[:,1,2] = height/2
        policy = dict(forward='unchanged official demo_colmap.run_VGGT', use_ba=False,
                      preprocessing='official square 1024 followed by bilinear 518',
                      confidence='absolute depth_conf >= 2.0; threshold ablation against official default 5',
                      points='official global random cap 100000; seed 42',
                      camera_export='official original-size rescale and centered principal point')
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        # Use unchanged numerical helpers without loading unused GLB/GUI dependencies.
        depth_edge=official_function(vendor/'visual_util.py','depth_edge',dict(np=np))
        limit_points=official_function(vendor/'visual_util.py','_limit_points',dict(np=np))
        checkpoint = CV/'checkpoints/vggt-omega/vggt_omega_1b_416_reproduce.pt'
        model = VGGTOmega()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        model = model.cuda().eval()
        assert .5 <= height/width <= 2, 'Crop-aware export would be required'
        images = load_and_preprocess_images(paths,image_resolution=416).cuda()
        torch.cuda.synchronize(); load_seconds=time.perf_counter()-load_begin
        torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        # The model internally uses official autocast; no external precision override.
        with torch.inference_mode():
            predictions = model(images)
            extrinsics, intrinsics = encoding_to_camera(predictions['pose_enc'], images.shape[-2:])
        torch.cuda.synchronize(); inference_seconds=time.perf_counter()-start
        extrinsics=extrinsics[0].float().cpu().numpy();intrinsics=intrinsics[0].float().cpu().numpy()
        depth=predictions['depth'][0].float().cpu().numpy()
        conf=predictions['depth_conf'][0].float().cpu().numpy().copy()
        unproject=official_function(vendor/'demo_gradio.py','unproject_depth_map_to_point_map',dict(np=np))
        points=unproject(depth,extrinsics,intrinsics)
        colors=(images.float().cpu().numpy().transpose(0,2,3,1)*255).clip(0,255).astype(np.uint8)
        conf[depth_edge(depth[...,0],rtol=.03)]=0
        points=points.reshape(-1,3);colors=colors.reshape(-1,3);conf=conf.reshape(-1)
        mask=np.isfinite(points).all(axis=1)&np.isfinite(conf)
        threshold=np.percentile(conf[mask],20.0)
        mask &= (conf >= threshold)&(conf > 1e-5)
        points,colors=limit_points(points[mask],colors[mask],300000)
        intrinsics=intrinsics.copy()
        intrinsics[:,0,:] *= width/images.shape[-1]
        intrinsics[:,1,:] *= height/images.shape[-2]
        policy=dict(forward='official VGGTOmega default forward and encoding_to_camera',
                    checkpoint='official 416 Reproduction benchmark checkpoint',
                    preprocessing='official balanced resize 416; no aspect crop',use_ba=False,
                    confidence='official visual_util defaults: global percentile 20, depth-edge rtol .03',
                    points='official _limit_points deterministic cap 300000',
                    adapter='Omega has no official standard-3DGS training recipe; export cameras/depth to COLMAP binary only')
    peak=torch.cuda.max_memory_allocated()
    for r in extrinsics[:,:3,:3]:
        assert np.isfinite(r).all() and np.allclose(r.T@r,np.eye(3),atol=2e-4) and np.linalg.det(r)>0
    assert np.isfinite(intrinsics).all() and len(points)>0 and np.isfinite(points).all()
    write_colmap(args.output/'sparse/0',names,[(width,height)]*len(names),extrinsics,intrinsics,points,colors)
    np.savez_compressed(args.output/'predicted_cameras.npz',names=np.asarray(names),extrinsics=extrinsics,intrinsics=intrinsics)
    dump(args.output/'initializer_metadata.json',dict(scene=args.scene,method=args.method,
        input_frames=len(names),registered_frames=len(names),point_count=len(points),policy=policy,
        checkpoint=str(checkpoint),model_load_preprocess_seconds=load_seconds,
        prediction_including_transfer_seconds=inference_seconds,total_worker_seconds=time.perf_counter()-begin,
        peak_gpu_allocated_bytes=peak,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda,reference_poses_used=False))


if __name__=='__main__':
    main()
