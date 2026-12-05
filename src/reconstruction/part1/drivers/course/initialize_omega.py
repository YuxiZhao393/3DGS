"""Fresh course RGB -> official Omega forward -> MipNeRF360-equivalent export policy."""
import argparse,json,sys,time,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import CV,dump,sha
from foundation_geometry import write_colmap
from omega_policy import export_points

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset');parser.add_argument('method',choices=['vggt-omega'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output
    assert not (out/'sparse').exists() and not (out/'initialization_done.json').exists()
    prep=json.loads((out/'preprocessing.json').read_text())
    paths=sorted((out/'images').glob('*.png'));names=[p.name for p in paths]
    assert len(paths)==prep['input_frames']
    sizes=[]
    for p in paths:
        with Image.open(p) as im:sizes.append(im.size)
    assert len(set(sizes))==1
    width,height=sizes[0];assert .5<=height/width<=2
    np.random.seed(42);random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    sys.path.insert(0,str(CV/'vendor/vggt-omega'))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    begin=time.perf_counter();checkpoint=CV/'checkpoints/vggt-omega/vggt_omega_1b_416_reproduce.pt'
    model=VGGTOmega()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    images=load_and_preprocess_images([str(p) for p in paths],image_resolution=416).cuda()
    torch.cuda.synchronize();load_seconds=time.perf_counter()-begin
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    # Same as the MipNeRF360 adapter: rely on Omega's own internal precision policy.
    with torch.inference_mode():
        predictions=model(images)
        extrinsics,intrinsics=encoding_to_camera(predictions['pose_enc'],images.shape[-2:])
    torch.cuda.synchronize();inference_seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    extrinsics=extrinsics[0].float().cpu().numpy();intrinsics=intrinsics[0].float().cpu().numpy()
    depth=predictions['depth'][0].float().cpu().numpy()
    confidence=predictions['depth_conf'][0].float().cpu().numpy()
    rgb=images.float().cpu().numpy()
    start=time.perf_counter()
    points,colors,diag=export_points(depth,confidence,extrinsics,intrinsics,rgb)
    for r in extrinsics[:,:3,:3]:
        assert np.isfinite(r).all() and np.allclose(r.T@r,np.eye(3),atol=2e-4) and np.linalg.det(r)>0
    intrinsics=intrinsics.copy()
    intrinsics[:,0,:]*=width/images.shape[-1];intrinsics[:,1,:]*=height/images.shape[-2]
    write_colmap(out/'sparse/0',names,sizes,extrinsics,intrinsics,points,colors)
    np.savez_compressed(out/'predicted_cameras.npz',names=np.asarray(names),extrinsics=extrinsics,intrinsics=intrinsics)
    dump(out/'prediction_diagnostics.json',diag)
    dump(out/'input_sha256.json',{p.name:sha(p) for p in paths})
    meta=dict(dataset=args.dataset,method=args.method,input_frames=len(paths),registered_frames=len(paths),
        point_count=len(points),reference_poses_used=False,bundle_adjustment=False,intrinsics='predicted',
        confidence_filter='global percentile 20 after depth-edge confidence zeroing',
        depth_edge_filter=True,depth_edge_rtol=.03,initial_point_cap=300000,
        point_sampling='official _limit_points deterministic np.linspace cap 300000',
        preprocessing='official balanced resize 416; no aspect crop',
        precision='official model internal autocast; no external precision override',
        checkpoint=str(checkpoint),model_load_and_preprocess_seconds=load_seconds,
        inference_seconds=inference_seconds,geometry_export_seconds=time.perf_counter()-start,
        total_initialization_seconds=time.perf_counter()-begin,peak_gpu_allocated_bytes=peak,
        gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,export_diagnostics=diag,
        protocol='Matches MipNeRF360 Omega forward, colors, edge filter, percentile and point limiting; course RGB/train/test/45k GS unchanged',
        note='Official visualization export policy adapted to standard 3DGS; not an official Omega end-to-end GS recipe')
    dump(out/'initialization_done.json',meta);print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':main()
