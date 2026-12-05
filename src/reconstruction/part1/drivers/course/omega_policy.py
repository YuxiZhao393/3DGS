"""Omega's existing MipNeRF360 policy, using frozen official numerical helpers."""
import ast
from pathlib import Path
from reconstruction.common.paths import PROJECT
import numpy as np

VENDOR=PROJECT/'third_party/vggt_omega'

def official_function(path,name):
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    scope={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope[name]

depth_edge=official_function(VENDOR/'visual_util.py','depth_edge')
limit_points=official_function(VENDOR/'visual_util.py','_limit_points')
unproject=official_function(VENDOR/'demo_gradio.py','unproject_depth_map_to_point_map')

def export_points(depth,confidence,extrinsics,intrinsics,images,max_points=300000):
    points=unproject(depth,extrinsics,intrinsics)
    colors=(images.transpose(0,2,3,1)*255).clip(0,255).astype(np.uint8)
    conf=confidence.copy()
    edges=depth_edge(depth[...,0],rtol=.03)
    conf[edges]=0
    points=points.reshape(-1,3);colors=colors.reshape(-1,3);conf=conf.reshape(-1)
    mask=np.isfinite(points).all(axis=1)&np.isfinite(conf)
    if not mask.any():raise ValueError('No finite Omega geometry/confidence')
    threshold=float(np.percentile(conf[mask],20.0))
    mask &= (conf>=threshold)&(conf>1e-5)
    before=mask.reshape(confidence.shape).sum(axis=(1,2))
    xyz,rgb=limit_points(points[mask],colors[mask],max_points)
    if not len(xyz):raise ValueError('Omega export produced no points; no dummy point inserted')
    diagnostics=dict(global_percentile=20.0,numeric_threshold=threshold,depth_edge_filter=True,
        depth_edge_rtol=.03,edge_pixels=int(edges.sum()),candidate_points=int(mask.sum()),
        frame_candidates=before.tolist(),point_count=len(xyz),point_cap=max_points,
        sampling='official deterministic np.linspace over flattened retained points',
        order='zero edge confidence, finite mask, global percentile, confidence >1e-5, cap')
    return xyz,rgb,diagnostics
