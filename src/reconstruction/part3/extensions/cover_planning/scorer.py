"""Nerfstudio-compatible facades backed by the current project's Gaussian scene."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch

from ...protocol import gsplat_intrinsics
from .upstream import core,selectors


class Camera:
    def __init__(self,row,width,height):
        self.row=row;self.width=torch.tensor([width]);self.height=torch.tensor([height])
        pose=torch.tensor(row['c2w'],dtype=torch.float32)[:3].clone()
        # Project stores OpenCV c2w; official get_viewmat consumes OpenGL c2w.
        pose[:,:3]*=torch.tensor([1.,-1.,-1.])
        self.camera_to_worlds=pose[None]
        self.K=torch.tensor(gsplat_intrinsics(row['K']),dtype=torch.float32)[None]

    def to(self,device):
        self.camera_to_worlds=self.camera_to_worlds.to(device);self.K=self.K.to(device)
        self.width=self.width.to(device);self.height=self.height.to(device)
        return self

    def rescale_output_resolution(self,factor):
        if factor!=1:
            raise ValueError('This adapter keeps official full-resolution scoring; no implicit camera resizing')

    def get_intrinsics_matrices(self):return self.K


class Cameras:
    def __init__(self,rows,width,height):self.rows=rows;self.width=width;self.height=height
    def __getitem__(self,index):
        if not isinstance(index,slice) or index.stop-index.start!=1:
            raise ValueError('Official selector must request individual camera slices')
        return Camera(self.rows[index.start],self.width,self.height)


class Model:
    def __init__(self,scene,options):
        self.scene=scene;self.options=options;self.device=scene.splats['means'].device
        self.means=scene.splats['means'].detach();self.quats=scene.splats['quats'].detach();self.scales=scene.splats['scales'].detach()
        self.view_metric='coverage';self.training=False;self.calls=[];self.last_valid_pixels=None
        self._official=core()
        self.bin_dirs=self._official['fibonacci_sphere'](n_bins=128,device=self.device)
        self.view_attributes=torch.zeros((len(self.means),128),device=self.device)
        self.gauss_params={'view_attributes':self.view_attributes}

    def eval(self):self.training=False;return self
    def train(self):self.training=True;return self
    def _get_downscale_factor(self):return 1

    def reset_view_attributes(self):return self._official['reset_view_attributes'](self)
    def update_view_attributes(self,cameras,reset_view_attributes=True):
        return self._official['update_view_attributes'](self,cameras,reset_view_attributes=reset_view_attributes)

    @torch.no_grad()
    def get_outputs(self,camera):
        camera=camera.to(self.device);errors=[]
        def attributes(**kwargs):
            try:
                return self._official['compute_coverage_metric'](view_attributes=self.view_attributes,
                    bin_dirs=self.bin_dirs,**kwargs).reshape(-1)
            except Exception as exc:
                errors.append(exc);raise
        splats=self.scene.splats
        degree=int(round(np.sqrt(splats['shN'].shape[1]+1)-1))
        render,alpha,_=self._official['rasterization_with_view_attributes'](
            means=self.means,quats=self.quats,scales=self.scales.exp(),
            opacities=splats['opacities'].detach().sigmoid().reshape(-1),
            colors=torch.cat([splats['sh0'].detach(),splats['shN'].detach()],dim=1),
            viewmats=self._official['get_viewmat'](camera.camera_to_worlds),Ks=camera.K,
            width=int(camera.width.item()),height=int(camera.height.item()),
            render_view_attributes_fn=attributes,packed=False,near_plane=.01,far_plane=1e10,
            render_mode='RGB+ED',sh_degree=degree,sparse_grad=False,absgrad=False,rasterize_mode='classic',camera_model='pinhole')
        if errors:
            raise RuntimeError('Official rasterizer suppressed a coverage callback error') from errors[0]
        field=render[...,3:4]
        self.last_valid_pixels=int((alpha>0).sum().item())
        if not torch.isfinite(field).all() or not torch.isfinite(alpha).all():
            raise FloatingPointError('Nonfinite COVER field/opacity')
        return dict(view_metric=field,accumulation=alpha)

    @torch.no_grad()
    def view_metric_score_for_camera(self,camera,intrinsics_scale=1.):
        score=self._official['view_metric_score_for_camera'](self,camera,intrinsics_scale)
        # Upstream's valid-pixel average is undefined for a completely empty view.
        # Exclude that view rather than silently choosing it or falling back to random.
        if self.last_valid_pixels==0:
            score=torch.tensor(float('inf'),device=self.device)
        elif not torch.isfinite(score):
            raise FloatingPointError('Nonfinite COVER score for a nonempty view')
        self.calls.append(dict(candidate_id=camera.row['candidate_id'],
            score=float(score) if torch.isfinite(score) else None,valid_pixels=self.last_valid_pixels))
        return score


def rank(scene,history,candidates,width,height,options,round_index,fixed_indices):
    import random
    from .upstream import selectors
    model=Model(scene,options);rows=history+candidates
    datamanager=SimpleNamespace(train_dataset=SimpleNamespace(cameras=Cameras(rows,width,height)))
    active=list(range(len(history)));remaining=list(range(len(history),len(rows)))
    context=dict(model=model,datamanager=datamanager)
    definitions=selectors(Model,random.Random(options['random_seed']+round_index))
    if options['mode']=='cover':
        selector=definitions['VanillaViewSelector'](view_metric='coverage',use_kdtree_filter=False,intrinsics_scale=1.)
        chosen=selector.select_views(active,remaining,len(fixed_indices),**context)
    else:
        # The same official scores establish the common nonempty candidate pool.
        model.update_view_attributes([datamanager.train_dataset.cameras[i:i+1] for i in active])
        for i in remaining:model.view_metric_score_for_camera(datamanager.train_dataset.cameras[i:i+1])
        valid=[i for i,record in zip(remaining,model.calls) if record['score'] is not None]
        if options['mode']=='random':
            selector=definitions['RandomViewSelector'](use_kdtree_filter=False)
            chosen=selector.select_views(active,valid,len(fixed_indices),**context)
        elif options['mode']=='fixed':chosen=[i+len(history) for i in fixed_indices]
        else:raise ValueError('Unknown planner mode')
    indices=[i-len(history) for i in chosen]
    scores={row['candidate_id']:row for row in model.calls}
    if len(indices)!=len(fixed_indices) or any(scores[candidates[i]['candidate_id']]['score'] is None for i in indices):
        raise RuntimeError('Not enough nonempty cameras for the fixed generation budget')
    diagnostics=dict(gaussians=len(model.means),direction_bins=128,history_cameras=len(history),
        observed_direction_cells=int((model.view_attributes>0).sum().item()),scores=model.calls)
    return indices,diagnostics


def indices_from_scores(candidates, records, options, round_index, fixed_indices):
    """Audit the documented scores using the unchanged official selector classes."""
    import random
    if [r['candidate_id'] for r in records] != [c['candidate_id'] for c in candidates]:
        raise ValueError('Incomplete or reordered candidate scores')
    scores = []
    for row in records:
        score = row['score']
        if (score is None) != (row['valid_pixels'] == 0):
            raise ValueError('Empty-view score/valid-pixel evidence disagrees')
        if score is not None and (not np.isfinite(score) or not 0 <= score <= 1.00001):
            raise ValueError('Invalid coverage score')
        scores.append(float('inf') if score is None else score)
    class StoredModel:
        device='cpu'
        def update_view_attributes(self,cameras):pass
        def view_metric_score_for_camera(self,camera,intrinsics_scale=1.):
            return torch.tensor(scores[camera.row['candidate_index']], dtype=torch.float64)
    definitions = selectors(StoredModel, random.Random(options['random_seed']+round_index))
    count = len(fixed_indices)
    if options['mode'] == 'cover':
        manager = SimpleNamespace(train_dataset=SimpleNamespace(cameras=Cameras(candidates,1,1)))
        indices = definitions['VanillaViewSelector'](view_metric='coverage', use_kdtree_filter=False,
            intrinsics_scale=1.).select_views([],list(range(len(candidates))),count,model=StoredModel(),datamanager=manager)
    elif options['mode'] == 'random':
        valid = [i for i,s in enumerate(scores) if np.isfinite(s)]
        indices = definitions['RandomViewSelector'](use_kdtree_filter=False).select_views([],valid,count)
    else:
        indices = fixed_indices
    if len(indices) != count or any(not np.isfinite(scores[i]) for i in indices):
        raise ValueError('Insufficient valid candidates')
    return indices
