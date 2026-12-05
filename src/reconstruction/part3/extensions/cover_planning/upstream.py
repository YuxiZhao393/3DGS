"""Load unchanged selected definitions from the pinned official NBV-Gym source.

AST extraction avoids importing/installing Nerfstudio or changing the project
environment. Function/class bodies remain byte-for-byte upstream source nodes.
The complete upstream files and their license are retained under vendor/.
"""
import ast
from abc import ABC,abstractmethod
from functools import lru_cache,partial
import math
import random
from typing import Dict,List,Literal,Optional,Tuple,Union

import numpy as np
import torch
from scipy.spatial import KDTree

from ...protocol import ROOT,read_json,sha256

COMMIT='6e5e5ef48a59f369a821802842504668eac23325'
VENDOR=ROOT/'third_party/cover_nbv_gym'


def verify_source():
    manifest=read_json(VENDOR/'UPSTREAM.json')
    if manifest['commit']!=COMMIT:
        raise ValueError('Unexpected COVER source commit')
    for name,digest in manifest['files_sha256'].items():
        if sha256(VENDOR/name)!=digest:
            raise ValueError('Official COVER source changed: '+name)
    return manifest


def definitions(filename,names,owner=None):
    path=VENDOR/filename;tree=ast.parse(path.read_text())
    nodes=tree.body if owner is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==owner).body
    selected=[n for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in selected}!=set(names):
        raise ValueError('Missing expected official definitions: '+filename)
    return compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec')


@lru_cache(maxsize=1)
def core():
    from gsplat.cuda import _wrapper as cuda
    from gsplat import distributed as distributed
    from gsplat import utils as utils
    from gsplat.cuda._torch_impl import _fully_fused_projection
    namespace=dict(torch=torch,Tensor=torch.Tensor,math=math,np=np,Optional=Optional,Literal=Literal,
        List=List,Dict=Dict,Tuple=Tuple,Union=Union,partial=partial,
        _fully_fused_projection=_fully_fused_projection)
    for module in (cuda,distributed,utils):
        namespace.update({name:getattr(module,name) for name in dir(module) if not name.startswith('__')})
    exec(definitions('nbv_gym/util/coverage.py',('fibonacci_sphere','dir_to_bin','compute_coverage_metric',
        'update_view_coverage_for_frustum','compute_coverage_per_gaussian')),namespace)
    exec(definitions('nbv_gym/util/nerfstudio.py',('get_viewmat',)),namespace)
    exec(definitions('nbv_gym/util/more_rendering.py',('rasterization_with_view_attributes',)),namespace)
    # The three original model methods are attached to a project camera/model facade.
    namespace['Cameras']=object
    exec(definitions('nbv_gym/model.py',('reset_view_attributes','update_view_attributes','view_metric_score_for_camera'),owner='NBVSplatModel'),namespace)
    return namespace


def selectors(model_type,rng=None):
    namespace=dict(torch=torch,np=np,random=rng or random,ABC=ABC,abstractmethod=abstractmethod,
        List=List,Optional=Optional,Literal=Literal,KDTree=KDTree,
        NBVSplatModel=model_type,FisherSplatModel=type('UnusedFisherModel',(),{}))
    exec(definitions('nbv_gym/view_selector.py',('BaseViewSelector','RandomViewSelector','VanillaViewSelector')),namespace)
    return namespace
