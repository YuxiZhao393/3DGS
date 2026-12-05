"""VGGT depth confidence >=2; retain 1024->518, global sampling and RGB-region mask."""
from reconstruction.common.paths import asset_root, case_root
from pathlib import Path
import sys
import numpy as np
import torch.nn.functional as F

CV=asset_root()
sys.path.insert(0,str(CV/'vendor/vggt'))
from vggt.utils.helper import randomly_limit_trues

def resize_for_model(images):
    return F.interpolate(images,size=(518,518),mode='bilinear',align_corners=False)

def select_global_masks(depth,confidence,inverse_resize,width,height,max_points,seed=42):
    assert depth.shape==confidence.shape and depth.ndim==3
    h,w=depth.shape[-2:]
    yy,xx=np.mgrid[:h,:w]
    ox=inverse_resize[0,0]*xx+inverse_resize[0,2]
    oy=inverse_resize[1,1]*yy+inverse_resize[1,2]
    mask=(np.isfinite(depth)&(depth>0)&np.isfinite(confidence)&(confidence>=2.)
          &(ox[None]>=0)&(ox[None]<width)&(oy[None]>=0)&(oy[None]<height))
    state=np.random.get_state()
    try:
        np.random.seed(seed)
        return randomly_limit_trues(mask,max_points)
    finally:
        np.random.set_state(state)
