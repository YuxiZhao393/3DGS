"""Real-reference evidence study on an existing R0 cache; no test RGB/metrics."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ...protocol import read_json,write_json,sha256
from ..brpo_consistency.generation import load_reference_depths
from ..brpo_consistency.geometry import nearest_depth_union,splat_reference_depth,camera_spacing,overlap_confidence
from ...pipeline import save_rgb
from .matcher import FullFrameMatcher
from .correction import correct_and_fuse


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','prepared','cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();cfg=read_json(args.config);prepared=args.prepared
    args.output.mkdir(parents=True,exist_ok=False)
    training=read_json(prepared/'training.json');receipt=read_json(prepared/'cpu_preflight.json')
    cameras={c['name']:c for c in training['cameras']};depths=load_reference_depths(prepared,training)
    source=read_json(args.cache/'pseudo_cache/generated_views.json')['views']
    matcher=FullFrameMatcher(cfg['consistency_fusion'],expected_resources=receipt['matcher_resources'])
    spacing=camera_spacing(training['cameras']);rows=[]
    try:
        for view in source:
            refs=[cameras[n] for n in view['fusion']['reference_names']]
            width,height=training['width'],training['height'];identity=view['id']
            candidates=[]
            for j in (0,1):
                path=args.cache/'pseudo_cache'/(identity+f'_candidate_{j}.png')
                if sha256(path)!=view['fusion']['evidence'][path.name]:
                    raise ValueError('Original cached candidate changed')
                candidates.append(np.asarray(Image.open(path).convert('RGB'),dtype=np.float32)/255)
            real=[np.asarray(Image.open(r['image']).convert('RGB'),dtype=np.float32)/255 for r in refs]
            target=nearest_depth_union([splat_reference_depth(r,depths[r['name']],view,width,height) for r in refs])
            scores,visible=zip(*(overlap_confidence(view,target,r,depths[r['name']],.15,spacing) for r in refs))
            pairs=[]
            for j,r in enumerate(refs):
                q,m=matcher.match(np.round(candidates[j]*255).astype(np.uint8),np.round(real[j]*255).astype(np.uint8),r['name'])
                pairs.append((q,m));np.savez_compressed(args.output/(identity+f'_matches_{j}.npz'),query_xy=q,reference_xy=m)
            for alignment in (False,True):
                options=dict(cfg['brpo_refinement'],alignment=alignment)
                fused,evidence,summary=correct_and_fuse(candidates,pairs,view,refs,[depths[r['name']] for r in refs],target,scores,visible,real,options)
                suffix='aligned' if alignment else 'selective'
                save_rgb(args.output/(identity+'_'+suffix+'.png'),fused)
                rows.append(dict(view=identity,variant=suffix,**summary))
            write_json(args.output/'study.json',dict(status='running',dataset=training['dataset'],test_rgb_opened=False,views=rows))
    finally:
        matcher.close()
    write_json(args.output/'study.json',dict(status='completed',dataset=training['dataset'],test_rgb_opened=False,
        interpretation='Reference correspondence validation and photometric checks only; not independent reconstruction quality.',views=rows))


if __name__=='__main__':
    main()
