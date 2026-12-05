"""Dual GeoQuery generation, branch verification, bounded correction, late fusion."""
import gc
import time

import numpy as np
from PIL import Image
import torch

from ...engine import seed_all
from ...pipeline import save_rgb
from ...protocol import read_json,write_json,sha256
from ...supervision import encode_alpha,alpha_coverage
from ...views import select_official_views
from ..brpo_consistency.generation import load_reference_depths,save_confidence_visuals
from ..brpo_consistency.geometry import select_references,splat_reference_depth,nearest_depth_union,camera_spacing,overlap_confidence
from .matcher import FullFrameMatcher
from .correction import correct_and_fuse


def generate(scene,manifest,cfg,prepared,output,round_index,checkpoint,view_plan=None,previous_views=None,
             *,options,matcher_options,matcher_resources):
    from ...enhance import GeoQueryRestorer
    output.mkdir(exist_ok=False)
    width,height=manifest['width'],manifest['height'];cameras=manifest['cameras']
    depths=load_reference_depths(prepared,manifest);spacing=camera_spacing(cameras)
    selected,selection=select_official_views(cameras,view_plan,round_index,previous_views,cfg['official_shift_distance'])
    source_hash=sha256(checkpoint)
    for view in selected:
        rgb,depth,alpha=scene.render_numpy(view,width,height)
        save_rgb(output/(view['id']+'_before.png'),rgb)
        geometry=output/(view['id']+'_geometry.npz');np.savez_compressed(geometry,depth=depth,alpha=alpha)
        alpha_image=output/(view['id']+'_alpha.png');Image.fromarray(encode_alpha(alpha)).save(alpha_image)
        view.update(alpha_coverage(alpha),alpha_image=str(alpha_image),alpha_sha256=sha256(alpha_image),
            geometry=str(geometry),geometry_sha256=sha256(geometry),alpha_source_sha256=source_hash)
    write_json(output/'selected_views.json',dict(round=round_index,source_checkpoint=str(checkpoint),source_sha256=source_hash,
        views=selected,selection=selection,test_cameras_used=True,test_rgb_used=False))
    started=time.monotonic();restorer=GeoQueryRestorer();initialization_seconds=time.monotonic()-started
    real_rgb={row['name']:np.asarray(Image.open(row['image']).convert('RGB')) for row in cameras}
    pending=[]
    for index,view in enumerate(selected):
        refs,selection_meta=select_references(view,cameras,depths,width,height)
        before=Image.open(output/(view['id']+'_before.png')).convert('RGB')
        forwards=[]
        for branch,ref in enumerate(refs):
            seed_all(cfg['seed']+10000*round_index+index)
            fixed,seconds=restorer.restore(before,Image.fromarray(real_rgb[ref['name']]),depths[ref['name']],view['K'],ref['c2w'],view['c2w'])
            fixed.save(output/(view['id']+f'_candidate_{branch}.png'))
            Image.fromarray(real_rgb[ref['name']]).save(output/(view['id']+('_reference.png' if branch==0 else '_reference_1.png')))
            np.save(output/(view['id']+f'_reference_depth_{branch}.npy'),depths[ref['name']])
            forwards.append(float(seconds))
        pending.append((view,refs,selection_meta,forwards))
    del restorer
    gc.collect();torch.cuda.empty_cache()
    started=time.monotonic();matcher=FullFrameMatcher(matcher_options,expected_resources=matcher_resources)
    matcher_initialization_seconds=time.monotonic()-started
    generated=[]
    try:
        for view,refs,selection_meta,forwards in pending:
            identity=view['id']
            candidates=[np.asarray(Image.open(output/(identity+f'_candidate_{j}.png')).convert('RGB'),dtype=np.float32)/255 for j in (0,1)]
            independent=nearest_depth_union([splat_reference_depth(r,depths[r['name']],view,width,height) for r in refs])
            scores,visibility=zip(*(overlap_confidence(view,independent,r,depths[r['name']],matcher_options['depth_tolerance'],
                spacing*matcher_options['translation_tau_spacing']) for r in refs))
            matches=[];pair_metadata=[]
            for branch,ref in enumerate(refs):
                query,real=matcher.match(np.round(candidates[branch]*255).astype(np.uint8),real_rgb[ref['name']],ref['name'])
                matches.append((query,real));pair_metadata.append(matcher.last_metadata)
                np.savez_compressed(output/(identity+f'_matches_{branch}.npz'),query_xy=query,reference_xy=real)
            fused,evidence,summary=correct_and_fuse(candidates,matches,view,refs,[depths[r['name']] for r in refs],
                independent,scores,visibility,[real_rgb[r['name']]/255 for r in refs],options)
            path=output/(identity+'_restored.png');save_rgb(path,fused)
            np.savez_compressed(output/(identity+'_refinement_evidence.npz'),**evidence)
            confidence=.5*(evidence['support_primary'].astype(np.float32)+evidence['support_secondary'].astype(np.float32))
            np.save(output/(identity+'_confidence.npy'),confidence)
            save_confidence_visuals(output,identity,fused,confidence)
            evidence_files=[output/(identity+suffix) for suffix in ('_before.png','_candidate_0.png','_candidate_1.png',
                '_reference.png','_reference_1.png','_reference_depth_0.npy','_reference_depth_1.npy','_matches_0.npz',
                '_matches_1.npz','_refinement_evidence.npz','_confidence.npy','_restored.png')]
            generated.append(dict(**view,image=str(path),sha256=sha256(path),forward_seconds=sum(forwards),reference_depth='external',
                generator='BRPO-inspired primary-preserving dual-reference refinement; standard full-image loss',
                refinement=dict(options=options,matcher_options=matcher_options,reference_names=[r['name'] for r in refs],
                    reference_selection=selection_meta,pair_metadata=pair_metadata,summary=summary,
                    evidence_sha256={p.name:sha256(p) for p in evidence_files}),
                confidence_mean=float(confidence.mean()),confidence_coverage=float((confidence>0).mean()),
                confidence_scope='branch correction/fusion evidence only; never a reconstruction loss mask'))
            write_json(output/'generated_views.json',dict(round=round_index,initialization_seconds=initialization_seconds,views=generated))
    finally:
        matcher.close()
    return generated,dict(initialization_seconds=initialization_seconds,matcher_initialization_seconds=matcher_initialization_seconds,
        generated_views=len(generated),diffusion_calls=2*len(generated),forward_seconds=sum(r['forward_seconds'] for r in generated),
        accepted_warps=sum(b['accepted'] for r in generated for b in r['refinement']['summary']['branches']),
        mean_secondary_weight=float(np.mean([r['refinement']['summary']['secondary_mean_weight'] for r in generated])))
