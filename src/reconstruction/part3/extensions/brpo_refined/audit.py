"""Recompute the observation correction before independent test evaluation."""
from pathlib import Path

import numpy as np
from PIL import Image

from ...protocol import read_json,sha256,write_json
from ..brpo_consistency.geometry import splat_reference_depth,nearest_depth_union,camera_spacing,overlap_confidence
from .correction import correct_and_fuse


def audit(run):
    run=Path(run);training=read_json(run/'training_manifest.json');cfg=read_json(run/'config.json')
    identity=read_json(run/'refinement_config.json');options=identity['options'];matcher_options=identity['matcher_options']
    cameras={row['name']:row for row in training['cameras']};spacing=camera_spacing(training['cameras'])
    prepared=Path(read_json(run/'provenance.json')['prepared'])
    if identity['full_image_standard_L1_SSIM'] is not True or identity['test_rgb_used'] is not False:
        raise ValueError('Invalid refined supervision identity')
    summary=[]
    for index in range(1,cfg['rounds']+1):
        folder=run/f'round_{index}';rows=read_json(folder/'generated_views.json')['views']
        accepted=0
        for row in rows:
            record=row['refinement'];name=row['id']
            if record['options']!=options or record['matcher_options']!=matcher_options:
                raise ValueError('Refinement changed between views/rounds')
            for filename,digest in record['evidence_sha256'].items():
                if Path(filename).name!=filename or sha256(folder/filename)!=digest:
                    raise ValueError('Refinement evidence changed: '+filename)
            references=[cameras[n] for n in record['reference_names']]
            if len(references)!=2 or record['reference_names'][0]!=row['reference_name'] or len(set(record['reference_names']))!=2:
                raise ValueError('References must be distinct, primary preserved, and real training images')
            depths=[np.load(folder/(name+f'_reference_depth_{j}.npy')) for j in (0,1)]
            real=[np.asarray(Image.open(r['image']).convert('RGB'),dtype=np.float32)/255 for r in references]
            for j,r in enumerate(references):
                original=np.load(prepared/'reference_depths'/(Path(r['name']).stem+'.npy'))
                if not np.array_equal(depths[j],original):
                    raise ValueError('Original real-reference depth changed')
                suffix='_reference.png' if j==0 else '_reference_1.png'
                saved=np.asarray(Image.open(folder/(name+suffix)).convert('RGB'),dtype=np.float32)/255
                if not np.array_equal(real[j],saved):
                    raise ValueError('Real RGB reference changed')
            target=nearest_depth_union([splat_reference_depth(r,d,row,training['width'],training['height']) for r,d in zip(references,depths)])
            scores,visible=zip(*(overlap_confidence(row,target,r,d,matcher_options['depth_tolerance'],
                spacing*matcher_options['translation_tau_spacing']) for r,d in zip(references,depths)))
            candidates=[np.asarray(Image.open(folder/(name+f'_candidate_{j}.png')).convert('RGB'),dtype=np.float32)/255 for j in (0,1)]
            matches=[]
            for j in (0,1):
                with np.load(folder/(name+f'_matches_{j}.npz')) as m:
                    matches.append((m['query_xy'].copy(),m['reference_xy'].copy()))
                metadata=record['pair_metadata'][j]
                if metadata['retained_matches']!=len(matches[-1][0]) or metadata['square_ok'] is not True:
                    raise ValueError('Wrong full-frame MASt3R identity/count')
            fused,evidence,stats=correct_and_fuse(candidates,matches,row,references,depths,target,scores,visible,real,options)
            saved=np.asarray(Image.open(row['image']).convert('RGB'),dtype=np.float32)/255
            if not np.allclose(saved,fused,rtol=0,atol=.51/255):
                raise ValueError('Supervision RGB differs from documented correction')
            with np.load(folder/(name+'_refinement_evidence.npz')) as data:
                for key,value in evidence.items():
                    if not np.allclose(data[key],value,rtol=0,atol=1e-6):
                        raise ValueError('Refinement field changed: '+key)
            if stats!=record['summary']:
                raise ValueError('Incorrect correction summary')
            accepted+=sum(branch['accepted'] for branch in stats['branches'])
        summary.append(dict(round=index,views=len(rows),accepted_warps=accepted))
    result=dict(passed=True,rounds=summary,real_reference_depths_unchanged=True,loss='standard full-image L1/SSIM',test_rgb_used=False)
    write_json(run/'refinement_audit.json',result)
    return result
