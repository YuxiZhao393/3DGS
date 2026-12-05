"""Separate opt-in six-round driver; existing frozen BRPO remains unchanged."""
import argparse
import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

from ...protocol import ROOT,read_json,write_json,sha256,clear_proxies
from ... import pipeline
from .correction import DEFAULTS
from .generation import generate


def run(config,prepared,output,r0):
    cfg=read_json(config);options=cfg.pop('brpo_refinement');matcher_options=cfg.pop('consistency_fusion')
    if set(options)!=set(DEFAULTS) or options['version']!=1:
        raise ValueError('Explicit refined BRPO configuration required')
    receipt=read_json(Path(prepared)/'cpu_preflight.json')
    if receipt.get('brpo_refinement')!=options or receipt['config_sha256']!=sha256(config):
        raise ValueError('CPU-prepared refinement options/config changed')
    if cfg['pseudo_supervision']!='whole_image':
        raise ValueError('Refinement requires standard whole-image supervision')
    def wrapper(*args,**kwargs):
        folder=Path(output)
        identity=folder/'refinement_config.json'
        if not identity.exists():
            write_json(identity,dict(options=options,matcher_options=matcher_options,
                full_image_standard_L1_SSIM=True,test_rgb_used=False,source_config_sha256=sha256(config),
                source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in Path(__file__).parent.glob('*.py')},
                description='BRPO-inspired branch validation and bounded 2D observation correction; not full Video-to-World reproduction'))
        return generate(*args,**kwargs,options=options,matcher_options=matcher_options,matcher_resources=receipt['matcher_resources'])
    with patch.object(pipeline,'generate',wrapper):
        return pipeline.run(cfg,prepared,output,r0)


def main():
    import os
    clear_proxies();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run')
    for name in ('config','prepared','output','r0-from-run'):
        r.add_argument('--'+name,type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    if args.command=='run':
        run(args.config,args.prepared,args.output,args.r0_from_run)
    else:
        from .audit import audit
        audit(args.run)
        from ...evaluate import evaluate
        evaluate(args.run)


if __name__=='__main__':
    main()
