"""Frozen grouped COVER ablations, sharing the original training/evaluation."""
import argparse
from pathlib import Path
from unittest.mock import patch

from ... import pipeline
from ...protocol import ROOT,load_config,read_json,write_json,sha256,clear_proxies
from ..cover_planning.pool import digest
from ..cover_planning.upstream import verify_source
from .policy import validate_options
from .generation import generate


def source_identity():
    folder=Path(__file__).parent
    return {str(p.relative_to(ROOT)):sha256(p) for d in (folder,folder.parent/'cover_planning') for p in d.glob('*.py')}


def run(config,prepared,output,r0):
    cfg=load_config(config);options=cfg.pop('cover_grouped');validate_options(options)
    receipt=read_json(Path(prepared)/'cpu_preflight.json');upstream=verify_source();source=source_identity()
    if (receipt.get('cover_grouped')!=options or receipt['config_sha256']!=sha256(config)
        or receipt.get('base_config_sha256')!=digest(cfg)):
        raise ValueError('Prepared grouped options/config changed')
    if receipt.get('cover_grouped_source_sha256')!=source or receipt.get('cover_upstream')!=upstream:
        raise ValueError('Grouped implementation/source changed after preparation')
    if cfg['pseudo_supervision']!='whole_image' or 'consistency_fusion' in cfg:
        raise ValueError('Single-reference full-image baseline required')
    original=pipeline.generate
    def wrapper(*args,**kwargs):
        identity=Path(output)/'planning_config.json'
        if not identity.exists():
            write_json(identity,dict(options=options,upstream=upstream,source_sha256=source,
                config_sha256=sha256(config),base_config_sha256=digest(cfg),test_rgb_used=False,
                protocol='Official COVER score with project one-per-target constraint and explicit history ablation'))
        return generate(original,*args,**kwargs,options=options)
    with patch.object(pipeline,'generate',wrapper):return pipeline.run(cfg,prepared,output,r0)


def main():
    clear_proxies()
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run')
    for name in ('config','prepared','output','r0-from-run'):r.add_argument('--'+name,type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('--run',type=Path,required=True);e.add_argument('--replay-scores',action='store_true')
    args=p.parse_args()
    if args.command=='run':run(args.config,args.prepared,args.output,args.r0_from_run)
    else:
        from .audit import evaluate
        evaluate(args.run,replay_scores=args.replay_scores)

if __name__=='__main__':main()
