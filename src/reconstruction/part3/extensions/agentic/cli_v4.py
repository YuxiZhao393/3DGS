"""Opt-in six-round Agentic view selection, with frozen baseline optimization."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from ... import pipeline
from ...protocol import ROOT,read_json,write_json,sha256,load_config,clear_proxies
from ..cover_planning.pool import digest
from .autonomous_contract import validate_options
from .generation_v4 import generate,finalize_feedback

def source_identity():
    source=Path(os.environ.get('CV_PART3_SOURCE_ROOT',ROOT))
    files=list((Path(__file__).parent).glob('*.py'))+[source/'scripts/part3/agent/model_server.py']
    return {str(p.relative_to(ROOT)):sha256(p) for p in files}

def run(config,prepared,output,r0):
    cfg=load_config(config);options=cfg.pop('agentic');validate_options(options)
    receipt=read_json(Path(prepared)/'cpu_preflight.json');identity=source_identity()
    if receipt.get('agentic')!=options or receipt['config_sha256']!=sha256(config) or receipt.get('base_config_sha256')!=digest(cfg):
        raise ValueError('Agentic CPU-prepared config changed')
    if receipt['agentic_source_sha256']!=identity:raise ValueError('Agentic source changed since CPU preparation')
    if cfg['pseudo_supervision']!='whole_image' or 'consistency_fusion' in cfg:raise ValueError('Single-reference baseline required')
    original=pipeline.generate
    def wrapper(*args,**kwargs):
        marker=Path(output)/'agentic_config.json'
        if not marker.exists():write_json(marker,dict(options=options,source_sha256=identity,
            model_resources=receipt['agent_model'],test_rgb_used=False,baseline_loss_unchanged=True,
            description='Autonomous Qwen3.5-27B BF16 non-thinking tool planning with grammar-constrained JSON and physical camera identity constraints; agent-owned proposals and final selection'))
        return generate(original,*args,**kwargs,options=options,resources=receipt['agent_model'])
    with patch.object(pipeline,'generate',wrapper):result=pipeline.run(cfg,prepared,output,r0)
    finalize_feedback(output)
    return result

def main():
    clear_proxies();parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('run')
    for name in ('config','prepared','output','r0-from-run'):p.add_argument('--'+name,type=Path,required=True)
    p=sub.add_parser('evaluate');p.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='run':run(args.config,args.prepared,args.output,args.r0_from_run)
    else:
        from .audit_v4 import audit
        expected=audit(args.run)
        from ... import artifacts
        from ...evaluate import evaluate
        def selection(cameras,plan,index,previous_views=None,distance=.5):return expected[index],dict(policy='agentic_pool')
        with patch.object(artifacts,'select_official_views',selection):evaluate(args.run)

if __name__=='__main__':main()
