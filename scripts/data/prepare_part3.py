#!/usr/bin/env python3
"""Bind existing real sparse inputs/depths and exact R0 to a new config on CPU."""
import argparse,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['geoquery','brpo-aligned','agentic'],required=True)
    for name in ['config','source-prepared','r0-from-run','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--paths',type=Path,default=ROOT/'configs/paths.local.json')
    p.add_argument('--model-cpu-receipt',type=Path)
    a=p.parse_args()
    os.environ.update(CV_PART3_PROJECT_ROOT=str(ROOT),CV_PART3_SOURCE_ROOT=str(ROOT),RECON_PATHS=str(a.paths.resolve()))
    from reconstruction.part3.protocol import (read_json,write_json,load_config,sha256,clear_proxies,
        verify_vendor,verify_training_package,validate_r0_reuse)
    from reconstruction.part3.weights import verify_weights
    from reconstruction.part3.view_targets import validate_target_plan
    clear_proxies();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cfg=load_config(a.config);base=dict(cfg)
    if a.method=='brpo-aligned':
        options=base.pop('brpo_refinement');matcher=base.pop('consistency_fusion')
        from reconstruction.part3.extensions.brpo_refined.correction import DEFAULTS
        if set(options)!=set(DEFAULTS) or options['version']!=1:raise ValueError('Unexpected refinement options')
    elif a.method=='agentic':
        options=base.pop('agentic')
        from reconstruction.part3.extensions.agentic.autonomous_contract import validate_options
        validate_options(options)
        if not a.model_cpu_receipt:p.error('Agentic requires --model-cpu-receipt from verify_model_cpu.py')
        resources=read_json(a.model_cpu_receipt)
        if not resources.get('passed') or resources.get('metadata_only') is not False or resources.get('model')!='Qwen/Qwen3.5-27B':
            raise ValueError('Actual CPU model adaptation receipt required; metadata-only is insufficient')
    else:
        if {'agentic','brpo_refinement','consistency_fusion'} & set(cfg):raise ValueError('Ordinary GeoQuery needs an ordinary config')
    if a.output.exists():raise FileExistsError('Existing prepared inputs are preserved: '+str(a.output))
    source=a.source_prepared.resolve()
    verify_training_package(source)
    a.output.mkdir(parents=True,exist_ok=False)
    for name in ['training.json','initial_splats.npz','provenance.json','view_targets.json']:
        shutil.copyfile(source/name,a.output/name)
    shutil.copytree(source/'reference_depths',a.output/'reference_depths')
    training=verify_training_package(a.output)
    if training['dataset']!=cfg['dataset']:raise ValueError('Config/input dataset differs')
    plan=validate_target_plan(read_json(a.output/'view_targets.json'),training,sha256(a.output/'training.json'))
    reuse=validate_r0_reuse(base,a.output,a.r0_from_run)
    depths=read_json(a.output/'reference_depths/provenance.json')
    if depths['training_sha256']!=sha256(a.output/'training.json'):raise ValueError('Depth binding changed')
    for row in training['cameras']:
        file=a.output/'reference_depths'/(Path(row['name']).stem+'.npy')
        if sha256(file)!=depths['images'][row['name']]['sha256']:raise ValueError('Reference depth changed')
    receipt=dict(passed=True,dataset=cfg['dataset'],execution='CPU before GPU allocation',
        vendor=verify_vendor(),weights=verify_weights(),config_sha256=sha256(a.config),
        training_sha256=sha256(a.output/'training.json'),training_cameras=len(training['cameras']),
        target_plan_sha256=sha256(a.output/'view_targets.json'),target_camera_count=len(plan['targets']),
        known_target_camera_poses_used=True,test_rgb_used_for_training=False,r0_reuse=reuse,
        independent_reference_depths_reused=str(source/'reference_depths'),gpu_startup_tests=False)
    if a.method=='brpo-aligned':
        from reconstruction.part3.extensions.brpo_consistency.mast3r import verify_resources
        receipt.update(brpo_refinement=options,consistency_fusion=matcher,matcher_resources=verify_resources())
    elif a.method=='agentic':
        from reconstruction.part3.extensions.agentic.cli_v4 import source_identity
        from reconstruction.part3.extensions.cover_planning.pool import digest
        from reconstruction.part3.extensions.cover_planning.upstream import verify_source
        receipt.update(agentic=options,base_config_sha256=digest(base),agentic_source_sha256=source_identity(),
            agent_model=resources,cover_source=verify_source())
    write_json(a.output/'cpu_preflight.json',receipt)
    print('CPU prepared:',a.output,'; no CUDA inference executed')
if __name__=='__main__':main()
