"""Official i3dgs incremental reconstruction with image-only full/sparse inputs."""
import argparse
import gc
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import numpy as np
from experiment import ROOT,verify_code,verify_rgb,dump,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('setting',choices=['full','sparse'])
    p.add_argument('--pilot',action='store_true');args_cli=p.parse_args()
    verify_code();m=verify_rgb(args_cli.scene,args_cli.setting)
    source=ROOT/'data'/args_cli.scene/args_cli.setting
    case=(ROOT/'pilots'/('part2_'+args_cli.scene+'_'+args_cli.setting) if args_cli.pilot
          else ROOT/'part2/runs'/args_cli.scene/args_cli.setting)
    case.mkdir(parents=True,exist_ok=False)
    work=case/'work';(work/'models/cache').mkdir(parents=True)
    for name in ['poses','submodules']:(work/name).symlink_to(ROOT/'part2/i3dgs'/name,target_is_directory=True)
    (work/'models/depth_anything_v2_vits.pth').symlink_to(ROOT/'part2/weights/da2-small/depth_anything_v2_vits.pth')
    os.chdir(work)
    status=dict(part='part2',scene=args_cli.scene,setting=args_cli.setting,pilot=args_cli.pilot,state='running',
                job_id=os.getenv('SLURM_JOB_ID'),input_count=len(m['original_names'] if args_cli.setting=='full' else m['sparse_names']),
                reference_poses_used_in_reconstruction=False,full_model_reused=False,
                custom_update_rejection=False,supplementary_localization=False,custom_finetuning_steps=0)
    def save():dump(case/'status.json',status)
    errors=[]
    def exception(info):
        errors.append(''.join(traceback.format_exception(info.exc_type,info.exc_value,info.exc_traceback)))
        threading.__excepthook__(info)
    threading.excepthook=exception
    save();start=time.perf_counter()
    try:
        import torch
        from args import get_args
        from train import ReconstructionTask
        torch.manual_seed(0);torch.cuda.manual_seed(0);np.random.seed(0);random.seed(0)
        sys.argv=['train.py','-s',str(source),'-m',str(case/'native'),'--viewer_mode','none',
                  '--downsampling','1','--da3_model_dir',str(ROOT/'part2/weights/da3-base'),
                  '--test_list',str(ROOT/'data'/args_cli.scene/'test_names.txt')]
        args=get_args()
        assert not args.use_colmap_poses and not args.eval_poses and not args.save_at_finetune_epoch
        assert args.num_iterations==30 and args.max_active_keyframes==250 and args.lr_poses==1e-5
        dump(case/'arguments.json',vars(args))
        task=ReconstructionTask(args)
        assert all('Rt' not in info and 'focal' not in info for info in task.dataset.infos.values())
        tests=sorted(n for n,v in task.dataset.infos.items() if v['is_test'])
        assert tests==(m['test_names'] if args_cli.setting=='full' else [])
        t=time.perf_counter();task.initialize_modules();torch.cuda.synchronize()
        status['module_initialization_seconds']=time.perf_counter()-t
        loop=time.perf_counter()
        def bootstrap_ready():
            torch.cuda.synchronize()
            status['pose_geometry_bootstrap_seconds']=time.perf_counter()-loop
            status['time_to_bootstrap_including_startup_seconds']=time.perf_counter()-start
        task.part2_bootstrap_ready_callback=bootstrap_ready
        task.run_reconstruction();torch.cuda.synchronize()
        status['native_processing_save_internal_evaluation_seconds']=time.perf_counter()-loop
        status['reconstruction_wall_seconds']=time.perf_counter()-start
        if errors:raise RuntimeError('Official worker thread failed: '+errors[0])
        scene=task.scene_model
        if scene is None or len(scene.keyframes)<3 or scene.n_active_gaussians<1:
            raise RuntimeError('Native pipeline did not produce a usable model')
        names=[k.info['name'] for k in scene.keyframes]
        status.update(native_reconstruction_completed=True,native_registered_count=len(names),
            registered_names=names,registered_train_names=[k.info['name'] for k in scene.keyframes if not k.is_test],
            unregistered_names=sorted(set(m['original_names'] if args_cli.setting=='full' else m['sparse_names'])-set(names)),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name())
        from validate_model import validate_model
        from roundtrip_check import check_roundtrip
        t=time.perf_counter();integrity=validate_model(case/'native');check_roundtrip(scene,case/'native')
        status['independent_validation_seconds']=time.perf_counter()-t
        status['parameter_integrity']=integrity
        status['shelved_frames']=[{'name':x['info']['name'],'reason':str(x.get('reason','unknown'))}
                                  for x in getattr(task,'_recon_shelf_dicts',[])]
        status['native_host_dispatch_timers']={k:{'seconds':float(v[0]),'count':int(v[1])}
                                              for k,v in getattr(task,'_recon_runtimes',{}).items()}
        status['saved_model_sha256']={n:sha(case/'native'/n) for n in
                                      ['hierarchy.ply','metadata.json','sparse/0/images.bin','sparse/0/cameras.bin']}
        status['state']='model_completed';save()
        # Release the live reconstruction before starting a separate evaluator process.
        del scene,task;gc.collect();torch.cuda.empty_cache()
        t=time.perf_counter()
        with (case/'evaluation.log').open('w') as log:
            result=subprocess.run([sys.executable,'-u',str(ROOT/'part2/src/evaluate_case.py'),
                args_cli.scene,args_cli.setting,'--case',str(case)],stdout=log,stderr=subprocess.STDOUT)
        status['external_evaluation_wall_seconds']=time.perf_counter()-t
        if result.returncode:raise RuntimeError('Independent evaluation failed; see evaluation.log')
        verify_code();status.update(state='completed',passed=True);save()
    except BaseException as exc:
        status.update(state='failed',passed=False,error=str(exc),traceback=traceback.format_exc(),thread_errors=errors)
        save();raise


if __name__=='__main__':main()
