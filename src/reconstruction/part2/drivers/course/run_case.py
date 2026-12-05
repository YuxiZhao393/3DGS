"""Official native reconstruction only; independent post-run validation, no refinement."""
from reconstruction.common.paths import asset_root, case_root
import argparse,hashlib,json,os,random,sys,threading,time,traceback
from pathlib import Path
import numpy as np
ROOT=case_root()
p=argparse.ArgumentParser();p.add_argument('dataset',choices=['Waymo-405841','DL3DV-2','Re10k-1']);p.add_argument('setting',choices=['full','sparse']);p.add_argument('--case-tag');cli=p.parse_args()
source=ROOT/'data'/cli.dataset/cli.setting
manifest=json.loads((ROOT/'data'/cli.dataset/'manifest.json').read_text())
expected=manifest['original_names'] if cli.setting=='full' else manifest['sparse_names']
assert {x.name for x in source.iterdir()}=={'images'}
assert [x.name for x in sorted((source/'images').glob('*.png'))]==expected
assert not (set(manifest['test_names'])&set(manifest['sparse_names']))
for name in expected:
 assert hashlib.sha256((source/'images'/name).read_bytes()).hexdigest()==manifest['hashes'][name]['prepared_sha256']
case=ROOT/'runs'/cli.dataset/(cli.case_tag or cli.setting);case.mkdir(parents=True,exist_ok=False)
work=case/'work';(work/'models/cache').mkdir(parents=True)
for name in ['poses','submodules']:(work/name).symlink_to(ROOT/'i3dgs'/name,target_is_directory=True)
(work/'models/depth_anything_v2_vits.pth').symlink_to(ROOT/'weights/da2-small/depth_anything_v2_vits.pth')
os.chdir(work)
status={'dataset':cli.dataset,'setting':cli.setting,'status':'running','input_count':len(expected),'slurm_job_id':os.getenv('SLURM_JOB_ID'),'pid':os.getpid(),'official_commit':'cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42','extra_refinement_steps':0,'auxiliary_localization':False,'update_rejection':False,'gt_used_in_reconstruction':False}
def write():
 temp=case/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(case/'status.json')
errors=[]
def thread_exception(info):
 errors.append(''.join(traceback.format_exception(info.exc_type,info.exc_value,info.exc_traceback)));threading.__excepthook__(info)
threading.excepthook=thread_exception
write();start=time.perf_counter()
try:
 import torch
 from args import get_args
 from train import ReconstructionTask
 # Same seeds as the official CLI; no claim of deterministic CUDA execution.
 torch.manual_seed(0);torch.cuda.manual_seed(0);np.random.seed(0);random.seed(0)
 sys.argv=['train.py','-s',str(source),'-m',str(case/'native'),'--viewer_mode','none','--downsampling','1','--da3_model_dir',str(ROOT/'weights/da3-base'),'--test_list',str(ROOT/'data'/cli.dataset/'test_names.txt')]
 args=get_args();assert not args.use_colmap_poses and not args.eval_poses and not args.save_at_finetune_epoch
 assert args.num_iterations==30 and args.max_active_keyframes==250 and args.lr_poses==1e-5
 (case/'arguments.json').write_text(json.dumps(vars(args),indent=2))
 task=ReconstructionTask(args)
 assert all('Rt' not in info and 'focal' not in info for info in task.dataset.infos.values())
 actual_test=sorted(n for n,v in task.dataset.infos.items() if v['is_test'])
 assert actual_test==(manifest['test_names'] if cli.setting=='full' else [])
 t=time.perf_counter();task.initialize_modules();torch.cuda.synchronize();status['module_init_seconds']=time.perf_counter()-t
 loop_start=time.perf_counter()
 def bootstrap_ready():
  torch.cuda.synchronize();status['pose_geometry_initialization_seconds']=time.perf_counter()-loop_start
  status['time_to_bootstrap_including_startup_seconds']=time.perf_counter()-start
 task.part2_bootstrap_ready_callback=bootstrap_ready
 task.run_reconstruction();torch.cuda.synchronize()
 status['native_reconstruction_and_save_seconds']=time.perf_counter()-loop_start
 status['reconstruction_wall_seconds']=time.perf_counter()-start
 status['native_host_dispatch_timers']={k:{'seconds':float(v[0]),'count':int(v[1])} for k,v in getattr(task,'_recon_runtimes',{}).items()}
 if errors:raise RuntimeError('Official worker thread failed: '+errors[0])
 scene=task.scene_model
 if scene is None or len(scene.keyframes)<3 or scene.n_active_gaussians<1:raise RuntimeError('Native pipeline did not produce a usable reconstruction')
 names=[k.info['name'] for k in scene.keyframes];train=[k.info['name'] for k in scene.keyframes if not k.is_test]
 status.update(reconstruction_completed=True,registered_keyframes=len(names),registered_train_keyframes=len(train),registered_test_keyframes=len(names)-len(train),registered_names=names,registered_train_names=train,missing_input_names=sorted(set(expected)-set(names)),gpu=torch.cuda.get_device_name(),peak_gpu_allocated_gb=torch.cuda.max_memory_allocated()/2**30,final_model=str(case/'native'))
 shelf=[{'name':x['info']['name'],'reason':str(x.get('reason','unknown'))} for x in getattr(task,'_recon_shelf_dicts',[])]
 (case/'registration_summary.json').write_text(json.dumps({'input_names':expected,'registered_names':names,'registered_train_names':train,'unregistered_names':status['missing_input_names'],'shelved_with_native_reason':shelf,'note':'Unregistered does not necessarily mean failed pose: official redundant-frame filtering is unchanged. No supplementary pose localization.'},indent=2))
 write()
 for file in ['hierarchy.ply','metadata.json','sparse/0/images.bin','sparse/0/cameras.bin']:
  assert (case/'native'/file).is_file() and (case/'native'/file).stat().st_size>0,file
 from validate_model import validate_model
 from roundtrip_check import check_roundtrip
 t=time.perf_counter();integrity=validate_model(case/'native');check_roundtrip(scene,case/'native')
 status['post_reconstruction_validation_seconds']=time.perf_counter()-t
 status['saved_model_sha256']={rel:hashlib.sha256((case/'native'/rel).read_bytes()).hexdigest() for rel in ['hierarchy.ply','metadata.json','sparse/0/images.bin','sparse/0/cameras.bin']}
 status.update(model_parameters_verified_finite=integrity['passed'],validation_completed=True,status='completed');write()
except BaseException as e:
 status.update(status='failed',error=str(e),traceback=traceback.format_exc(),thread_errors=errors,process_seconds_to_failure=time.perf_counter()-start);write();raise
