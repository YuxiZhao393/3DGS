"""Fresh initializer -> official standard 3DGS -> independent evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import traceback
from experiment import ROOT, HOME, CV, verify_rgb, verify_code, dump, clean_env


def main():
    p=argparse.ArgumentParser()
    p.add_argument('scene');p.add_argument('method',choices=['colmap','vggt','vggt-omega'])
    p.add_argument('--pilot',action='store_true');p.add_argument('--initialization-only',action='store_true')
    args=p.parse_args()
    verify_code();m=verify_rgb(args.scene)
    case=(ROOT/'pilots'/('part1_'+args.scene+'_'+args.method) if args.pilot
          else ROOT/'part1/runs'/args.scene/args.method)
    case.mkdir(parents=True,exist_ok=False)
    scene=case/'scene';scene.mkdir()
    (scene/'images').symlink_to(ROOT/'data'/args.scene/'full/images',target_is_directory=True)
    shutil.copyfile(ROOT/'data'/args.scene/'test_names.txt',scene/'test_names.txt')
    status=dict(part='part1',scene=args.scene,method=args.method,pilot=args.pilot,
                state='initializing',job_id=os.getenv('SLURM_JOB_ID'),previous_scene_results_used=False,
                reference_poses_used_in_reconstruction=False,stages={},commands=[])
    env=clean_env()
    def save():dump(case/'status.json',status)
    def run(name,command,environment=env,cwd=None):
        status['state']=name;status['commands'].append(command);save()
        start=time.perf_counter()
        with (case/(name+'.log')).open('w') as log:
            result=subprocess.run(command,env=environment,cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
        status['stages'][name]=time.perf_counter()-start;save()
        if result.returncode:raise RuntimeError(name+' failed, see '+str(case/(name+'.log')))
    save()
    try:
        start=time.perf_counter()
        if args.method=='colmap':
            prefix=HOME/'.conda/envs/colmap-part1'
            colmap=str(prefix/'bin/colmap')
            ce=env.copy();ce['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+ce.get('LD_LIBRARY_PATH','')
            ce['PATH']=str(prefix/'bin')+':'+ce['PATH']
            eh=subprocess.check_output([colmap,'feature_extractor','-h'],env=ce,stderr=subprocess.STDOUT,text=True)
            mh=subprocess.check_output([colmap,'exhaustive_matcher','-h'],env=ce,stderr=subprocess.STDOUT,text=True)
            extraction='FeatureExtraction' if 'FeatureExtraction.use_gpu' in eh else 'SiftExtraction'
            matching='FeatureMatching' if 'FeatureMatching.use_gpu' in mh else 'SiftMatching'
            db=case/'database.db';models=case/'models';models.mkdir()
            run('features',[colmap,'feature_extractor','--database_path',str(db),'--image_path',str(scene/'images'),
                '--ImageReader.single_camera','1','--ImageReader.camera_model','PINHOLE',
                '--'+extraction+'.use_gpu','1','--'+extraction+'.gpu_index','0',
                '--'+extraction+'.num_threads','8'],ce)
            run('matching',[colmap,'exhaustive_matcher','--database_path',str(db),
                '--'+matching+'.use_gpu','1','--'+matching+'.gpu_index','0'],ce)
            run('mapping',[colmap,'mapper','--database_path',str(db),'--image_path',str(scene/'images'),
                '--output_path',str(models),'--Mapper.num_threads','8','--Mapper.random_seed','0'],ce)
            def count(path):
                with path.open('rb') as stream:return struct.unpack('<Q',stream.read(8))[0]
            candidates=[(count(f),f.parent) for f in models.glob('*/images.bin')]
            if not candidates:raise RuntimeError('Native COLMAP returned no reconstruction')
            registered,chosen=max(candidates,key=lambda row:row[0])
            if registered<8:raise RuntimeError('Native COLMAP registered fewer than eight cameras')
            sparse=scene/'sparse/0';sparse.mkdir(parents=True)
            for name in ['cameras.bin','images.bin','points3D.bin']:shutil.copyfile(chosen/name,sparse/name)
            from normalize_export import normalize_colmap_names
            identity=normalize_colmap_names(sparse,m['original_names'])
            dump(scene/'initializer_metadata.json',dict(method='colmap',input_frames=len(m['original_names']),
                registered_frames=registered,point_count=count(sparse/'points3D.bin'),
                policy='Native SIFT, exhaustive matching and incremental mapper defaults; estimated shared PINHOLE; no reference intrinsics or poses',
                geometry_threshold_overrides=False,identity_adapter=identity,
                image_note='Released MipNeRF360 RGB is already undistorted; no redundant image undistortion'))
        else:
            run('foundation',[str(CV/'envs'/args.method/'bin/python'),'-u',str(ROOT/'part1/src/initialize_neural.py'),
                args.scene,args.method,'--output',str(scene)])
        status['initialization_wall_seconds']=time.perf_counter()-start
        status['initializer']=json.loads((scene/'initializer_metadata.json').read_text())
        # Reference is first accessed here, after the initializer has terminated.
        from experiment import read_estimated,evaluate_poses
        names,poses=read_estimated(scene/'sparse/0/images.bin')
        evaluate_poses(args.scene,names,poses,case)
        if args.initialization_only:
            status.update(state='completed',passed=True,initialization_only=True);save();return
        steps=300 if args.pilot else 30000
        tests=[300] if args.pilot else list(range(1000,30001,1000))
        saves=[300] if args.pilot else [7000,30000]
        output=case/'model'
        run('training',[str(HOME/'.conda/envs/gs-part1/bin/python'),'-u','train.py',
            '-s',str(scene),'-m',str(output),'--eval','-r','1','--data_device','cpu','--disable_viewer',
            '--iterations',str(steps),'--test_iterations',*[str(i) for i in tests],
            '--save_iterations',*[str(i) for i in saves]],cwd=ROOT/'part1/gs')
        status['final_iteration']=steps
        run('evaluation',[str(HOME/'.conda/envs/gs-part1/bin/python'),'-u',
            str(ROOT/'part1/src/evaluate_case.py'),args.scene,args.method,'--case',str(case),
            '--iterations',*[str(i) for i in saves]],cwd=ROOT/'part1/gs')
        verify_code()
        status.update(state='completed',passed=True);save()
    except BaseException as exc:
        status.update(state='failed',passed=False,error=str(exc),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()
