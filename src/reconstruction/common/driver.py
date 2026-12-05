"""Execute preserved scientific adapters with explicitly injected resource paths."""
import argparse,importlib,json,os,shutil,struct,sys
from pathlib import Path
from .paths import PROJECT,asset_root,case_root,read,get,clean_env
from .execution import write

def modules(folder,common=None):
    sys.path[:0]=[str(folder)]+([str(common)] if common else [])
    if common:
        module=importlib.import_module('experiment')
        module.ROOT=case_root();module.CV=asset_root();module.HOME=asset_root().parent
    return lambda name:importlib.import_module(name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,choices=['course_prepare','course_neural','course_colmap','mip_neural','mip_export_colmap','mip_evaluate','course_pose','course_p2_run','course_p2_evaluate','mip_p2_run','mip_p1_run'])
    p.add_argument('--dataset',required=True);p.add_argument('--method',default='vggt');p.add_argument('--setting',default='sparse')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--paths',type=Path,required=True);p.add_argument('--iterations',nargs='*',default=['7000','30000'])
    p.add_argument('--initialization-only',action='store_true')
    a=p.parse_args();paths=read(a.paths);part1=PROJECT/'src/reconstruction/part1/drivers';part2=PROJECT/'src/reconstruction/part2/drivers'
    if a.task=='course_prepare':
        load=modules(part1/'course');m=load('prepare_raw');m.ROOT=asset_root();m.prepare(a.dataset,a.output)
    elif a.task=='course_neural':
        load=modules(part1/'course');common=load('common');common.CV=asset_root()
        m=load('initialize_fresh' if a.method=='vggt' else 'initialize_omega');m.ROOT=asset_root();m.CV=asset_root()
        sys.argv=[m.__file__,a.dataset,a.method,'--output',str(a.output)];m.main()
    elif a.task=='course_colmap':
        folder=part1/('waymo_initializer' if a.dataset=='Waymo-405841' else 'course_initializer')
        load=modules(folder);prep=load('prepare_raw');prep.ROOT=asset_root();m=load('benchmark')
        m.ROOT=asset_root();m.EXP=case_root();m.SRC=folder
        m.COLMAP=get(paths,'colmap.executable');m.COLMAP_ENV=Path(m.COLMAP).parent.parent
        sys.argv=[m.__file__,a.dataset,'colmap'];m.main()
        from .execution import link
        link(case_root()/'runs'/a.dataset/'colmap/scene',a.output/'scene')
    elif a.task=='mip_p1_run':
        current=a.method=='vggt';folder=part1/('mip_tau2' if current else 'mip');common=part1/('mip_tau2_common' if current else 'mip_common')
        load=modules(folder,common);m=load('run_case');sys.argv=[m.__file__,a.dataset,a.method]+(['--initialization-only'] if a.initialization_only else []);m.main()
    elif a.task in ('mip_neural','mip_evaluate'):
        current=a.method=='vggt';folder=part1/('mip_tau2' if current else 'mip');common=part1/('mip_tau2_common' if current else 'mip_common')
        load=modules(folder,common);m=load('initialize_neural' if a.task=='mip_neural' else 'evaluate_case')
        sys.argv=[m.__file__,a.dataset,a.method,'--output',str(a.output)] if a.task=='mip_neural' else [m.__file__,a.dataset,a.method,'--case',str(a.output),'--iterations']+a.iterations
        m.main()
    elif a.task=='mip_export_colmap':
        load=modules(part1/'mip',part1/'mip_common')
        candidates=[]
        for f in (a.output/'colmap_models').glob('*/images.bin'):
            with f.open('rb') as stream:count=struct.unpack('<Q',stream.read(8))[0]
            candidates.append((count,f.parent))
        if not candidates:raise RuntimeError('COLMAP produced no reconstruction')
        count,source=max(candidates,key=lambda item:item[0]);dest=a.output/'scene/sparse/0';dest.mkdir(parents=True,exist_ok=False)
        for name in ('cameras.bin','images.bin','points3D.bin'):shutil.copyfile(source/name,dest/name)
        manifest=read(case_root()/'data'/a.dataset/'manifest.json')
        identity=load('normalize_export').normalize_colmap_names(dest,manifest['original_names'])
        write(a.output/'scene/initializer_metadata.json',{'method':'colmap','registered_frames':count,'identity_adapter':identity,'reference_K_supplied':False})
    elif a.task=='course_pose':
        import numpy as np
        load=modules(part1/'course');m=load('pose_math');m.ROOT=asset_root();m.CV=asset_root()
        names,truth,info=m.reference(a.dataset)
        estimate=m.predicted(a.output/'scene/sparse/0/images.bin',names);metrics,aligned,errors=m.evaluate(truth,estimate)
        write(a.output/'pose_metrics.json',{'metrics':metrics,'reference':info,'registered_frames':len(names)})
        np.savez_compressed(a.output/'trajectories.npz',names=np.asarray(names),reference=truth,estimate=estimate,aligned=aligned,**errors)
    elif a.task in ('course_p2_run','course_p2_evaluate'):
        import runpy
        folder=part2/'course';sys.path.insert(0,str(folder));filename=folder/('run_case.py' if a.task=='course_p2_run' else 'evaluate_case.py')
        sys.argv=[str(filename),a.dataset,a.setting];runpy.run_path(str(filename),run_name='__main__')
    else:
        load=modules(part2/'mip',part2/'mip_common');m=load('run_case');sys.argv=[m.__file__,a.dataset,a.setting];m.main()

if __name__=='__main__':main()
