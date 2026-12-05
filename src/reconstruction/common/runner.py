"""Portable binding of retained experiment drivers; importing this module needs no CUDA."""
import argparse,json,os,sys
from pathlib import Path
from .paths import PROJECT,read,load_paths,get,clean_env
from .execution import write,assets_layout,run_commands
from .context import prepare_context

def main(part):
    p=argparse.ArgumentParser(description='Run retained '+part+' scientific implementation with explicit local resources')
    p.add_argument('--config',type=Path,required=True);p.add_argument('--paths',type=Path,default=PROJECT/'configs/paths.local.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--backend',type=Path)
    p.add_argument('--initialization-only',action='store_true');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();cfg=read(a.config)
    if cfg.get('part')!=part:raise ValueError('Choose a per-case config for '+part)
    if part=='part2' and a.initialization_only:p.error('--initialization-only is a Part1 option')
    out=a.output.resolve();profile=cfg['backend'];backend=(a.backend or PROJECT/'runtime/backends'/profile).resolve()
    # A dry run remains useful without data/weights/local environment paths.
    if a.dry_run:
        print(json.dumps(dict(part=part,case=cfg,output=str(out),backend=str(backend),paths=str(a.paths),
            initialization_only=a.initialization_only,gpu_startup_tests=False,
            note='Plan only; no source, dataset, weight, or GPU validation implied'),indent=2));return
    paths=load_paths(a.paths)
    if out.exists():raise FileExistsError('Use a new output directory; existing results are preserved: '+str(out))
    receipt=read(backend/'RECON_BACKEND.json')
    if receipt['profile']!=profile or receipt['part']!=part:raise ValueError('Backend profile does not match this case')
    out.mkdir(parents=True,exist_ok=False)
    ds=cfg['dataset'];cohort=cfg['cohort'];method=cfg.get('method','');setting=cfg.get('setting','sparse')
    env_names=({'vggt'} if cohort=='course' and part=='part1' else set()) | ({'omega'} if method=='vggt-omega' else set()) | ({'vggt'} if method=='vggt' else set()) | ({'gs'} if part=='part1' else set()) | ({'colmap'} if method=='colmap' else set())
    assets=assets_layout(paths,out,need_raw=cohort=='course',need_neural=method,env_names=env_names)
    context=prepare_context(paths,out,part,cohort,ds,backend,profile)
    common=PROJECT/'src/reconstruction'/part/'drivers'/('mip_tau2_common' if profile=='mip_neural' else 'mip_common')
    env=clean_env(dict(RECON_CASE_ROOT=context,RECON_ASSET_ROOT=assets,RECON_PATHS=a.paths.resolve(),
        PYTHONPATH=os.pathsep.join([str(PROJECT/'src'),str(backend),str(common)])))
    # Explicit opt-in library directories are per run, never written into shared environments.
    for name in ('gs','vggt','omega','i3dgs'):
        if name in paths.get('library_dirs',{}):
            env['RECON_LIB_'+name.upper()]=os.pathsep.join(paths['library_dirs'][name])
    commands=[]
    def add(name,argv,cwd=None,python_key=None):
        extra={}
        if python_key and env.get('RECON_LIB_'+python_key.upper()):extra['LD_LIBRARY_PATH']=env['RECON_LIB_'+python_key.upper()]
        commands.append(dict(name=name,argv=[str(v) for v in argv],cwd=str(cwd or PROJECT),env=extra))
    def driver(name,python_key,task,output):
        args=[get(paths,'python.'+python_key),'-u','-m','reconstruction.common.driver','--task',task,
              '--dataset',ds,'--method',method or 'vggt','--setting',setting,'--output',str(output),'--paths',str(a.paths.resolve())]
        if a.initialization_only and task=='mip_p1_run':args+=['--initialization-only']
        add(name,args,python_key=python_key)
    if part=='part2':
        driver('native_reconstruction','i3dgs','mip_p2_run' if cohort=='mipnerf360' else 'course_p2_run',out)
        if cohort=='course':driver('independent_evaluation','i3dgs','course_p2_evaluate',out)
        product=context/('part2/runs' if cohort=='mipnerf360' else 'runs')/ds/setting
    elif cohort=='mipnerf360':
        # Original runner retains the published 30k schedule and independent common-camera evaluation.
        driver('official_initialization_and_3dgs','gs','mip_p1_run',out)
        product=context/'part1/runs'/ds/method
    else:
        scene=out/'scene';model=out/'model'
        if method=='colmap':driver('colmap_initialization','vggt','course_colmap',out)
        else:
            driver('prepare_rgb','vggt','course_prepare',scene)
            driver('foundation_initialization','vggt' if method=='vggt' else 'omega','course_neural',scene)
        driver('pose_evaluation','vggt','course_pose',out)
        if not a.initialization_only:
            python=get(paths,'python.gs');saves=cfg['save_iterations'];tests=cfg['test_iterations']
            add('standard_3dgs',[python,'-u','train.py','-s',scene,'-m',model,'--eval','-r',cfg['resolution'],
                '--data_device','cpu','--disable_viewer','--iterations',cfg['iterations'],
                '--position_lr_max_steps','30000','--densify_until_iter','15000',
                '--test_iterations',*tests,'--save_iterations',*saves,'--checkpoint_iterations',*saves],backend,'gs')
            for n in saves:add('render_'+str(n),[python,'-u','render.py','-m',model,'--iteration',n,'--skip_train'],backend,'gs')
            add('render_metrics',[python,'-u','metrics.py','-m',model],backend,'gs')
        product=out
    write(out/'run_plan.json',dict(config=cfg,config_file=str(a.config.resolve()),commands=commands,product=str(product),
        backend=receipt,gpu_revalidated_after_reorganization=False))
    run_commands(commands,out,env)
    print('Outputs:',product)
