"""Explicit command execution and backend preparation, without GPU startup tests."""
import hashlib,json,shutil,subprocess,time
from pathlib import Path
from .paths import PROJECT,clean_env,get,read

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):h.update(data)
    return h.hexdigest()

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def link(source,destination):
    source=Path(source).resolve();destination=Path(destination)
    if not source.exists():raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve()!=source:raise FileExistsError(destination)
        return
    destination.symlink_to(source,target_is_directory=source.is_dir())

def prepare_backend(part,profile,destination):
    spec=read(PROJECT/'patches'/part/'backends.json')[profile]
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Existing backend is preserved: '+str(destination))
    shutil.copytree(PROJECT/spec['base'],destination,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    try:
        if spec.get('patch') and (PROJECT/spec['patch']).stat().st_size:
            subprocess.run(['patch','--batch','--forward','-p1','-d',str(destination),'-i',str(PROJECT/spec['patch'])],check=True,stdout=subprocess.DEVNULL)
        for name,digest in spec.get('expected_files',{}).items():
            if sha(destination/name)!=digest:raise ValueError('Backend bytes differ: '+name)
        write(destination/'RECON_BACKEND.json',{'part':part,'profile':profile,'base':spec['base'],'patch':spec.get('patch'),
          'verified_files':len(spec.get('expected_files',{})),'source_binding_only':True,'cuda_initialized':False})
    except BaseException:
        # The failed new directory remains for inspection; do not touch any existing backend.
        raise
    return destination

def assets_layout(paths,output,need_raw=False,need_neural=None,env_names=()):
    root=Path(output)/'_assets';root.mkdir(parents=True,exist_ok=False)
    if need_raw:link(get(paths,'data.course_raw'),root/'datasets')
    for name,folder in [('vggt','vggt'),('vggt-omega','vggt_omega')]:link(PROJECT/'third_party'/folder,root/'vendor'/name)
    if need_neural=='vggt':link(get(paths,'weights.vggt'),root/'checkpoints/vggt/model.pt')
    if need_neural=='vggt-omega':link(get(paths,'weights.omega'),root/'checkpoints/vggt-omega/vggt_omega_1b_416_reproduce.pt')
    # Original COLMAP seed selector invokes a Python helper; it reads no reference poses.
    for key,name in [('vggt','vggt'),('omega','vggt-omega')]:
        if key in env_names:link(Path(get(paths,'python.'+key)).absolute().parent.parent,root/'envs'/name)
    if 'gs' in env_names:link(Path(get(paths,'python.gs')).absolute().parent.parent,Path(output)/'.conda/envs/gs-part1')
    if 'colmap' in env_names:
        link(Path(get(paths,'colmap.executable')).parent.parent,Path(output)/'.conda/envs/colmap-part1')
    return root

def run_commands(commands,output,environment):
    status={'state':'running','gpu_startup_tests':False,'stages':[]}
    write(Path(output)/'execution.json',status)
    for index,item in enumerate(commands):
        env=dict(environment);env.update({k:str(v) for k,v in item.get('env',{}).items()})
        record={'name':item['name'],'command':item['argv'],'cwd':item.get('cwd'),'started_at':time.time()}
        status['stages'].append(record);write(Path(output)/'execution.json',status)
        logfile=Path(output)/(f'{index:02d}_'+item['name']+'.log')
        print('RUN',item['name'],flush=True)
        with logfile.open('x') as stream:
            code=subprocess.run(item['argv'],cwd=item.get('cwd'),env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        record.update(exit_code=code,wall_seconds=time.time()-record['started_at'],log=str(logfile))
        if code:
            status['state']='failed';write(Path(output)/'execution.json',status)
            raise RuntimeError(item['name']+' failed; see '+str(logfile))
        write(Path(output)/'execution.json',status)
    status['state']='completed';write(Path(output)/'execution.json',status)
    return status
