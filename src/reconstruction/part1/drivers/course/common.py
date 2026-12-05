from reconstruction.common.paths import asset_root, case_root
import hashlib,json,os,subprocess,time
from pathlib import Path

ROOT=case_root()
CV=asset_root()
HOME=CV.parent
PY_VGGT=CV/'envs/vggt/bin/python'
PY_GS=HOME/'.conda/envs/gs-part1/bin/python'
PY_REPORT=CV/'tools/presentation_20261113_env/bin/python'
STAGES=[1000,3000,7000,15000,30000,35000,40000,45000]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def clean_env():
    env=os.environ.copy()
    for key in list(env):
        if key.lower().endswith('_proxy') or key in ['PIP_PROXY','HF_ENDPOINT']:env.pop(key,None)
    env.update(NO_PROXY='*',no_proxy='*',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',QT_QPA_PLATFORM='offscreen',
               TORCH_HOME=str(HOME/'.cache/torch'),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
    return env

def verify_sources():
    manifest=json.loads((ROOT/'manifests/source_sha256.json').read_text())
    for path,digest in manifest.items():
        assert sha(path)==digest,f'Frozen code/input manifest changed: {path}'
    return sha(ROOT/'manifests/source_sha256.json')

def cases():return json.loads((ROOT/'cases.json').read_text())

def colmap_commands(scene,case):
    binary=str(HOME/'.conda/envs/colmap-part1/bin/colmap')
    prefix=HOME/'.conda/envs/colmap-part1';env=clean_env()
    env['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+env.get('LD_LIBRARY_PATH','')
    env['PATH']=str(prefix/'bin')+':'+env['PATH']
    eh=subprocess.check_output([binary,'feature_extractor','-h'],env=env,stderr=subprocess.STDOUT,text=True)
    mh=subprocess.check_output([binary,'sequential_matcher','-h'],env=env,stderr=subprocess.STDOUT,text=True)
    ep='FeatureExtraction' if 'FeatureExtraction.use_gpu' in eh else 'SiftExtraction'
    mp='FeatureMatching' if 'FeatureMatching.use_gpu' in mh else 'SiftMatching'
    db=case/'database.db';models=case/'models';models.mkdir()
    commands=[('features',[binary,'feature_extractor','--database_path',str(db),'--image_path',str(scene/'images'),
        '--ImageReader.single_camera','1','--ImageReader.camera_model','PINHOLE',
        '--'+ep+'.use_gpu','1','--'+ep+'.gpu_index','0','--'+ep+'.num_threads','8']),
        ('matching',[binary,'sequential_matcher','--database_path',str(db),'--'+mp+'.use_gpu','1',
         '--'+mp+'.gpu_index','0','--SequentialMatching.overlap','20']),
        ('mapping',[binary,'mapper','--database_path',str(db),'--image_path',str(scene/'images'),'--output_path',str(models),
         '--Mapper.num_threads','8','--Mapper.random_seed','0',
         '--Mapper.ba_refine_focal_length','1','--Mapper.ba_refine_principal_point','0','--Mapper.ba_refine_extra_params','0',
         '--Mapper.init_min_tri_angle','4','--Mapper.init_max_forward_motion','0.99',
         '--Mapper.filter_min_tri_angle','0.5','--Mapper.tri_min_angle','0.5'])]
    assert all('--ImageReader.camera_params' not in cmd for _,cmd in commands)
    return commands,env
