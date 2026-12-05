"""Train one of nine latest scene initializations, then render and evaluate."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gs'))
STAGES=[1000,3000,7000,15000,30000,35000,40000,45000]
TESTS=list(range(1000,45001,1000))


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def assert_sources():
    manifest=json.loads((ROOT/'source_manifest.json').read_text())
    for rel,digest in manifest.items():
        assert sha(ROOT/rel)==digest, f'Frozen source changed: {rel}'


def validate(row):
    import numpy as np
    from PIL import Image
    from plyfile import PlyData
    out=Path(row['out'])
    split=json.loads((out/'split.json').read_text())
    metrics=json.loads((out/'results.json').read_text())
    per_view=json.loads((out/'per_view.json').read_text())
    expected={f'ours_{i}' for i in STAGES}
    assert set(metrics)==set(per_view)==expected
    pixel_hashes={}
    for stage in sorted(expected):
        for key in ['PSNR','SSIM','LPIPS']:
            assert math.isfinite(metrics[stage][key])
            values=per_view[stage][key]
            assert set(values)==set(split['test'])
            assert all(math.isfinite(x) for x in values.values())
            assert abs(sum(values.values())/len(values)-metrics[stage][key])<1e-4
        gt_dir=out/'test'/stage/'gt'; render_dir=out/'test'/stage/'renders'
        assert {p.name for p in gt_dir.glob('*.png')}==set(split['test'])
        assert {p.name for p in render_dir.glob('*.png')}==set(split['test'])
        for name in split['test']:
            with Image.open(gt_dir/name) as im:
                a=np.array(im.convert('RGB'))
            with Image.open(render_dir/name) as im:
                b=np.array(im.convert('RGB'))
            assert a.shape==b.shape
            if stage=='ours_45000':
                source=Image.open(Path(row['scene'])/'images'/name).convert('RGB')
                size=tuple(round(x/row['resolution']) for x in source.size)
                assert np.array_equal(a,np.asarray(source.resize(size)))
                pixel_hashes[name]=hashlib.sha256(a.tobytes()).hexdigest()
        ply=out/'point_cloud'/('iteration_'+stage.split('_')[1])/'point_cloud.ply'
        data=PlyData.read(str(ply),mmap='r')['vertex']
        assert data.count>0
        assert all(np.isfinite(data[n]).all() for n in ['x','y','z','opacity'])
        assert (out/f"chkpnt{stage.split('_')[1]}.pth").is_file()
    curve=[json.loads(x) for x in (out/'evaluation_curve.jsonl').read_text().splitlines()]
    test=[r for r in curve if r['split']=='test']
    assert len(test)==45 and {r['iteration'] for r in test}==set(TESTS)
    assert all(r['views']==len(split['test']) for r in test)
    assert all(all(math.isfinite(r[k]) for k in ['PSNR','SSIM','L1','wall_seconds','train_loop_seconds']) for r in test)
    loss=[json.loads(x) for x in (out/'loss_curve.jsonl').read_text().splitlines()]
    assert len(loss)==450 and {r['iteration'] for r in loss}==set(range(100,45001,100))
    assert all(math.isfinite(r['loss']) and math.isfinite(r['L1']) for r in loss)
    import torch
    params,iteration=torch.load(out/'chkpnt45000.pth',map_location='cpu')
    assert iteration==45000 and len(params)==12
    del params
    assert_sources()
    for name,digest in row['source_binary_sha256'].items():
        assert sha(Path(row['source'])/'scene/sparse/0'/name)==digest
        assert sha(Path(row['scene'])/'sparse/0'/name)==digest
    assert sha(Path(row['source'])/'result.json')==row['source_result_sha256']
    (out/'validation.json').write_text(json.dumps(dict(passed=True,stages=STAGES,
        test_views=len(split['test']),dense_evaluations=45,loss_samples=450,
        final_iteration=iteration,gt_pixel_sha256=pixel_hashes,source_binary_unchanged=True),indent=2))


def main():
    index=int(sys.argv[1]); row=json.loads((ROOT/'runs.json').read_text())[index]
    out=Path(row['out'])
    assert not (out/'cfg_args').exists(), 'Never overwrite an existing training run'
    assert_sources()
    assert json.loads((ROOT/'preflight.json').read_text())['passed']
    import torch
    import torchvision
    assert torch.cuda.is_available()
    assert torch.cuda.get_device_name()=='NVIDIA A800-SXM4-80GB'
    device=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
    gpu=subprocess.check_output(['nvidia-smi','-i',device,'--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True)
    (out/'gpu.txt').write_text(gpu)
    config=dict(iterations=45000,seed=0,eval_every=1000,loss_every=100,
        stages=STAGES,resolution=row['resolution'],data_device='cpu',
        sh_degree=3,position_lr_max_steps=30000,densify_until_iter=15000,
        optimizer='default Adam',lambda_dssim=.2,white_background=False,
        train_test_exp=False,depth_regularization=False,antialiasing=False,
        principal_point='full exported PINHOLE K, normalized cx/cy retained',
        initialization_access='all input images; test RGB excluded from Gaussian optimization',
        reference_poses_used=False,final_checkpoint_policy='fixed 45000, no test-based selection')
    config['lpips_input']='RGB [0,1] converted to [-1,1] before LPIPS-v0.1 VGG scaling layer'
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    runtime=dict(dataset=row['dataset'],method=row['method'],index=index,host=platform.node(),
        job_id=os.environ.get('SLURM_JOB_ID'),array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
        gpu=gpu,torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,
        python=sys.version,cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),start_utc=utc(),
        source_scene=row['source'],previous_3dgs_weights_used=False,stage_seconds={})
    subprocess.run([sys.executable,'-m','pip','list','--format=json','--disable-pip-version-check'],
        stdout=(out/'environment.json').open('w'),check=True)

    def run(stage,args):
        runtime['current_stage']=stage
        (out/'status.json').write_text(json.dumps(runtime,indent=2))
        print(row['dataset'],row['method'],stage,utc(),flush=True)
        start=time.perf_counter()
        with (out/f'{stage}.log').open('w') as f:
            result=subprocess.run([sys.executable,'-u',*args],cwd=ROOT/'gs',stdout=f,stderr=subprocess.STDOUT)
        runtime['stage_seconds'][stage]=time.perf_counter()-start
        (out/'status.json').write_text(json.dumps(runtime,indent=2))
        if result.returncode:
            raise RuntimeError(f'{stage} failed ({result.returncode}); see {out/stage}.log')

    run('train',['train.py','-s',row['scene'],'-m',row['out'],'--eval','-r',str(row['resolution']),
        '--data_device','cpu','--disable_viewer','--iterations','45000',
        '--test_iterations',*[str(i) for i in TESTS],
        '--position_lr_max_steps','30000','--densify_until_iter','15000',
        '--save_iterations',*[str(i) for i in STAGES],
        '--checkpoint_iterations',*[str(i) for i in STAGES]])
    for i in STAGES:
        run(f'render_{i}',['render.py','-m',row['out'],'--iteration',str(i),'--skip_train'])
    run('metrics',['metrics.py','-m',row['out']])
    run('validate',[str(Path(__file__).resolve()),'validate',str(index)])
    runtime.update(current_stage='complete',end_utc=utc(),completed=True)
    runtime['training_timing']=json.loads((out/'training_timing.json').read_text())
    runtime['initialization_wall_seconds']=json.loads((Path(row['source'])/'result.json').read_text())['raw_to_ready_wall_seconds']
    runtime['train_wall_seconds']=runtime['stage_seconds']['train']
    runtime['offline_render_wall_seconds']=sum(v for k,v in runtime['stage_seconds'].items() if k.startswith('render_'))
    runtime['offline_metrics_wall_seconds']=runtime['stage_seconds']['metrics']
    (out/'runtime.json').write_text(json.dumps(runtime,indent=2))
    (out/'status.json').write_text(json.dumps(runtime,indent=2))
    (out/'training_done.json').write_text(json.dumps(dict(completed=True,validated=True,iteration=45000,end_utc=utc()),indent=2))
    print('Completed',out,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='validate':
        validate(json.loads((ROOT/'runs.json').read_text())[int(sys.argv[2])])
    else:
        main()
