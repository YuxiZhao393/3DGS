"""Local resource paths; no user-specific server paths in executable adapters."""
import json,os
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]

def asset_root():
    return Path(os.environ.get('RECON_ASSET_ROOT',PROJECT)).resolve()

def case_root():
    value=os.environ.get('RECON_CASE_ROOT')
    if not value:raise RuntimeError('Use the public Part1/Part2 runner to bind RECON_CASE_ROOT')
    return Path(value).resolve()

def read(path):
    path=Path(path)
    text=path.read_text()
    try:return json.loads(text)
    except json.JSONDecodeError:
        try:import yaml
        except ImportError as exc:raise RuntimeError('Use JSON-compatible YAML, or install PyYAML in your CLI environment') from exc
        return yaml.safe_load(text)

def load_paths(path):
    data=read(path)
    if data.get('schema')!=1:raise ValueError('Expected local resource schema 1')
    return data

def get(data,key):
    value=data
    for name in key.split('.'):
        if not isinstance(value,dict) or name not in value:raise ValueError('Configure local resource: '+key)
        value=value[name]
    value=os.path.expandvars(os.path.expanduser(str(value)))
    return str((PROJECT/Path(value)).resolve()) if not Path(value).is_absolute() else value

def clean_env(extra=None):
    env={k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy') and k not in ('PYTHONHOME','LD_PRELOAD')}
    env.update(NO_PROXY='*',no_proxy='*',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',QT_QPA_PLATFORM='offscreen',
               OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(PROJECT/'src'),RECON_PROJECT_ROOT=str(PROJECT))
    if extra:env.update({k:str(v) for k,v in extra.items()})
    return env
