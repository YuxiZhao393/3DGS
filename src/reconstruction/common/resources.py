"""Explicit external Part3 resources from the ignored local paths file."""
import os
from pathlib import Path
from .paths import PROJECT,load_paths,get

def resource(key):
    config=Path(os.environ.get('RECON_PATHS',PROJECT/'configs/paths.local.json'))
    if not config.is_file():
        raise FileNotFoundError('Copy configs/paths.example.yaml to configs/paths.local.json and configure '+key)
    return Path(get(load_paths(config),key))


def optional_resource(key):
    config=Path(os.environ.get('RECON_PATHS',PROJECT/'configs/paths.local.json'))
    data=load_paths(config)
    value=data
    for name in key.split('.'):
        if not isinstance(value,dict) or not value.get(name):return None
        value=value[name]
    return Path(get(data,key))
