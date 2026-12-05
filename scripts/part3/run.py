#!/usr/bin/env python3
"""Dispatch real Part3 reconstruction/evaluation; no synthetic GPU startup tests."""
import argparse,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--paths',type=Path,default=ROOT/'configs/paths.local.json')
 p.add_argument('--method',choices=['geoquery','brpo-aligned','agentic'],required=True)
 p.add_argument('--config',type=Path)
 p.add_argument('--prepared',type=Path)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--r0-from-run',type=Path)
 p.add_argument('--evaluate-only',action='store_true')
 p.add_argument('--dry-run',action='store_true')
 a=p.parse_args()
 if not a.evaluate_only and not all([a.config,a.prepared,a.r0_from_run]):p.error('A reconstruction requires --config, --prepared and exact --r0-from-run')
 module={'geoquery':'reconstruction.part3.release_cli','brpo-aligned':'reconstruction.part3.extensions.brpo_refined.cli','agentic':'reconstruction.part3.extensions.agentic.cli_v4'}[a.method]
 commands=[]
 if not a.evaluate_only:
  commands.append([sys.executable,'-u','-m',module,'run','--config',str(a.config.resolve()),'--prepared',str(a.prepared.resolve()),'--output',str(a.output.resolve()),'--r0-from-run',str(a.r0_from_run.resolve())])
 commands.append([sys.executable,'-u','-m',module,'evaluate','--run',str(a.output.resolve())])
 if a.dry_run:print(json.dumps({'commands':commands,'gpu_startup_tests':False,'requires_source_bound_cpu_receipt':True},indent=2));return
 if not a.evaluate_only:
  if a.output.exists():raise FileExistsError('Use a new output directory; completed results are preserved')
  for path in [a.config,a.prepared/'cpu_preflight.json',a.r0_from_run]:
   if not path.exists():raise FileNotFoundError(path)
 env=dict(os.environ,CV_PART3_PROJECT_ROOT=str(ROOT),CV_PART3_SOURCE_ROOT=str(ROOT),PYTHONPATH=str(ROOT/'src'),RECON_PATHS=str(a.paths.resolve()),CV_AGENT_EVIDENCE_ROOT=str(a.output.resolve()))
 for key in list(env):
  if key.lower().endswith('_proxy'):env.pop(key)
 env.update(NO_PROXY='*',no_proxy='*',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 for command in commands:subprocess.run(command,cwd=ROOT,env=env,check=True)
if __name__=='__main__':main()
