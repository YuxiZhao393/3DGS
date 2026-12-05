"""Ordinary generation/evaluation adapter; scientific pipeline is unchanged."""
import argparse
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
 r=s.add_parser('run')
 for name in ['config','prepared','output','r0-from-run']:r.add_argument('--'+name,type=Path,required=True)
 e=s.add_parser('evaluate');e.add_argument('--run',type=Path,required=True)
 a=p.parse_args()
 if a.command=='run':
  from .protocol import load_config
  from .pipeline import run
  run(load_config(a.config),a.prepared,a.output,r0_from_run=a.r0_from_run)
 else:
  from .evaluate import evaluate
  evaluate(a.run)
if __name__=='__main__':main()
