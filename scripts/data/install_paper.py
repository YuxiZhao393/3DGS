#!/usr/bin/env python3
"""Install paper-only requirements into an explicitly chosen isolated interpreter."""
import argparse,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--python',type=Path,required=True);a=p.parse_args()
 interpreter=a.python.absolute()
 if not interpreter.is_file():p.error('Create the new paper venv first')
 env={k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy') and k not in ['PIP_INDEX_URL','PIP_EXTRA_INDEX_URL','PIP_PROXY']}
 env.update(NO_PROXY='*',no_proxy='*',PIP_CONFIG_FILE='/dev/null')
 base=[str(interpreter),'-m','pip','--isolated','install','--timeout','30','--retries','1','-r',str(ROOT/'docs/environment/paper.txt')]
 for index in ['https://pypi.tuna.tsinghua.edu.cn/simple','https://pypi.org/simple']:
  print('Direct, no-proxy package index:',index,flush=True)
  if subprocess.run(base+['--index-url',index],env=env).returncode==0:return
 raise SystemExit('Both direct package indexes failed; existing project environments were not selected by this tool')
if __name__=='__main__':main()
