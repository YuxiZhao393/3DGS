#!/usr/bin/env python3
"""CPU-only public release checks. No PyTorch, downloads or GPU jobs."""
import argparse,csv,hashlib,json,re,subprocess,sys,urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'docs/provenance/release_manifest.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def payload():
 names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
 return sorted(n for n in names if n and n!=str(MANIFEST.relative_to(ROOT)))
def links():
 files=[ROOT/'README.md',ROOT/'THIRD_PARTY.md']+list((ROOT/'docs').glob('*.md'))+list((ROOT/'reports').glob('*/report.md'))+list((ROOT/'results').rglob('README.md'))+list((ROOT/'protocols').glob('*.md'))
 for p in files:
  for raw in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   raw=raw.split()[0].strip('<>');uri=urllib.parse.urlsplit(raw)
   if uri.scheme or raw.startswith('#'):continue
   target=(p.parent/urllib.parse.unquote(uri.path)).resolve()
   if not target.exists():raise ValueError('Broken link '+str(p.relative_to(ROOT))+': '+raw)
 return len(files)
def evidence():
 for part,count in [('part1',36),('part2',24)]:
  file=ROOT/'results/tables'/part/(part+'_latest_'+str(count)+'.csv')
  with file.open() as stream:rows=list(csv.DictReader(stream))
  assert len(rows)==count,(part,len(rows))
  assert len({r['dataset'] for r in rows if r['cohort']=='mipnerf360'})==9
 protected=json.loads((ROOT/'docs/provenance/protected_summary_sha256.json').read_text())
 for name,digest in protected.items():assert sha(ROOT/'reports/archive/parts1_2_summary_20261122'/name)==digest,name
 return len(protected)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write-manifest',action='store_true');a=p.parse_args()
 if a.write_manifest:
  files={name:dict(bytes=(ROOT/name).stat().st_size,sha256=sha(ROOT/name)) for name in payload()}
  MANIFEST.write_text(json.dumps(dict(schema=1,scope='Git-listed payload excluding this manifest',files=files),indent=2)+'\n')
 value=json.loads(MANIFEST.read_text());total=0
 for name,record in value['files'].items():
  path=ROOT/name
  assert not path.is_symlink(),name
  assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],name
  assert record['bytes']<95*1024**2,'Oversize Git file: '+name
  assert path.suffix not in {'.pt','.pth','.safetensors','.ckpt','.so','.pyc'},'Runtime binary in release: '+name
  assert name.split('/')[0] not in {'runtime','runs','datasets','checkpoints','envs','cache'},name
  total+=record['bytes']
 assert 'configs/paths.local.json' not in value['files']
 result=dict(passed=True,files=len(value['files']),bytes=total,protected_summary_files=evidence(),authored_markdown_files_checked=links(),gpu_tested=False)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
