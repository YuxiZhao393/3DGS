"""CPU packaging regressions for fixed case identities and preserved evidence."""
import csv,hashlib,json,sys,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from reconstruction.common.paths import read,clean_env
class RepositoryTests(unittest.TestCase):
 def test_fixed_catalog_and_backends(self):
  catalog=read(R/'configs/cases.json')
  for part,count in [('part1',36),('part2',24)]:
   self.assertEqual(len(catalog[part]),count)
   profiles=read(R/'patches'/part/'backends.json')
   for name in catalog[part]:
    case=read(R/name);self.assertEqual(case['part'],part);self.assertIn(case['backend'],profiles)
    split=read(R/case['split']);self.assertEqual(split['dataset'],case['dataset'])
 def test_nine_mip_scenes_are_individual(self):
  for part,count in [('part1',36),('part2',24)]:
   with (R/'results/tables'/part/(part+'_latest_'+str(count)+'.csv')).open() as stream:rows=list(csv.DictReader(stream))
   scenes={r['dataset'] for r in rows if r['cohort']=='mipnerf360'}
   self.assertEqual(scenes,{'bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill'})
 def test_protected_report_bytes(self):
  for name,digest in read(R/'docs/provenance/protected_summary_sha256.json').items():
   p=R/'reports/archive/parts1_2_summary_20261122'/name
   self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),digest,name)
 def test_demo_files_and_preview_identity(self):
  base=R/'assets/pointclouds';index=read(base/'index.json');self.assertEqual(len(index),12)
  for row in index:self.assertTrue((R/row['path']).is_file())
  html=(R/'assets/demo/index.html').read_text();self.assertIn("fetch('../../'+path)",html)
 def test_offline_execution_environment(self):
  env=clean_env();self.assertEqual(env['HF_HUB_OFFLINE'],'1');self.assertEqual(env['NO_PROXY'],'*')
  for key,value in env.items():
   if key.lower().endswith('_proxy'):self.assertEqual(value,'*')
if __name__=='__main__':unittest.main()
