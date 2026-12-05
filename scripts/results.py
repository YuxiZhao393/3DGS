#!/usr/bin/env python3
"""Query committed completed metrics without importing GPU libraries."""
import argparse,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',choices=['part1','part2','part3'],required=True);p.add_argument('--scene');p.add_argument('--all-stages',action='store_true');a=p.parse_args()
 name={'part1':'part1_latest_36.csv','part2':'part2_latest_24.csv','part3':'all_stage_metrics.csv'}[a.part]
 rows=list(csv.DictReader((ROOT/'results/tables'/a.part/name).open()))
 if a.scene:rows=[r for r in rows if r['dataset']==a.scene]
 if a.part=='part3' and not a.all_stages:rows=[r for r in rows if r['stage'] in ['R6','control_R6','R14','control_R14']]
 print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
