#!/usr/bin/env python3
"""Prepare a versioned backend on CPU before GPU allocation; no model tests."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from reconstruction.common.execution import prepare_backend
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',choices=['part1','part2'],required=True)
    p.add_argument('--profile',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(prepare_backend(a.part,a.profile,a.output))
if __name__=='__main__':main()
