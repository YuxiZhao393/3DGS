#!/usr/bin/env python3
"""Public part1 runner; --dry-run requires only Python."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from reconstruction.common.runner import main
if __name__=='__main__':main('part1')
