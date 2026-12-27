#!/usr/bin/env python3
"""Public entry point for the independent development Benchmark."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from v6_3_unified_benchmark_dev import main
if __name__=='__main__': raise SystemExit(main())
