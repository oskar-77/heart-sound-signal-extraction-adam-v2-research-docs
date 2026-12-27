#!/usr/bin/env python3
"""Run the independent Track A benchmark when data/extracted WAV files are available."""
from pathlib import Path
import subprocess, sys, json
ROOT=Path(__file__).resolve().parent
data=ROOT/"data/extracted"
wavs=sorted(data.rglob("*.wav")) if data.exists() else []
status={"track":"A","wav_count":len(wavs),"status":"ready" if wavs else "blocked","reason":None if wavs else "Not available in the repository: extract the five archives into benchmarks/unified_benchmark_v6_3/data/extracted/"}
(ROOT/"results/audits/track_a_status.json").write_text(json.dumps(status,indent=2)+"\n")
if not wavs:
    print(json.dumps(status,indent=2)); raise SystemExit(2)
subprocess.run([sys.executable,str(ROOT/"src/v6_3_regionwise_corrector_frozen.py")],cwd=ROOT,check=True)
