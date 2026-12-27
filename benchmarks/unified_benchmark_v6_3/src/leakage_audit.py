#!/usr/bin/env python3
from pathlib import Path
import json, hashlib, datetime
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/extracted"
files=sorted([p for p in DATA.rglob("*") if p.is_file() and p.suffix.lower()==".wav"]) if DATA.exists() else []
report={"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"data_available":bool(files),"wav_count":len(files),"checks":{}}
report["checks"]["train_test_overlap"]={"status":"Not run: no fresh train/test manifest or extracted WAV files" if not files else "pending_split_reproduction"}
report["checks"]["patient_overlap"]={"status":"Not available in the repository: patient IDs are absent"}
report["checks"]["test_in_prototypes"]={"status":"Must be verified by Track A execution; original protocol declares training-only prototypes"}
report["checks"]["test_in_calibration"]={"status":"Must be verified by Track A execution; original protocol declares training-only calibration"}
report["checks"]["test_in_model_selection"]={"status":"Must be verified by Track A execution; original protocol declares training-only 5-fold CV"}
if files:
    report["file_inventory"]=[{"path":str(p.relative_to(ROOT)),"size_bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
(Path(ROOT/"results/audits/leakage_audit_report.json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(report,ensure_ascii=False,indent=2))
