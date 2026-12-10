#!/usr/bin/env python3
"""Extract embedded PNG outputs from the executed v6.3 notebook."""
import base64
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/10_v6_3_regionwise_corrector_experiment_executed.ipynb")
OUT = Path("docs/v6_3_paper_figures")
NAMES = [
    "fig01_dataset_split.png",
    "fig02_preprocessing_cycle.png",
    "fig03_temporal_regions.png",
    "fig04_cycle_quality.png",
    "fig05_cv_settings.png",
    "fig06_version_comparison.png",
    "fig07_recall_comparison.png",
    "fig08_confusion_matrices.png",
]

nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
images = []
for cell_index, cell in enumerate(nb.get("cells", [])):
    for output_index, output in enumerate(cell.get("outputs", [])):
        data = output.get("data", {})
        raw = data.get("image/png")
        if raw:
            if isinstance(raw, list):
                raw = "".join(raw)
            images.append((cell_index, output_index, base64.b64decode(raw)))

if len(images) != len(NAMES):
    raise SystemExit(f"Expected {len(NAMES)} PNG outputs, found {len(images)}")

OUT.mkdir(parents=True, exist_ok=True)
for name, (cell_index, output_index, payload) in zip(NAMES, images):
    path = OUT / name
    path.write_bytes(payload)
    print(f"{path}: {len(payload)} bytes (cell {cell_index}, output {output_index})")
