#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export HEART_SOUND_DATA_ROOT="${HEART_SOUND_DATA_ROOT:-$ROOT/data/extracted}"
jupyter nbconvert --to notebook --execute "$ROOT/notebooks/03_adam_optimized_real_audio.ipynb" \
  --output "$ROOT/notebooks/03_adam_optimized_real_audio_executed_local.ipynb" \
  --ExecutePreprocessor.timeout=1800
