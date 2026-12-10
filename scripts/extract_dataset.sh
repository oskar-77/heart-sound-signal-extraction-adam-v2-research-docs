#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/extracted"
for archive in "$ROOT"/data/archives/{AS,MR,MS,MVP,N}_New_3주기.rar; do
  unrar x -o+ "$archive" "$ROOT/data/extracted/"
done
find "$ROOT/data/extracted" -type f -iname '*.wav' | wc -l
