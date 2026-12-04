#!/usr/bin/env bash
# Builds, tests, generates the three splits into data/, audits them and runs the Python tests. Stops at the first
# failure.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$ROOT/data"
cd "$ROOT"

rm -rf -- "$DATA_DIR"
mkdir -p -- "$DATA_DIR"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

build/chess-rules --dir "$DATA_DIR" --split train --samples-per-kind 100000
build/chess-rules --dir "$DATA_DIR" --split eval  --samples-per-kind 10000
build/chess-rules --dir "$DATA_DIR" --split test  --samples-per-kind 10000

python3 tools/audit.py "$DATA_DIR/train.bin" --sample 10000 --leak "$DATA_DIR/eval.bin" "$DATA_DIR/test.bin"

(cd py && python3 -m pytest -q)
