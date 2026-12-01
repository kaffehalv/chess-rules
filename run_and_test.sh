#!/usr/bin/env bash

ROOT=$(pwd)
DATA_DIR=$ROOT/data
rm -rf $DATA_DIR
mkdir $DATA_DIR

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

build/chess-rules --dir data --split train --samples-per-kind 100000
build/chess-rules --dir data --split eval  --samples-per-kind 10000
build/chess-rules --dir data --split test  --samples-per-kind 10000

python3 tools/audit.py data/train.bin --sample 10000 --leak data/eval.bin data/test.bin

cd py && python3 -m pytest -q
cd $ROOT
