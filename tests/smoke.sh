#!/bin/sh
# End-to-end check of ./verify on a tiny synthetic dataset, without torch:
# tests/stub_neural.py stands in for neural.py (random DINO, mutual-NN matcher). Run from the repo root.
set -e
T=$(mktemp -d)
python3 tests/make_data.py "$T/data"
mkdir "$T/bin" && cp verify "$T/bin/" && cp tests/stub_neural.py "$T/bin/neural.py"
V="$T/bin/verify"
$V prepare -hp "$T/data/hp" -mir "$T/data/mir" -split "$T/data/split.txt" -cache "$T/cache" -vocab 32
$V run -cache "$T/cache" -split "$T/data/split.txt" -set validation -mode fixed -out "$T/fixed"
$V run -cache "$T/cache" -split "$T/data/split.txt" -set validation -repr dino -D 39 -C 10 \
   -ivfpq -kclusters 4 -nprobe 2 -m 8 -nbits 4 -out "$T/ret"
test "$(wc -l < "$T/fixed/results-lg.tsv")" -eq 15
test "$(wc -l < "$T/ret/queries.tsv")" -eq 6
echo "smoke ok ($T)"
