# ErgasiaEmiris3
AndreasFrantzias
MatthaiosBonis

## Build

    sudo apt install libopencv-dev libeigen3-dev
    pip install -r requirements.txt
    make            # ./verify
    make test       # cache format round-trip
    sh tests/smoke.sh   # end-to-end on synthetic data (no torch needed)

## Run

    ./verify prepare -hp hpatches -mir mirflickr -split split.txt -cache cache -S 500 -vocab 256 -seed 1 -device auto -batch-size 32
    ./verify run -cache cache -split split.txt -set validation -mode retrieval -repr dino -D 10000 \
        -ivfflat -kclusters 16 -nprobe 5 -C 50 -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto -out runs/dino-val
    ./verify run -cache cache -split split.txt -set validation -mode fixed -out runs/fixed-val

Outputs per run (in -out): pairs.tsv, classic.tsv, lg.tsv, results-classic.tsv, results-lg.tsv,
plus queries.tsv + summary-retrieval.tsv (retrieval) or summary-fixed.tsv (fixed).
summary-retrieval.tsv columns: set D_requested D_actual index repr matcher R5_before R10_before mAP10_before
R5_after R10_after mAP10_after recall_C ann_overlap_C short_queries search_ms match_ms verify_ms total_ms build_ms.
