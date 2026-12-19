#!/usr/bin/env bash
#experiments with ./verify. run writes its output file to
# results/<stage>/<name>.txt and its console log to results/<stage>/<name>.log like the first assignm 
# chacks whose output file already exists are skipped, so the script can be stopped and restarted.
#
# Usage: experiments/run_experiments.sh [stage ...]
#   stages: C rho tau T D test   (default: C rho tau T D)
#
#  environment variables ( deafaults)  :
#   HP [~/data/hpatches-sequences-release]   MIR [~/data/mirflickr]   SPLIT [split.txt]
#   VOCAB [256]   SWEEP_D [1000]: distractors used for the C / rho / tau / T sweeps
#   METHOD ["-exact"]: search method and its flags
#   The values chosen on validation, used by the D sweep and the test run:
#   BEST_C [50]  BEST_RHO [0.8]  BEST_TAU [3]  BEST_T [2000]   TEST_D [25000]
#
set -euo pipefail
cd "$(dirname "$0")/.."

HP=${HP:/dataset/hpatches-sequences-release}
MIR=${MIR:/dataset/mirflickr}
SPLIT=${SPLIT:-split.txt}
VOCAB=${VOCAB:-256}
SWEEP_D=${SWEEP_D:-1000}
METHOD=${METHOD:--exact}
BEST_C=${BEST_C:-50}
BEST_RHO=${BEST_RHO:-0.8}
BEST_TAU=${BEST_TAU:-3}
BEST_T=${BEST_T:-2000}
TEST_D=${TEST_D:-25000}

[ -x ./verify ] || { echo "build ./verify first (make)"; exit 1; }

# run <stage> <name> <set> <D> <extra flags...>
run() {
    local stage=$1 name=$2 set=$3 D=$4; shift 4
    local dir=results/$stage out=results/$stage/$name.txt
    mkdir -p "$dir"
    if [ -s "$out" ]; then echo "skip $out (exists)"; return; fi
    echo "=== $stage/$name: -set $set -D $D $METHOD $*"
    # write to a temp file first so an interrupted run is redone next time
    ./verify -hp "$HP" -mir "$MIR" -split "$SPLIT" -vocab "$VOCAB" -set "$set" -D "$D" \
             $METHOD "$@" -o "$out.tmp" > "$dir/$name.log" 2>&1 \
        && mv "$out.tmp" "$out" \
        || { echo "FAILED, see $dir/$name.log"; tail -3 "$dir/$name.log"; }
}

# the sweeps change one parameter at a time, everything else at its chosen value
BASE=(-C "$BEST_C" -rho "$BEST_RHO" -tau "$BEST_TAU" -T "$BEST_T")
with() { # copy of BASE with flag $1 set to $2
    local out=() i
    for ((i = 0; i < ${#BASE[@]}; i += 2)); do
        if [ "${BASE[i]}" = "$1" ]; then out+=("$1" "$2"); else out+=("${BASE[i]}" "${BASE[i+1]}"); fi
    done
    echo "${out[@]}"
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(C rho tau T D)

for stage in "${stages[@]}"; do
    case $stage in
        C)   for v in 20 50 100;              do run C   "C$v"   validation "$SWEEP_D" $(with -C "$v");   done ;;
        rho) for v in 0.6 0.7 0.75 0.8 0.85 0.9; do run rho "rho$v" validation "$SWEEP_D" $(with -rho "$v"); done ;;
        tau) for v in 1 2 3 5 8;              do run tau "tau$v" validation "$SWEEP_D" $(with -tau "$v"); done ;;
        T)   for v in 100 500 1000 2000 5000;  do run T   "T$v"   validation "$SWEEP_D" $(with -T "$v");   done ;;
        D)   for v in 1000 5000 10000 25000;   do run D   "D$v"   validation "$v"        "${BASE[@]}";      done ;;
        test) run test "test_D$TEST_D" test "$TEST_D" "${BASE[@]}" ;;
        *) echo "unknown stage $stage (C rho tau T D test)"; exit 1 ;;
    esac
done

echo "done. summarize with: python3 experiments/summarize.py"
