#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
cpu=${1:-2}
build=$(mktemp -d "$PWD/.benchmark.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
mkdir "$build/work" "$build/baseline" "$build/revised"
cp workload.rs clock.rs "$build/baseline/"
cp workload.rs clock.rs storage.rs bench.rs "$build/revised/"
cp baseline/{storage,bench}.rs "$build/baseline/"
cc -Wall -Wextra -Werror -O3 -c rock.c -o "$build/rock.o"
for version in baseline revised; do
    rustc --edition 2021 -C opt-level=3 -C target-cpu=native "$build/$version/bench.rs" \
        -C "link-arg=$build/rock.o" -C link-arg=-lrocksdb -o "$build/$version/bench"
done
unset BITMAPTRIE_WIDE
for seed in 101 202 303; do
    case $seed in
        101) order=(original wide narrow);;
        202) order=(wide narrow original);;
        303) order=(narrow original wide);;
    esac
    for mode in "${order[@]}"; do
        case $mode in
            original) taskset -c "$cpu" "$build/baseline/bench" "$build/work" "$seed";;
            wide) BITMAPTRIE_WIDE=1 taskset -c "$cpu" "$build/revised/bench" "$build/work" "$seed";;
            narrow) taskset -c "$cpu" "$build/revised/bench" "$build/work" "$seed";;
        esac > "$build/$mode-$seed.csv"
    done
done
mkdir -p reproduced
for mode in original wide narrow; do
    awk 'FNR == 1 && NR != 1 {next} {print}' "$build"/"$mode"-*.csv > "reproduced/$mode-raw.csv"
    python3 summarize.py "reproduced/$mode-raw.csv" "$build/$mode.txt" "reproduced/$mode-summary.csv"
done
