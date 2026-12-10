#!/bin/sh
# usage: tools/bench_teach.sh <sh_env binary> <tag> [games=2] — teacher2 default params (PN 0.4, BN 24, BB 60, S 2), seed
# 62000000, 1 worker: wall time, peak RSS, instructions retired (a load-independent comparison), md5 of pdata.jsonl.
OUT=${OUT:-scratch}
NET=${NET:-../stronghold-rl/econ/runs/full4_init_export}
G=${3:-2}
rm -rf $OUT/b_$2
/usr/bin/time -l env ECON_TEACH=1 $1 $OUT/b_$2 policy $G 62000000 $NET 0 1 > $OUT/b_$2.log 2>&1
/usr/bin/grep -E "real|maximum resident|instructions retired" $OUT/b_$2.log | tr -s ' ' | tr '\n' ' '; echo
md5 -q $OUT/b_$2/pdata.jsonl
