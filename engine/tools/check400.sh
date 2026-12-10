#!/bin/sh
# usage: tools/check400.sh <sh_env binary> <tag> — 400 teacher2 games (BN 2, BB 2, S 1, seed 9300000, 4 workers) compared
# byte for byte with the JS reference scratch/tt400/pdata.jsonl (jsref --teach). Output under ${OUT:-scratch}/c400_<tag>.
OUT=${OUT:-scratch}
NET=${NET:-../stronghold-rl/econ/runs/full4_init_export}
rm -rf $OUT/c400_$2
( time env ECON_TEACH_BN=2 ECON_TEACH_BB=2 ECON_TEACH_S=1 ECON_TEACH=1 $1 $OUT/c400_$2 policy 400 9300000 $NET 0 4 ) > $OUT/c400_$2.log 2>&1
tail -4 $OUT/c400_$2.log | tr '\n' ' '; echo
cmp scratch/tt400/pdata.jsonl $OUT/c400_$2/pdata.jsonl && echo "PDATA IDENTICAL" || python3 tools/cmp_pdata_by_game.py scratch/tt400/pdata.jsonl $OUT/c400_$2/pdata.jsonl | tail -5
