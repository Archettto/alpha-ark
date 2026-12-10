#!/bin/bash
# T0 part 2 (placement plan): the Final Assault layout → layers → Hidden Core chain (stronghold-rs sh_env fachain),
# then the report (fachain_report.py: layer spread between layouts, HC clear / v_HC per FA layer, λ, headroom).
#   fachain.sh <env.sh> <out dir> <net dir> [games=400] [seed0=9400000] [threads=32] [K=32] [S=4] [HS=4]
# env.sh: the game setup of the eval / ppo runs, which must set ECON_GEN_RS (the repository's env.sh); SH_BIN = an sh_env
# with the `fachain` subcommand (stronghold-rs with src/fachain.rs); PY = a python3 (the report needs only the stdlib).
# Cost: per game ~(K·S FA + K·S·HS HC) leader battles of ~30 ms — K 32, S 4, HS 4 is ~20 thread-s per game; memory as
# sh_env policy (~0.3 GB per thread).
set -uo pipefail
source "$1"
OUT=$2; NET=$3; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
[ -n "${ECON_GEN_RS:-}" ] || { echo "env.sh must set ECON_GEN_RS"; exit 2; }
echo "fachain out=$OUT net=$NET games=${4:-400} seed0=${5:-9400000} threads=${6:-32} K=${7:-32} S=${8:-4} HS=${9:-4} bin=${SH_BIN:?} $(date)"
cd "$HERE/../../econ/full"
/usr/bin/time -v "$SH_BIN" fachain "$OUT/fachain.jsonl" "${4:-400}" "${5:-9400000}" "$NET" "${6:-32}" "${7:-32}" "${8:-4}" "${9:-4}" 1 2> "$OUT/fachain.err"
rc=$?; tail -2 "$OUT/fachain.err" | head -1; grep -E "Elapsed|Maximum resident" "$OUT/fachain.err"
[ $rc = 0 ] && "${PY:-python3}" "$HERE/fachain_report.py" "$OUT/fachain.jsonl" --json "$OUT/fachain.json" | tee "$OUT/report.md"
echo "done rc=$rc $(date)"
