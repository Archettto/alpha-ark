#!/bin/bash
# T2 (placement plan): the generator's stage 2 again, on states from the economy's own kind of games.
#   rl_t2.sh <env.sh> <out dir> <econ net> <init generator .pt> [λ=0.001] [hours=4] [threads=24] [more rl_gen args…]
# Setup:
#   - States from the economy's own kind of games: real battles, the in-process generator laying out every round, the net's
#     选择自编 decision, the FA at its real LP, no hard ban.
#   - Battles after the prep end.
#   - Leader states are about half of each batch (pn 0.15 + --leader-frac 0.5): 32 samples × 8 seeds each, vs 16 × 4 for
#     normal ones.
#   - FA objective + λ × the fight's layer gains (λ from fachain_report.py).
#   - --bc-coef 0.5: imitate each leader state's best sample.
# env.sh: the eval / ppo game setup, with ECON_GEN_RS (the states' generator; also `start`, the reference layout) and
# ECON_DIY=1 (the repository's env.sh); SH_BIN = sh_env with the 2026-12-05 serve options; PY = the venv's python
# (torch; --dev cuda).
# Cost: ~275 thread-s of battles per iteration (32 leader × 33 plans × 8 seeds at ~30 ms, plus the normal ones):
# ~12 s per iteration on 24 threads, ~1200 iterations in 4 h. RSS: evaluator ≤ 7 GB (it restarts above), python ≤ 8 GB.
# After it: export the new generator for sh_env with export_gen_rs.py (same ECON_VERSION and SH_TABLES).
set -uo pipefail
source "$1"
OUT=$2; NET=$3; INIT=$4; LAM=${5:-0.001}; HOURS=${6:-4}; THREADS=${7:-24}
shift $(( $# < 7 ? $# : 7 ))
HERE=$(cd "$(dirname "$0")" && pwd)
[ -n "${ECON_GEN_RS:-}" ] || { echo "env.sh must set ECON_GEN_RS"; exit 2; }
[ "${ECON_DIY:-0}" = 1 ] || echo "note: ECON_DIY is not 1 — the states' games skip the 选择自编 decision (drop --diy 1 below or set it)"
mkdir -p "$OUT"; cd "$HERE/../../econ/full"
exec "${PY:-python3}" "$HERE/rl_gen.py" --sh-env "${SH_BIN:?}" --net "$NET" --init "$INIT" --out "$OUT" --threads "$THREADS" \
  --real 1 --gen 1 --diy "${ECON_DIY:-0}" --lowlp 0 --hardban 0 --prep-end 1 --pn 0.15 --leader-frac 0.5 \
  --B 64 --K 16 --seeds 4 --leader-K 32 --leader-seeds 8 --leader-lam "$LAM" --bc-coef 0.5 --bc-kind leader \
  --max-hours "$HOURS" --dev cuda "$@"
