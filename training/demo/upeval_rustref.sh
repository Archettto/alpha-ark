#!/bin/bash
# The Rust reference for a remake evaluation (demo/upeval.sh, 2026-12-14): stronghold-rs sh_env with the formal test's group A
# (econ/full/formal/formal_test.sh: SH_DEV_FIXES=all, SH_COCOON_FIX=1, SH_NO_AUTOSELL=1, the real 规程20 enemy buffs, every hidden
# core branched from the Hidden Core round's start, the net's core group), on the remake run's seeds, but laid out by the
# remake run's placement — the same serve_gen servers (placement-v0.1.0 + placement-scorer-v0.1.0, mode a, K 16, gate 0,
# leader preps greedy) instead of the standard formal test's in-process placement-v0.1.0 mode b. Its games.json is what
# demo/upeval_stats.py reads as a --ref. The formal-test switches this script does not set (SH_OFFER_LOCK, SH_LIVE_LAYERS,
# SH_REAL_FIXES, SH_MAP_FEAT) come from the caller's environment.
#   bash training/demo/upeval_rustref.sh <net> <tag> [games=1000] [seed0=9700000] [jobs=6]   → runs/upeval/<tag>/run
# env: GEN_PORTS (8881,8882,8883, listening: start them with demo/upeval.sh), SH_BIN, UPEVAL_OUT
set -u
CALLER=$(pwd); abs() { case $1 in /*|'') printf '%s' "$1" ;; *) printf '%s' "$CALLER/$1" ;; esac; }
cd "$(dirname "$0")/.."
RLD=$(pwd); ROOT=$(cd .. && pwd)   # training/ and the repository root
NET=$(abs "$1"); TAG=$2; GAMES=${3:-1000}; SEED0=${4:-9700000}; JOBS=${5:-6}
GEN_PORTS=${GEN_PORTS:-8881,8882,8883}
for p in ${GEN_PORTS//,/ }; do lsof -nP -iTCP:$p -sTCP:LISTEN >/dev/null 2>&1 || { echo "serve_gen :$p not listening"; exit 1; }; done
OUT=$(abs "${UPEVAL_OUT:-$ROOT/runs/upeval/$TAG}"); mkdir -p "$OUT"
source "$ROOT/env.sh"
unset ECON_GEN_RS ECON_GEN_SCORER ECON_GEN_SEARCH SH_BAN_W SH_CORE_BAN_W SH_CORE_GROUP ECON_DYNBAN ECON_DYNBAN_FILE SH_TOK SH_ITEM_W
export ECON_GEN=$GEN_PORTS ECON_GEN_MODE=a ECON_GEN_K=16
export ECON_DIY_TIERS=5 ECON_OFFER_WAIT=1 SH_ITEM_ROW=${SH_ITEM_ROW:-1} ECON_ITEM_DESTROY=0 ECON_OFFER_FEAT=${ECON_OFFER_FEAT:-1} ECON_MERGE_FEAT=${ECON_MERGE_FEAT:-1}
export SH_COCOON_FIX=1 SH_NO_AUTOSELL=1 SH_DEV_FIXES=all SH_ENEMY_BUFFS=$RLD/econ/full/enemy_buffs_single20.json
export ECON_NO_ITEM_SELL=1 SH_BOSSES=1 SH_LITE=1 SH_CORE_CHOICE=model OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SH_HC_BRANCH="boss_8:0.1666667,boss_9:0.1666667,boss_10:0.1666667,boss_14:0.1666667,boss_15:0.1666667,boss_16:0.1666665"
echo "rust ref $TAG: net $NET, $GAMES games from $SEED0, bin $SH_BIN ($(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)), gen $GEN_PORTS $(date)"
cd "$RLD/econ/full" && "$SH_BIN" "$OUT/run" policy "$GAMES" "$SEED0" "$NET" 1 "$JOBS" > "$OUT/env.log" 2> "$OUT/env.err"
echo "rc=$? $(tail -1 "$OUT/env.log" | cut -c1-300)"
