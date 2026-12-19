#!/bin/bash
# The web-remake evaluation (2026-12-14): our AI (demo/upeval_ai.mjs) plays GAMES solo 规程 mode_single_20 matches of an
# unmodified Stronghold-Protocol checkout (SP_REPO, default third_party/Stronghold-Protocol-dev from
# `scripts/fetch_upstream.sh --dev`), then demo/upeval_stats.py, next to the Rust formal-test runs given as REFS.
#   bash training/demo/upeval.sh <net> <tag> [games=1000] [seed0=9700000] [jobs=8]
#   → runs/upeval/<tag>/{games.jsonl, meta.json, run.log, stats.json, stats.md} (UPEVAL_OUT: another directory)
# The net's player-side switches are the formal test's (formal_test.sh group A): 自选 tier 5 from the pool T5 trains with,
# 潜能 1 / 练度 6★ 3 (others 0), ECON_NO_ITEM_SELL / ECON_OFFER_WAIT / SH_ITEM_ROW / ECON_OFFER_FEAT / ECON_MERGE_FEAT on, no auto-sell
# (SH_NO_AUTOSELL=1), the net picks its core group, greedy. None of the Rust training env's rule ports run (SH_ENEMY_BUFFS /
# SH_COCOON_FIX / SH_DEV_FIXES are the Rust engine's and the remake ignores them).
# Placement: train/gen/serve_gen.py with the generator placement-v0.2.0 and its greedy layout (GEN_MODE=b, as sh_env). GEN_MODE=a with
# GEN_CKPT=models/placement-v0.1.0.pt: the v0.3.0 setup (the scorer placement-scorer-v0.1.0 picks among 16 samples, gate 0, leader preps
# greedy: sh_env ECON_GEN_SCORER's rule). GEN_PORTS servers are started when not
# listening (and left running: STOP_GEN=1 stops the ones this call started). They run under `uv run` (serve_gen.py declares
# numpy and torch inline); GEN_PY=python3 (any interpreter with both) runs them without uv.
# env: SP_REPO, GEN_PORTS (8881,8882,8883), GEN_CKPT, GEN_MODE, GEN_SCORER, GEN_PY, UPEVAL_OUT, REFS ("label=<sh_env run dir> …"),
# UPEVAL_* (demo/upeval.mjs). Relative paths (<net>, SP_REPO, GEN_CKPT, GEN_SCORER, UPEVAL_OUT, REFS) are read from the
# caller's directory.
set -u
CALLER=$(pwd); abs() { case $1 in /*|'') printf '%s' "$1" ;; *) printf '%s' "$CALLER/$1" ;; esac; }
cd "$(dirname "$0")/.."
RLD=$(pwd); ROOT=$(cd .. && pwd)   # training/ and the repository root
NET=$(abs "$1"); TAG=$2; GAMES=${3:-1000}; SEED0=${4:-9700000}; JOBS=${5:-8}
export SP_REPO=$(abs "${SP_REPO:-$ROOT/third_party/Stronghold-Protocol-dev}")
GEN_PORTS=${GEN_PORTS:-8881,8882,8883}
GEN_CKPT=$(abs "${GEN_CKPT:-$ROOT/models/placement-v0.2.0.pt}"); GEN_MODE=${GEN_MODE:-b}; GEN_SCORER=$(abs "${GEN_SCORER:-$ROOT/models/placement-scorer-v0.1.0.pt}")
OUT=$(abs "${UPEVAL_OUT:-$ROOT/runs/upeval/$TAG}"); LOGS=$(dirname "$OUT")/logs; mkdir -p "$OUT" "$LOGS"
export ECON_VERSION=act3autochess@V3_1_1 ECON_MODE=mode_single_20 ECON_MORPHFEAT=1
export ECON_DIY=1 ECON_DIY_POOL=$ROOT/data/pool/diy_pool.json ECON_DIY_TIERS=5 ECON_POTENTIAL=1 ECON_CULTIVATE="6=3,*=0"
# the net's input / candidate switches as formal_test.sh: a net from before T5 i1022 (the release v0.2.0 = i899) has untrained
# ECON_OFFER_FEAT / ECON_MERGE_FEAT columns — zero them (econ/full/attn/zero_inputs.py) or pass both =0; before ~i976 it also
# trained without SH_ITEM_ROW (=0 gives its candidate set)
export ECON_NO_ITEM_SELL=1 ECON_OFFER_WAIT=1 SH_ITEM_ROW=${SH_ITEM_ROW:-1} ECON_ITEM_DESTROY=0 ECON_OFFER_FEAT=${ECON_OFFER_FEAT:-1} ECON_MERGE_FEAT=${ECON_MERGE_FEAT:-1}
# SH_MAP_FEAT (2026-12-15, the map inputs: econ/full/attn/DESIGN.md): off unless set — on (=1) for a net trained with it (v0.3.0),
# passed through to econ/full/attn/attn.mjs as set here
export UPEVAL_NET=$NET UPEVAL_GEN_PORTS=$GEN_PORTS
unset SH_ENEMY_BUFFS SH_COCOON_FIX SH_DEV_FIXES SH_NO_AUTOSELL ECON_GEN_SCORER
STARTED=""
for p in ${GEN_PORTS//,/ }; do
  if lsof -nP -iTCP:$p -sTCP:LISTEN >/dev/null 2>&1; then continue; fi
  SP_REPO=$SP_REPO SH_TABLES=$ROOT/engine/tables_v3_1_1.json OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup ${GEN_PY:-uv run --quiet} train/gen/serve_gen.py "$GEN_CKPT" $p \
    $([ "$GEN_MODE" = a ] && echo "--mode a --K 16 --gate 0 --a-leader greedy" || echo "--mode b --rate-b 0") --scorer "$GEN_SCORER" --threads 1 > "$LOGS/gen_$p.log" 2>&1 < /dev/null &
  STARTED="$STARTED $p"
done
for i in $(seq 1 120); do n=0; for p in ${GEN_PORTS//,/ }; do lsof -nP -iTCP:$p -sTCP:LISTEN >/dev/null 2>&1 && n=$((n + 1)); done; [ $n -ge $(echo ${GEN_PORTS//,/ } | wc -w) ] && break; sleep 1; done
echo "upeval $TAG: net $NET, $GAMES games from $SEED0, jobs $JOBS, repo $SP_REPO ($(git -C "$SP_REPO" rev-parse --short HEAD 2>/dev/null)), gen $GEN_PORTS (started:${STARTED:- none}) $(date)"
node demo/upeval.mjs "$OUT" "$GAMES" "$SEED0" "$JOBS" 2>&1 | tee "$OUT/run.log" | grep -E '^\[[0-9]*0/|^done|ERR|error'
REFARGS=""; for r in ${REFS:-}; do REFARGS="$REFARGS --ref ${r%%=*}=$(abs "${r#*=}")"; done
python3 demo/upeval_stats.py "$OUT" --label "$TAG" $REFARGS --json "$OUT/stats.json" --md "$OUT/stats.md" > /dev/null && echo "stats: $OUT/stats.md"
if [ "${STOP_GEN:-0}" = 1 ]; then for p in $STARTED; do for pid in $(lsof -tnP -iTCP:$p -sTCP:LISTEN 2>/dev/null); do kill $pid; done; done; fi
