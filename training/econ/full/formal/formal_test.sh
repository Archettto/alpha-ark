#!/bin/bash
# The formal test (2026-12-06; README.md): two greedy runs of GAMES games, every hidden core fought from the Hidden Core
# round's start (SH_HC_BRANCH, all six), then formal_stats.py; timings in meta.json.
#   A natural   natural bans; the net picks its core group (SH_CORE_CHOICE=model)                         seeds 9,700,000 +
#   B keyban    莱塔尼亚 萨尔贡 (cores, SH_CORE_BAN_W) and 奥术 精准 远见 奇迹 聚合 灵巧 (SH_BAN_W) banned with weight 5, the
#               other bonds 1; core group 0 (so 莱塔尼亚 is banned in ~90% of the games)                    seeds 9,800,000 +
#   C keyban+choice  the six non-core key bonds banned with weight 5 as in B, but the net picks its core group (the real game
#               lets a player choose the group whatever add-ons are banned); B's seeds, so the non-core bans are B's own
#               (SH_BAN_W draws from the seed alone) and C − B = what the core choice is worth        seeds 9,800,000 +
#   F fixed     natural bans, always core group 0 (SH_CORE_CHOICE unset); A's seeds, so A − F = what the free choice is worth
#               under natural bans (2026-12-19; not in the default RUNS)                                  seeds 9,700,000 +
# RUNS="A B C" (default) picks the runs; meta.json keeps the timings of earlier runs in the same out dir.
# usage: bash formal_test.sh <net> <tag> [games=1000] [jobs=10]
#   <net> an exported net (models/<name> + <name>.json) or a ppo_attn .pt (exported here; needs torch)
#   game setup: the repository's env.sh (SH_BIN, GENRS, PY and every env.sh variable can be set before)
#   out: FORMAL_OUT, default <repo>/runs/formal/<tag>/
#   → <out>/{A,B}/run (SH_LITE=1: games.json + the small arrays), <out>/{A,B}.json (formal_stats.py), <out>/meta.json
# Needs an sh_env with SH_CORE_CHOICE / SH_CORE_BAN_W / SH_HC_BRANCH / SH_LITE (≥ the commit that added SH_LITE).
set -uo pipefail
NET=$1; TAG=$2; GAMES=${3:-1000}
case $NET in /*) ;; *) NET=$PWD/$NET ;; esac   # sh_env runs in econ/full
FULL=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$FULL/../../.." && pwd)
WHERE=${FORMAL_WHERE:-local}; export GENRS=${GENRS:-$ROOT/models/placement-v0.3.0.genrs}
source "$ROOT/env.sh"; OUT=${FORMAL_OUT:-$ROOT/runs/formal/$TAG}; PYS=${PY:-python3}; JOBS=${4:-10}
mkdir -p $OUT; OUT=$(cd "$OUT" && pwd)
if [[ "$NET" == *.pt ]]; then $PYS $FULL/attn/export.py "$NET" $OUT/net > $OUT/export.log && NET=$OUT/net; fi
# a net with the layer-plan or swap inputs ("lay" / "swap" in its .json; econ-v0.4.0 is the first) gets their switches and the mode's layer table
# (scripts/plan_env.sh), unless the caller has set them. ECON_STAKE_TAB: another table; ECON_GEN_RS_NORMAL: another placement model for the normal rounds.
# ECON_LAYOUT_TRIAL=10:1:0.1 (unset = off): the final layout of a normal round is tried in battles first (engine/src/trial.rs; recorded in meta.json as trial).
# ECON_LAYOUT_SEARCH=80:3:6:16:4 (unset = off): it is improved by several hundred battles (engine/src/search.rs; recorded as search; minutes of CPU time a match).
if [ -z "${ECON_LAYOUT_CHOICE+x}${ECON_SWAP+x}" ] && $PYS -c 'import json, sys; d = json.load(open(sys.argv[1])); sys.exit(not (d.get("lay") or d.get("swap")))' "$NET.json"; then
  source "$ROOT/scripts/plan_env.sh" "$GENRS" "${ECON_GEN_RS_NORMAL:-$GENRS}" "${ECON_STAKE_TAB:-$LAYER_TAB}" || exit 1
fi
unset SH_BAN_W SH_CORE_BAN_W SH_CORE_GROUP SH_CORE_CHOICE ECON_DYNBAN ECON_DYNBAN_FILE ECON_GEN_SEARCH SH_TOK
# FORMAL_GEN_SEARCH=K:M: a side test with leader-field placement search (not the standard; ECON_GEN_SEARCH_DIY=1 searches boards
# with a 自选 piece too). ECON_DIY_TIERS (2026-12-09; empty = tiers 5 and 6): 选择自编 brings tier 5 only by default.
[ -n "${FORMAL_GEN_SEARCH:-}" ] && export ECON_GEN_SEARCH=$FORMAL_GEN_SEARCH
export ECON_DIY_TIERS=${ECON_DIY_TIERS-5}
# ECON_NO_ITEM_SELL=1 (2026-12-07, stronghold-rs dd0dae4): no sell candidates for items (the game refuses them; the net had used
# them as a pass). On by default since T4 trains with it; ECON_NO_ITEM_SELL=0 gives the earlier candidate set (reports up to T4 i39).
# ECON_OFFER_WAIT=1 (2026-12-07, stronghold-rs ≥ a7a534b): a reward offer with a full 整备区 waits while the
# seat makes room, as in the game, instead of being dropped (~2 % of games lost a tier-5/6 reward). On by default since T4
# resumes with it; ECON_OFFER_WAIT=0 gives the earlier behaviour (reports up to T4 i197). Older binaries ignore it.
export ECON_OFFER_WAIT=${ECON_OFFER_WAIT:-1}
# SH_ITEM_ROW=1 (2026-12-12, stronghold-rs ≥ d0f7831): items equip only from the
# 整备区 and the 5-slot equipment row, as the real game (not from the overflow queue past it). On by default since T5 trains with it
# (from iteration ~976); =0 gives the earlier rule (reports up to T5 i969). ECON_ITEM_DESTROY=1 adds 销毁 as a candidate; it was
# turned off again the same evening, so it is off unless set. Older binaries ignore both.
export SH_ITEM_ROW=${SH_ITEM_ROW:-1} ECON_ITEM_DESTROY=${ECON_ITEM_DESTROY:-0}
# ECON_GEN_SCORER=<export_scorer_rs.py bundle> (2026-12-13, stronghold-rs ≥ 965d3e1): a scorer trained on the
# ECON_GEN_LABEL candidates picks each normal round's layout among the generator's proposals (leader rounds keep the greedy);
# off unless set, and recorded in meta.json (scorer, scorer_k); ECON_GEN_RS_NORMAL likewise.
# ECON_OFFER_FEAT=1 + ECON_MERGE_FEAT=1 (2026-12-13, stronghold-rs ≥ 2473f42): the inputs
# T5 trains with from iteration 1022 (a waiting offer's contents; where a 拟态物质 completes a merge). On by default. A net from
# before i1022 has untrained weights on those columns: zero them first (attn/zero_inputs.py <net> <out>; its games are then the
# same with the inputs on or off) or run with both =0. SH_ITEM_W (more 拟态物质) is training-only and never set here.
export ECON_OFFER_FEAT=${ECON_OFFER_FEAT:-1} ECON_MERGE_FEAT=${ECON_MERGE_FEAT:-1}
unset SH_ITEM_W
# SH_COCOON_FIX, SH_DEV_FIXES, SH_LIVE_LAYERS and SH_REAL_FIXES act only in a build with --features audit-switches; the standard
# build fixes them all on. The solo wave speed is the one rule both builds switch: -solomove below (or SH_SOLO_MOVE=0 in the
# standard build) keeps the ×1.3. The values are still exported for the metadata and for audit builds.
# SH_COCOON_FIX=1 + SH_NO_AUTOSELL=1 (2026-12-13, stronghold-rs ≥ cf68978 / 42e0f65): 假想敌·茧's dodge only the first
# time its HP falls below each threshold (upstream #1094; before, the dodge never ended once below 75 %: T5 i1099 A +1.2 / B +5.9
# six-core with the fix), and no automatic sale of the weakest 整备区 piece when the 整备区 is full at the prep end (the real game
# has no such rule). On by default from T5 i1199's re-test on; =0 gives the earlier rules (reports up to T5 i1199).
export SH_COCOON_FIX=${SH_COCOON_FIX:-1} SH_NO_AUTOSELL=${SH_NO_AUTOSELL:-1}
# SH_DEV_FIXES=all (2026-12-14, stronghold-rs ≥ e89f6ba): every upstream port of the 12-13 audit
# (28 fixes; move speed stays ×1.3, which is not a SH_DEV_FIXES item). Set SH_DEV_FIXES= (empty) for the old engine behaviour.
export SH_DEV_FIXES=${SH_DEV_FIXES-all}
# SH_OFFER_LOCK=1 + SH_LIVE_LAYERS=all (2026-12-14, a step-by-step comparison with official-game matches, to align the training
# env with the real game; stronghold-rs ≥ 10fa2c7): a reward offer waiting for room keeps the shop bar (no buy / refresh / level /
# freeze), and 维娜·维多利亚's distinct-tier count + the real order of 休整期结束时 traits (checked on 3343 real prep steps). =0 /
# empty: before.
export SH_OFFER_LOCK=${SH_OFFER_LOCK-1} SH_LIVE_LAYERS=${SH_LIVE_LAYERS-all}
# SH_REAL_FIXES=all (2026-12-15, after a check of the remake's leader kits against the game data; stronghold-rs ≥ 2f522a3): 鳍 storm /
# chain decay / charge reset, 矩兽 【非命】 block + no cut on true damage, 胄 shell zone, summons scaled by their own key — the
# training rules from T5 i1326 on. SH_REAL_FIXES= (empty) for the earlier engine behaviour.
# 2026-12-21: all,-solomove — solo enemies (waves, leaders and their mid-fight summons) keep the ×1.3 move speed from round 3 the
# models are trained with (the real game has none; =all drops it).
export SH_REAL_FIXES=${SH_REAL_FIXES-all,-solomove}
# SH_MAP_FEAT=1 (2026-12-15; stronghold-rs ≥ map-tok): the map inputs (the stage, its special tiles: attn/DESIGN.md). Off unless set:
# on for a net trained with it (T5 after its resume with the switch); a net from before has untrained weights on unit columns
# 23–31 (attn/zero_inputs.py <net> <out> fproj:55,56,57,58,59,60,61,62,63 makes its games the same with the switch on or off).
# Recorded in meta.json (map_feat).
# SH_ENEMY_BUFFS (2026-12-09, stronghold-rs ≥ the commit that added it): the official game's 规程20 enemy buffs
# per round (econ/full/enemy_buffs_single20.json), not the remake's weaker table. On by default
# since T5 trains with it; SH_ENEMY_BUFFS= (empty) gives the remake's table (reports up to T4 i349 / T4h i349).
if [ -z "${SH_ENEMY_BUFFS+x}" ]; then export SH_ENEMY_BUFFS=$FULL/enemy_buffs_single20.json; fi
export ECON_NO_ITEM_SELL=${ECON_NO_ITEM_SELL:-1} SH_BOSSES=1 SH_LITE=1 ECON_EVAL_GREEDY=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export SH_HC_BRANCH="boss_8:0.1666667,boss_9:0.1666667,boss_10:0.1666667,boss_14:0.1666667,boss_15:0.1666667,boss_16:0.1666665"
echo "formal test $TAG on $WHERE: net=$NET games=$GAMES jobs=$JOBS bin=$SH_BIN gen=$GENRS $(date)"
T0=$(date +%s)
run() {   # run <A|B> <seed0> [VAR=value …]
  local k=$1 s=$2; shift 2; mkdir -p $OUT/$k; local t=$(date +%s)
  (cd $FULL && env "$@" $SH_BIN $OUT/$k/run policy $GAMES $s $NET 1 $JOBS > $OUT/$k/env.log 2> $OUT/$k/env.err)
  local rc=$?; eval "SEC_$k=$(( $(date +%s) - t ))"; echo "run $k rc=$rc $(( $(date +%s) - t )) s: $(tail -1 $OUT/$k/env.log | cut -c1-220)"
}
KEYW="arcaneShip:5,preciShip:5,visiShip:5,miraShip:5,docShip:5,skillfulShip:5"
RUNS=${RUNS:-"A B C"}
for k in $RUNS; do case $k in
  A) run A 9700000 SH_CORE_CHOICE=model ;;
  F) run F 9700000 ;;
  B) run B 9800000 SH_CORE_BAN_W="lethaniaShip:5,sargonShip:5" SH_BAN_W="$KEYW" ;;
  C) run C 9800000 SH_CORE_CHOICE=model SH_BAN_W="$KEYW" ;;
  *) echo "unknown run $k" ;;
esac; done
t=$(date +%s)
for k in $RUNS; do OMP_NUM_THREADS=4 $PYS $FULL/formal/formal_stats.py $OUT/$k/run > $OUT/$k.json || echo "stats $k failed"; done
SEC_STATS=$(( $(date +%s) - t )); TOTAL=$(( $(date +%s) - T0 ))
CODE=$( (cd $FULL && git log -1 --format=%h 2>/dev/null) || true)
SECS=""; for k in $RUNS; do v=SEC_$k; SECS="$SECS\"$k\":${!v},"; done
# meta.json: this call's settings and timings over those of earlier calls in the same dir (sec per run kept)
$PYS - "$OUT/meta.json" <<PYEOF
import json, os, sys
p = sys.argv[1]; m = json.load(open(p)) if os.path.exists(p) else {}
sec = m.get('sec', {}); sec.update({${SECS}"stats": $SEC_STATS}); sec['total'] = sum(v for k, v in sec.items() if k in ('A', 'B', 'C', 'F', 'stats'))
m.update({"tag": "$TAG", "where": "$WHERE", "host": "$(hostname -s)", "net": "$NET", "games": $GAMES, "jobs": $JOBS, "bin": "$SH_BIN", "gen": "$GENRS", "gen_normal": "${ECON_GEN_RS_NORMAL:-}", "layer_table": "${ECON_STAKE_TAB:-}", "trial": "${ECON_LAYOUT_TRIAL:-}", "search": "${ECON_LAYOUT_SEARCH:-}", "scorer": "${ECON_GEN_SCORER:-}", "cocoon_fix": "${SH_COCOON_FIX:-}", "no_autosell": "${SH_NO_AUTOSELL:-}", "dev_fixes": "${SH_DEV_FIXES:-}", "offer_lock": "${SH_OFFER_LOCK:-}", "live_layers": "${SH_LIVE_LAYERS:-}", "hc_branch": "${SH_HC_BRANCH:-}", "scorer_k": "${ECON_GEN_SCORER_K:-}", "enemy_buffs": "${SH_ENEMY_BUFFS}", "infer_sock": "${ECON_INFER_SOCK:-}", "gen_search": "${ECON_GEN_SEARCH:-}", "gen_search_diy": "${ECON_GEN_SEARCH_DIY:-}", "diy_tiers": "${ECON_DIY_TIERS:-}", "item_row": "${SH_ITEM_ROW:-}", "item_destroy": "${ECON_ITEM_DESTROY:-}", "offer_feat": "${ECON_OFFER_FEAT:-}", "merge_feat": "${ECON_MERGE_FEAT:-}", "map_feat": "${SH_MAP_FEAT:-}", "real_fixes": "${SH_REAL_FIXES:-}", "solo_move": "${SH_SOLO_MOVE:-}", "rl": "$CODE", "date": "$(date '+%F %T')", "sec": sec})
m.setdefault('runs', {}).update({k: "$(date '+%F %T')" for k in "$RUNS".split()})
json.dump(m, open(p, 'w'), ensure_ascii=False); print(json.dumps(m, ensure_ascii=False))
PYEOF
echo "formal test $TAG ($RUNS) done in $TOTAL s"
