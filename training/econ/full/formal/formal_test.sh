#!/bin/bash
# The formal test (2026-12-06; README.md): two greedy runs of GAMES games, every hidden core fought from the Hidden Core
# round's start (SH_HC_BRANCH, all six), then formal_stats.py; timings in meta.json.
#   A natural   natural bans; the net picks its core group (SH_CORE_CHOICE=model)                         seeds 9,700,000 +
#   B keyban    莱塔尼亚 萨尔贡 (cores, SH_CORE_BAN_W) and 奥术 精准 远见 奇迹 聚合 灵巧 (SH_BAN_W) banned with weight 5, the
#               other bonds 1; core group 0 (so 莱塔尼亚 is banned in ~90% of the games)                    seeds 9,800,000 +
#   C keyban+choice  the six non-core key bonds banned with weight 5 as in B, but the net picks its core group (the real game
#               lets a player choose the group whatever add-ons are banned); B's seeds, so the non-core bans are B's own
#               (SH_BAN_W draws from the seed alone) and C − B = what the core choice is worth        seeds 9,800,000 +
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
WHERE=${FORMAL_WHERE:-local}; export GENRS=${GENRS:-$ROOT/models/placement-v0.1.0.genrs}
source "$ROOT/env.sh"; OUT=${FORMAL_OUT:-$ROOT/runs/formal/$TAG}; PYS=${PY:-python3}; JOBS=${4:-10}
mkdir -p $OUT; OUT=$(cd "$OUT" && pwd)
if [[ "$NET" == *.pt ]]; then $PYS $FULL/attn/export.py "$NET" $OUT/net > $OUT/export.log && NET=$OUT/net; fi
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
sec = m.get('sec', {}); sec.update({${SECS}"stats": $SEC_STATS}); sec['total'] = sum(v for k, v in sec.items() if k in ('A', 'B', 'C', 'stats'))
m.update({"tag": "$TAG", "where": "$WHERE", "host": "$(hostname -s)", "net": "$NET", "games": $GAMES, "jobs": $JOBS, "bin": "$SH_BIN", "gen": "$GENRS", "enemy_buffs": "${SH_ENEMY_BUFFS}", "infer_sock": "${ECON_INFER_SOCK:-}", "gen_search": "${ECON_GEN_SEARCH:-}", "gen_search_diy": "${ECON_GEN_SEARCH_DIY:-}", "diy_tiers": "${ECON_DIY_TIERS:-}", "rl": "$CODE", "date": "$(date '+%F %T')", "sec": sec})
m.setdefault('runs', {}).update({k: "$(date '+%F %T')" for k in "$RUNS".split()})
json.dump(m, open(p, 'w'), ensure_ascii=False); print(json.dumps(m, ensure_ascii=False))
PYEOF
echo "formal test $TAG ($RUNS) done in $TOTAL s"
