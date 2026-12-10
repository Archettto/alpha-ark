#!/bin/sh
# Synthetic differential check of content items: sim_cov emits the battles, synth_ref.mjs runs them in JS, sim_check compares.
#   tools/synth_check.sh <mode chess|default|enemy|item|bond|band|mark|choice> <substring> [<substring> …]   (run from the repo root; uses ./scratch/syn)
# SIMDATA / TPL / TPL_LINE override the data and the template rehearsal (default: the main checkout's scratch); COV_ARGS (or
# SIMCOV_ARGS) passes extra sim_cov options (e.g. COV_ARGS="--bond-tier 1 --bond-count 3 --bond-layers 0", --bond-inactive).
MAIN=$(cd "$(dirname "$0")/.." && pwd)
SIMDATA=${SIMDATA:-$MAIN/scratch/simdata.json}; TPL=${TPL:-$MAIN/scratch/sb/battles/9300010.jsonl}; TPL_LINE=${TPL_LINE:-9}
mode=$1; shift
rm -rf scratch/syn && mkdir -p scratch/syn/ref
for o in "$@"; do ./target/release/sim_cov "$SIMDATA" "$TPL" --line "$TPL_LINE" --mode "$mode" --only "$o" ${HPMUL:+--hpmul $HPMUL} $COV_ARGS $SIMCOV_ARGS --emit scratch/syn/tmp.jsonl >/dev/null; cat scratch/syn/tmp.jsonl >> scratch/syn/specs.jsonl; done
node tools/synth_ref.mjs scratch/syn/specs.jsonl scratch/syn/ref/x.jsonl --version act3autochess@V3_1
python3 - <<'PY'
import json
for i,l in enumerate(open('scratch/syn/specs.jsonl')): print(i, json.loads(l)['name'])
PY
./target/release/sim_check "$SIMDATA" scratch/syn/ref --all
