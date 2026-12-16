#!/bin/bash
# 联合模拟 (终极模拟) training in turns on one GPU: a placement-generator block (training/train/gen/rl_gen.py, the normalised placement
# objective, 70 % co-op positions), then an economy block (training/econ/full/attn/ppo_attn.py --coop-nets, the four per-strategy
# nets), then the generator again … Each block starts from where its side stopped and uses the other side's latest model: the
# economy block lays out with the generator's last final.genrs (ECON_GEN_RS); the generator block plays its co-op positions and
# evaluations with the economy block's last exports (ECON_COOP_NETS). Run in WSL from the repository.
#
#   scripts/coop_alt.sh start [blocks]   start the driver in the background (default 6 economy + 6 generator blocks); a generator
#                                        block already running (its pid file) is waited for, then the turn order continues
#   scripts/coop_alt.sh status           the driver's phase and the last lines of its log
#   scripts/coop_alt.sh stop             end after the running block (its stop file: it saves and exports first)
#   python3 training/econ/full/attn/coop_watch.py runs/coop_alt --follow     the live numbers of both sides
#
# Settings (env): ALT (runs/coop_alt), GEN_NAME (coop1: runs/gen/<name>), GEN_HOURS / ECON_HOURS (3.5 each), GAMES (800 matches per
# economy iteration), JOBS (14), EVAL_GAMES (100) / EVAL_EVERY (5). The economy rollouts live in RAM (/dev/shm/ppo_econ, deleted
# once loaded; on the GPU: ECON_GPU_ROLL=1); the generator keeps its per-iteration data in /dev/shm/rl_gen_<name>.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
ALT=${ALT:-runs/coop_alt}; GEN_NAME=${GEN_NAME:-coop1}; GEN=runs/gen/$GEN_NAME; ECON=$ALT/econ
GEN_HOURS=${GEN_HOURS:-3.5}; ECON_HOURS=${ECON_HOURS:-3.5}; GAMES=${GAMES:-800}; JOBS=${JOBS:-14}
EVAL_GAMES=${EVAL_GAMES:-100}; EVAL_EVERY=${EVAL_EVERY:-5}
BANDS="band_bonus band_fund band_amiya band_takecare"
mkdir -p "$ALT" "$GEN" "$ECON"
[ -e "$ALT/gen" ] || ln -s "$ROOT/$GEN" "$ALT/gen"
log() { echo "$(date '+%F %T') $*" >> "$ALT/driver.log"; }
phase() { echo "$*" > "$ALT/phase"; log "$*"; }

# the economy nets of the last economy block, on disk (the trainer's exports live in RAM): band=<export>,…
econ_nets() {
    local s="" b
    for b in $BANDS; do [ -f "$ECON/$b/latest" ] || return 1; s="$s${s:+,}$b=$ROOT/$ECON/$b/latest"; done
    echo "$s"
}

gen_block() {   # $1 = block number
    local nets; nets=$(econ_nets) || nets=""
    phase "gen block $1 (${GEN_HOURS} h)${nets:+ with the economy nets of the last block}"
    rm -f "$GEN/STOP"
    ( unset ECON_MODE; source scripts/coop_env.sh
      [ -n "$nets" ] && export ECON_COOP_NETS="$nets"
      TMP=/dev/shm/rl_gen_$GEN_NAME; mkdir -p "$TMP"
      exec nice -n 5 python training/train/gen/rl_gen.py --sh-env "$BIN" --net models/econ-v0.3.0 --init models/placement-v0.1.0.pt --out "$GEN" --resume 1 --tmp "$TMP" \
        --obj norm --mu training/train/gen/mu_v0.3.0.json \
        --real 1 --gen 1 --diy 1 --prep-end 1 --pn 0.4 --hardban 0.3 \
        --B 64 --K 16 --seeds 4 --threads 6 --cap 3000 --refill 512 \
        --coop-frac 0.7 --coop-threads 9 --coop-cap 1500 --coop-refill 400 --coop-pn 0.5 --coop-seeds 2 \
        --hold-mix 128 --hold-boss 32 --coop-hold 128 --hold-every 100 --hold-seeds 16 --coop-hold-seeds 4 \
        --coop-eval-every 200 --coop-eval-games 100 --coop-eval-jobs 3 \
        --save-every 50 --keep-every 0 --records 0 --max-eval-mb 9000 --max-rss-gb 8 --min-avail-gb 3 --memfrac 0.4 \
        --coop-set ECON_CMD_CAND=1 --max-hours "$GEN_HOURS" --export-final 1 ) >> "$GEN/train.log" 2>&1
    log "gen block $1 ended (exit $?), final.genrs $(stat -c %y "$GEN/final.genrs" 2>/dev/null)"
}

econ_block() {   # $1 = block number
    [ -f "$GEN/final.genrs" ] || { log "no $GEN/final.genrs: the economy block needs a generator block first"; return 1; }
    phase "econ block $1 (${ECON_HOURS} h, $GAMES matches per iteration) with $GEN/final.genrs"
    rm -f "$ECON/stop"
    ( export ECON_MODE=mode_multi_abyss; source scripts/coop_env.sh
      export ECON_GEN_RS=$ROOT/$GEN/final.genrs ECON_CMD_CAND=1 ECON_SH_ENV=$BIN
      export ECON_GPU_ROLL=1 ECON_ROLL_TMP=/dev/shm/ppo_econ ECON_ROLL_RM=1 ECON_SAVE_EVERY=5 ECON_EVAL_GAMES=$EVAL_GAMES ECON_EVAL_EVERY=$EVAL_EVERY
      python training/econ/full/attn/ppo_attn.py --mode multi_abyss --coop-nets models/econ-v0.3.0.pt "$ECON" 100000 "$GAMES" "$JOBS" ) >> "$ECON/train.log" 2>&1 &
    local pid=$!; echo $pid > "$ECON/pid"
    local end=$(( $(date +%s) + $(python3 -c "print(int(float('$ECON_HOURS') * 3600))") ))
    while kill -0 $pid 2>/dev/null; do
        if [ "$(date +%s)" -ge "$end" ] || [ -f "$ALT/STOP" ]; then [ -f "$ECON/stop" ] || { touch "$ECON/stop"; log "econ block $1: time is up, stopping after this iteration"; }; fi
        sleep 30
    done
    wait $pid; log "econ block $1 ended (exit $?)"
    # the block's last nets, from RAM to disk (the next generator block plays with them)
    local b; for b in $BANDS; do
        if [ -f "/dev/shm/ppo_econ/${b}_cur" ]; then mkdir -p "$ECON/$b"; cp "/dev/shm/ppo_econ/${b}_cur" "$ECON/$b/latest"; cp "/dev/shm/ppo_econ/${b}_cur.json" "$ECON/$b/latest.json"; fi
    done
}

driver() {
    local n=$1 k
    echo $$ > "$ALT/driver.pid"; log "driver start: $n blocks per side"
    if [ -f "$GEN/pid" ] && kill -0 "$(cat "$GEN/pid")" 2>/dev/null; then
        phase "waiting for the running gen block (pid $(cat "$GEN/pid"))"
        while kill -0 "$(cat "$GEN/pid")" 2>/dev/null; do [ -f "$ALT/STOP" ] && touch "$GEN/STOP"; sleep 30; done
        log "the running gen block ended"
    elif [ ! -f "$GEN/final.genrs" ]; then gen_block 0
    fi
    for k in $(seq 1 "$n"); do
        [ -f "$ALT/STOP" ] && break; econ_block "$k" || break
        [ -f "$ALT/STOP" ] && break; gen_block "$k"
    done
    phase "done"; rm -f "$ALT/STOP" "$ALT/driver.pid"
}

case "${1:-}" in
    start)
        if [ -f "$ALT/driver.pid" ] && kill -0 "$(cat "$ALT/driver.pid")" 2>/dev/null; then echo "already running (pid $(cat "$ALT/driver.pid"))"; exit 1; fi
        rm -f "$ALT/STOP"
        nohup "$0" _driver "${2:-6}" > /dev/null 2>&1 &
        sleep 1; echo "started (pid $(cat "$ALT/driver.pid" 2>/dev/null)); log $ALT/driver.log" ;;
    _driver) driver "${2:-6}" ;;
    status)
        echo "phase: $(cat "$ALT/phase" 2>/dev/null)"; tail -5 "$ALT/driver.log" 2>/dev/null ;;
    stop)
        touch "$ALT/STOP"; [ -d "$GEN" ] && touch "$GEN/STOP"; touch "$ECON/stop"
        echo "stopping after the running block (it saves and exports first)" ;;
    *) sed -n '2,20p' "$0" ;;
esac
