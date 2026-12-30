# The game setup of the evaluation (and of the training runs): source <repo>/env.sh
# Paths are relative to this repository; each one can be overridden by setting it before sourcing.
#   data/                   generated runtime data (simdata, loadout, the 选择自编 pool)
#   engine/                 the Rust env (cargo build --release --bin sh_env) and its tables / 自选 files
#   models/                 downloaded weights: the economy net (NET, + NET.json), the placement generator (*.genrs) and the layer tables (LAYER_TAB)
#   third_party/Stronghold-Protocol   the upstream remake with data/sp-*.patch applied (scripts/fetch_upstream.sh)
SH_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export SP_REPO=${SP_REPO:-$SH_ROOT/third_party/Stronghold-Protocol} ECON_VERSION=act3autochess@V3_1_1 PYTHONUNBUFFERED=1
export ECON_REAL=1 ECON_REAL_PICK=all ECON_PHI=0 ECON_SALT=0 ECON_NOHUNT=1 ECON_PICK_METRIC=mean
export ECON_REAL_RW=1 ECON_COMP=0 ECON_REAL_TB_MODE=linear ECON_REAL_TB_FA=0.5 ECON_REAL_TB_HC=0.5
export ECON_DIY=1 ECON_DIY_POOL=$SH_ROOT/data/pool/diy_pool.json SH_DIY=$SH_ROOT/engine/diy_v3_1_1.json ECON_MORPHFEAT=1 ECON_LINEUP14=1
export SH_TABLES=$SH_ROOT/engine/tables_v3_1_1.json SH_LOADOUT=$SH_ROOT/data/loadout_v3_1_1.json
export ECON_POTENTIAL=1 ECON_CULTIVATE="6=3,*=0" SH_SIMDATA=$SH_ROOT/data/simdata_v3_1_1_diy_p1.json
export ECON_GEN_RS=${GENRS:-$SH_ROOT/models/placement-v0.3.0.genrs} ECON_GEN_MODE=b; unset ECON_GEN
# the mode: ECON_MODE=mode_single_20 (default, 规程 20 solo) or mode_multi_abyss (联合模拟 终极模拟: four seats played by the net,
# engine/src/coop.rs) — the co-op mode takes its boss rules (SH_BOSSRULES) and the official 终极模拟 enemy buffs
export ECON_MODE=${ECON_MODE:-mode_single_20}
if [ "$ECON_MODE" = mode_multi_abyss ]; then export SH_BOSSRULES=${SH_BOSSRULES:-$SH_ROOT/data/bossrules_mode_multi_abyss.json}; BUFFS=multi_abyss; else BUFFS=single20; fi
# the layer table of the mode, for the nets that read one (econ-v0.4.0): solo and co-op have their own
if [ "$ECON_MODE" = mode_multi_abyss ]; then LAYER_TAB=$SH_ROOT/models/layer-table-coop-v0.4.0.json; else LAYER_TAB=$SH_ROOT/models/layer-table-solo-v0.4.0.json; fi
# the official per-round enemy buffs of the mode (SH_ENEMY_BUFFS= empty: the remake's own table); 选择自编 offers tier 5 only
# (ECON_DIY_TIERS= empty: tiers 5 and 6)
export SH_ENEMY_BUFFS=${SH_ENEMY_BUFFS-$SH_ROOT/training/econ/full/enemy_buffs_$BUFFS.json} ECON_DIY_TIERS=${ECON_DIY_TIERS-5}
# Keep the release evaluation mask. Set SH_EQUIP_BAN= to allow 投机骰子 (a mandatory command draft).
# ECON_CMD_CAND=1 enables active commands. See engine/STRATEGIES.md for solo training with custom bans.
export SH_EQUIP_BAN=${SH_EQUIP_BAN-chess_item_5_06:chess_}
# econ-v0.4.0 needs more switches and the layer table: source scripts/plan_env.sh "$ECON_GEN_RS" "$LAYER_TAB" after this file (formal_test.sh does it by
# itself); older nets run without them. econ-v0.3.x reads the map inputs: run it with SH_MAP_FEAT=1 (v0.2.0 and older nets without). The rule switches (SH_ITEM_ROW,
# SH_DEV_FIXES, SH_REAL_FIXES, …) get their defaults in training/econ/full/formal/formal_test.sh.
SH_BIN=${SH_BIN:-$SH_ROOT/engine/target/release/sh_env}
NET=${NET:-$SH_ROOT/models/econ-v0.4.0}
