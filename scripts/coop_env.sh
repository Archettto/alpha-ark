# sourced by scripts/coop_alt.sh: the training environment in WSL — Rust / node / the ROCm torch venv, the GPU bridge, env.sh and the
# formal rule switches (README: 训练环境与复刻版默认规则的不同). VENV overrides the venv (default ~/rlq/.venv).
source ~/.cargo/env 2>/dev/null; export PATH=$HOME/opt/node/bin:$PATH
. "${VENV:-$HOME/rlq/.venv}/bin/activate"
export HSA_ENABLE_DXG_DETECTION=1   # ROCm 7.2.x on WSL through librocdxg
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source env.sh
export SH_MAP_FEAT=1 ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1 ECON_OFFER_WAIT=1 SH_ITEM_ROW=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1 ECON_NO_ITEM_SELL=1
export SH_DEV_FIXES=all SH_REAL_FIXES=all,-solomove SH_COCOON_FIX=1 SH_LIVE_LAYERS=all
BIN=$PWD/engine/target/release/sh_env
