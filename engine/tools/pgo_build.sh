#!/bin/sh
# usage: tools/pgo_build.sh [net=../stronghold-rl/econ/runs/full6a_best] [games=8] [jobs=4]
# PGO build of sh_env: build an instrumented binary, run teacher2 collection games with it (default teacher params,
# ECON_HARDBAN=0.3, seed 63000000 — not the bench seed 62000000) and ${PGO_REAL_GAMES:-128} real-battle games
# (ECON_REAL=1 ECON_PHI=0, no picker, seed 64000000; the model forward weighs far more there), merge, rebuild.
# Needs `rustup component add llvm-tools` (llvm-profdata from the same LLVM as rustc). Cargo uses -j ${PGO_JOBS:-4}.
# Work dir ${PGO_DIR:-target/pgo}; result: $PGO_DIR/use/release/sh_env (output is byte-identical to the plain build).
# Extra RUSTFLAGS (e.g. target-cpu) are kept for both builds; the profile only matches the flags it was made with.
set -e
cd "$(dirname "$0")/.."
NET=${1:-../stronghold-rl/econ/runs/full6a_best}
G=${2:-8}
J=${3:-4}
mkdir -p "${PGO_DIR:-target/pgo}"
W=$(cd "${PGO_DIR:-target/pgo}" && pwd)
PD=$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-profdata
[ -x "$PD" ] || { echo "no $PD: run rustup component add llvm-tools"; exit 1; }
R=$W/run-$(date +%Y%m%d-%H%M%S)
mkdir -p "$R"
echo "[pgo] 1/3 instrumented build → $W/gen"
CARGO_TARGET_DIR=$W/gen RUSTFLAGS="${RUSTFLAGS} -Cprofile-generate=$W/gen-raw" \
  cargo build --release -j "${PGO_JOBS:-4}" --bin sh_env > "$R/build_gen.log" 2>&1 || { tail -20 "$R/build_gen.log"; exit 1; }
RG=${PGO_REAL_GAMES:-128}
echo "[pgo] 2/3 training: $G teacher games + $RG real-battle games, $J jobs, net $NET"
LLVM_PROFILE_FILE="$R/prof/sh_env-%p-%m.profraw" ECON_TEACH=1 ECON_HARDBAN=0.3 \
  "$W/gen/release/sh_env" "$R/train" policy "$G" 63000000 "$NET" 0 "$J" > "$R/train.log" 2>&1 || { tail -20 "$R/train.log"; exit 1; }
if [ "$RG" -gt 0 ]; then
  LLVM_PROFILE_FILE="$R/prof/sh_env-%p-%m.profraw" ECON_REAL=1 ECON_HARDBAN=0.3 ECON_PHI=0 \
    "$W/gen/release/sh_env" "$R/train_real" policy "$RG" 64000000 "$NET" 0 "$J" > "$R/train_real.log" 2>&1 || { tail -20 "$R/train_real.log"; exit 1; }
fi
"$PD" merge -o "$R/sh_env.profdata" "$R"/prof/*.profraw
echo "[pgo] 3/3 optimized build → $W/use (profile $R/sh_env.profdata)"
CARGO_TARGET_DIR=$W/use RUSTFLAGS="${RUSTFLAGS} -Cprofile-use=$R/sh_env.profdata" \
  cargo build --release -j "${PGO_JOBS:-4}" --bin sh_env > "$R/build_use.log" 2>&1 || { tail -20 "$R/build_use.log"; exit 1; }
echo "[pgo] done: $W/use/release/sh_env"
