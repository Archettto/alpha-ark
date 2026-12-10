#!/bin/bash
# Fetch the upstream remake (Stronghold-Protocol, GPL-3.0-or-later) into third_party/Stronghold-Protocol at the pinned
# commit (data/upstream.env) and apply this project's changes to it (data/sp-data.patch, data/sp-code.patch).
#   scripts/fetch_upstream.sh [--garrisonfarm]   SP_URL=<url or local clone> overrides the clone source;
#   --garrisonfarm also clones GarrisonFarm (only the JS reference env needs it) into third_party/GarrisonFarm at GF_COMMIT
# Idempotent: a checkout already at the pinned commit with both patches applied is left alone; otherwise it is reset to
# the pinned commit (local changes inside third_party/Stronghold-Protocol are discarded) and the patches are applied.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
URL_OVERRIDE=${SP_URL:-}
WANT_GF=0; [ "${1:-}" = "--garrisonfarm" ] && WANT_GF=1
fetch_gf() {
  [ $WANT_GF = 1 ] || return 0
  local G=$ROOT/third_party/GarrisonFarm
  [ -d "$G/.git" ] || git clone --no-checkout "$GF_URL" "$G"
  git -C "$G" cat-file -e "$GF_COMMIT^{commit}" 2>/dev/null || git -C "$G" fetch origin
  git -C "$G" -c advice.detachedHead=false checkout -q -f --detach "$GF_COMMIT"
  echo "third_party/GarrisonFarm: $GF_COMMIT"
}
trap fetch_gf EXIT
source "$ROOT/data/upstream.env"
URL=${URL_OVERRIDE:-$SP_URL}
DST=$ROOT/third_party/Stronghold-Protocol
PATCHES=()
for p in sp-data.patch sp-code.patch; do [ -f "$ROOT/data/$p" ] && PATCHES+=("$ROOT/data/$p"); done

if [ ! -d "$DST/.git" ]; then
  mkdir -p "$ROOT/third_party"
  git clone --no-checkout "$URL" "$DST"
fi
if ! git -C "$DST" cat-file -e "$SP_COMMIT^{commit}" 2>/dev/null; then git -C "$DST" fetch origin; fi

if [ "$(git -C "$DST" rev-parse HEAD 2>/dev/null || true)" = "$SP_COMMIT" ] && git -C "$DST" apply --reverse --check "${PATCHES[@]}" 2>/dev/null; then
  echo "third_party/Stronghold-Protocol: already at $SP_COMMIT with the patches applied"
  exit 0
fi
git -C "$DST" -c advice.detachedHead=false checkout -q -f --detach "$SP_COMMIT"
git -C "$DST" reset -q --hard "$SP_COMMIT"
git -C "$DST" clean -q -fd
for p in "${PATCHES[@]}"; do git -C "$DST" apply --whitespace=nowarn "$p"; echo "applied $(basename "$p")"; done
echo "third_party/Stronghold-Protocol: $SP_COMMIT + ${#PATCHES[@]} patch(es)"
