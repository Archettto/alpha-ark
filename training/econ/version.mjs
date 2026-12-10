// The game-data version the economy code runs on (2026-12-02, 规程 V3_1_1 balance update): ECON_VERSION, default
// act3autochess@V3_1 — every path and every output exactly as before. Version-bound tables (operator-keyed: cycle_dps2.json,
// zones.json, rates*.json, loadout.json, full/vocab.json): V3_1 reads them where they always were (econ/…); another version
// reads the same file names under econ/versions/<tag>/ (econ/versions/build_version.mjs remaps them from the V3_1 ones by
// charId). The Python side is version.py (same variable, same layout).
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const ECON = fileURLToPath(new URL('.', import.meta.url));
export const BASE_VERSION = 'act3autochess@V3_1';
export const VERSION = process.env.ECON_VERSION || BASE_VERSION;
export const IS_BASE = VERSION === BASE_VERSION;
/** Stronghold-Protocol data/versions/<slug> (act3autochess-v3_1_1) */
export const SLUG = VERSION.replace('@', '-').toLowerCase();
/** v3_1_1 */
export const TAG = (VERSION.split('@')[1] || VERSION).toLowerCase();
/** root of the version's econ tables: econ/ for V3_1, econ/versions/<tag>/ otherwise */
export const ROOT = IS_BASE ? ECON : `${ECON}versions/${TAG}/`;
/** a version-bound econ table (name relative to econ/, e.g. 'zones.json', 'full/vocab.json'); another version's table must exist */
export function econPath(name) {
  const p = `${ROOT}${name}`;
  if (!IS_BASE && !fs.existsSync(p)) throw new Error(`ECON_VERSION ${VERSION}: missing ${p} (node econ/versions/build_version.mjs ${VERSION})`);
  return p;
}
