// Version-bound econ tables for another data version (2026-12-02, 规程 V3_1_1), remapped from the V3_1 ones so the economy env
// (ECON_VERSION=<version>) and a remapped V3_1 policy (full/rl/remap_version.py) see every kept operator exactly as before.
//
// Operators are matched across versions by (charId, isGolden) — 12 operators changed chessId in V3_1_1 (chess_char_2_18_a was
// 矩, is 星极) — 自选 (DIY) slots and items by id. Writes econ/versions/<tag>/:
//   cycle_dps2.json  TAB: kept operators' rows under their new ids; diy:<tier>:<charId>:<elite> rows as they are; a new
//                    operator gets the element-wise mean of the rows of the same tier, elite flag and damage type (the same
//                    tier and elite flag when fewer than 3), marked `fill`
//   zones.json       kept operators under their new ids, `own` = the new bonds, the measured curve of a bond the operator left
//                    is dropped (it was measured as a member); a new operator has no row (score7: its stats' ATK and the
//                    generic member curve of each of its bonds; vocab: selfPct 0)
//   rates.json, rates_user.json, rates_skillref.json, loadout.json   keys moved to the new ids (new operators: none)
//   full/vocab.json  cands.mjs buildVocab on the new data and these tables (chessStatic recomputed: new bonds, tiers, stats),
//                    plus `hslot`: every kept operator's 64-slot board hash (encodeExtra) stays its V3_1 slot, a new one gets
//                    its index mod 64
//   map.json         what remap_version.py needs (new vocab / item / GarrisonFarm base order → V3_1 index, tiers) + the
//                    changes (added, removed, renumbered, bond changes, fills)
// The tables are V3_1 measurements under new ids: once the engine runs the new version, re-measure (ECON_VERSION=… node
// measure_dps2.mjs versions/<tag>/cycle_dps2.json; measure_zones.mjs …) and rebuild the vocab (its chessStatic reads TAB/ZON).
//
// usage: node econ/versions/build_version.mjs <version> [new data dir] [--vocab-only]   (data dir default: ECON_DATA_DIR, else
//        <SP_REPO>/data/versions/<slug>; the V3_1 side: <SP_REPO>/data/versions/act3autochess-v3_1 and econ/*.json)
//        --vocab-only: keep the version's cycle_dps2.json / zones.json (re-measured on the new engine) and rewrite only
//        full/vocab.json (chessStatic reads them) and map.json; then re-run remap_version.py
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const VOCAB_ONLY = process.argv.includes('--vocab-only');
const ARGS = process.argv.slice(2).filter((a) => a !== '--vocab-only');
const TARGET = ARGS[0] || process.env.ECON_VERSION;
delete process.env.ECON_VERSION;                                   // cands.mjs below loads the V3_1 tables
const V = await import(pathToFileURL(fileURLToPath(new URL('../version.mjs', import.meta.url))).href);
if (!TARGET || TARGET === V.BASE_VERSION) throw new Error('usage: node build_version.mjs <version other than act3autochess@V3_1> [data dir]');
const ECON = fileURLToPath(new URL('..', import.meta.url));
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const SLUG = TARGET.replace('@', '-').toLowerCase(), TAG = TARGET.split('@')[1].toLowerCase();
const NEW_DIR = ARGS[1] || process.env.ECON_DATA_DIR || `${REPO}/data/versions/${SLUG}`;
const OLD_DIR = `${REPO}/data/versions/${V.BASE_VERSION.replace('@', '-').toLowerCase()}`;
const OUT = `${ECON}versions/${TAG}/`;
const C = await import(pathToFileURL(`${ECON}full/cands.mjs`).href);

const rd = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const load = (dir) => ({ chess: rd(`${dir}/chess.json`), items: rd(`${dir}/items.json`), bonds: rd(`${dir}/bonds.json`), config: rd(`${dir}/config.json`) });
const OLD = load(OLD_DIR), NEW = load(NEW_DIR);
const vid = NEW.config?.version?.id;
if (vid !== TARGET) {   // a preview build (another partition through the V3_1 profile) keeps V3_1's id: only with an explicit dir
  if (!ARGS[1]) throw new Error(`${NEW_DIR}/config.json is version ${vid}, not ${TARGET}`);
  console.warn(`warning: ${NEW_DIR}/config.json says ${vid}; building ${TARGET} from it anyway`);
}
if (OLD.config?.version?.id !== V.BASE_VERSION) throw new Error(`${OLD_DIR} is not ${V.BASE_VERSION}`);

// ---- operator identity across versions
const keyOf = (r) => (r.isDiy || !r.charId ? `id:${r.chessId}` : `${r.charId}:${r.isGolden ? 1 : 0}`);
const index = (chess) => { const m = new Map(); for (const [id, r] of Object.entries(chess)) { const k = keyOf(r); if (m.has(k)) throw new Error(`duplicate operator key ${k}`); m.set(k, id); } return m; };
const KO = index(OLD.chess), KN = index(NEW.chess);
/** new chess id → V3_1 chess id of the same operator (null: new) */
const oldOf = new Map(Object.entries(NEW.chess).map(([id, r]) => [id, KO.get(keyOf(r)) ?? null]));
const newOf = new Map(Object.entries(OLD.chess).map(([id, r]) => [id, KN.get(keyOf(r)) ?? null]));
const nm = (r) => r.name + (r.isGolden ? '★' : '');
const added = Object.keys(NEW.chess).filter((id) => !oldOf.get(id));
const removed = Object.keys(OLD.chess).filter((id) => !newOf.get(id));
const renumbered = [...newOf].filter(([o, n]) => n && n !== o).map(([o, n]) => [o, n, nm(OLD.chess[o])]);
const bondsChanged = [...oldOf].filter(([n, o]) => o && JSON.stringify(OLD.chess[o].bonds) !== JSON.stringify(NEW.chess[n].bonds)).map(([n, o]) => [n, nm(NEW.chess[n]), OLD.chess[o].bonds, NEW.chess[n].bonds]);
const statsChanged = [...oldOf].filter(([n, o]) => o && JSON.stringify(OLD.chess[o].stats) !== JSON.stringify(NEW.chess[n].stats)).map(([n]) => [n, nm(NEW.chess[n])]);
/** move an operator-keyed table to the new ids (keys that are not chess ids, e.g. diy:…, stay) */
const remapKeys = (tab) => {
  const out = {};
  for (const [k, v] of Object.entries(tab)) {
    if (!OLD.chess[k]) { out[k] = v; continue; }
    const n = newOf.get(k); if (n) out[n] = v;
  }
  return out;
};

// ---- TAB (cycle_dps2.json)
const TAB0 = rd(`${ECON}cycle_dps2.json`), ZON0 = rd(`${ECON}zones.json`);
let TAB = { ...TAB0, ops: remapKeys(TAB0.ops) };
const meanTree = (rows) => {   // element-wise mean of numbers / arrays / objects with the same shape (other leaves: the first row's)
  const f = (xs0) => {
    const xs = xs0.filter((x) => x != null); if (!xs.length) return null;
    const x0 = xs[0];
    if (typeof x0 === 'number') return +(xs.reduce((s, x) => s + x, 0) / xs.length).toFixed(4);
    if (Array.isArray(x0)) return x0.map((_, i) => f(xs.map((x) => x[i])));
    if (typeof x0 === 'object') return Object.fromEntries(Object.keys(x0).map((k) => [k, f(xs.map((x) => x[k]))]));
    return x0;
  };
  return f(rows);
};
const fills = {};
for (const id of added) {
  const r = NEW.chess[id]; if (r.isDiy || !r.visible) continue;
  const pool = (same) => Object.entries(TAB0.ops).filter(([k, o]) => OLD.chess[k] && !k.startsWith('diy:') && !o.err && OLD.chess[k].tier === r.tier && !!OLD.chess[k].isGolden === !!r.isGolden && (!same || OLD.chess[k].dmgType === r.dmgType)).map(([, o]) => o);
  let rows = pool(true), how = `tier ${r.tier}${r.isGolden ? ' elite' : ''} ${r.dmgType}`;
  if (rows.length < 3) { rows = pool(false); how = `tier ${r.tier}${r.isGolden ? ' elite' : ''}`; }
  const m = meanTree(rows.map(({ t, weak, aspd, aps, sps }) => ({ t, weak, aspd, aps, sps })));
  const fill = `mean of ${rows.length} V3_1 rows (${how})`;
  TAB.ops[id] = { name: r.name, golden: !!r.isGolden, tier: r.tier, prof: r.profession, dmgType: r.dmgType, spot: [10, 5], ...m, fill };
  fills[id] = [nm(r), fill];
}

// ---- ZON (zones.json)
let ZON = { ...ZON0, ops: {} };
const zoneDropped = [];
for (const [k, z] of Object.entries(ZON0.ops)) {
  if (!OLD.chess[k]) { ZON.ops[k] = z; continue; }
  const n = newOf.get(k); if (!n) continue;
  const nb = NEW.chess[n].bonds || [], left = (z.own || []).filter((b) => !nb.includes(b));
  const bonds = Object.fromEntries(Object.entries(z.bonds || {}).filter(([b]) => !left.includes(b)));
  if (left.some((b) => z.bonds?.[b])) zoneDropped.push([n, nm(NEW.chess[n]), left.filter((b) => z.bonds?.[b])]);
  ZON.ops[n] = { ...z, own: [...nb], bonds };
}

// ---- the other operator-keyed tables
const opt = (f) => (fs.existsSync(`${ECON}${f}`) ? rd(`${ECON}${f}`) : null);
const tables = { 'rates.json': opt('rates.json'), 'rates_user.json': opt('rates_user.json'), 'rates_skillref.json': opt('rates_skillref.json'), 'loadout.json': opt('loadout.json') };

if (VOCAB_ONLY) { TAB = rd(`${OUT}cycle_dps2.json`); ZON = rd(`${OUT}zones.json`); }   // the version's own (re-measured) tables

// ---- vocab: the V3_1 builder must reproduce full/vocab.json, then the same builder on the new data
const VOC0 = rd(`${ECON}full/vocab.json`);
const check = C.buildVocab(OLD, TAB0, ZON0);
if (JSON.stringify(check) !== JSON.stringify(VOC0)) throw new Error('buildVocab on the V3_1 data does not reproduce full/vocab.json (tables changed since?)');
const VOC = C.buildVocab(NEW, TAB, ZON);
const oldIdx = new Map(VOC0.chess.map((id, i) => [id, i + 1]));
VOC.hslot = [0, ...VOC.chess.map((id, j) => { const o = oldOf.get(id); return o ? oldIdx.get(o) % 64 : (j + 1) % 64; })];
const hslotMoved = VOC.chess.filter((id, j) => { const o = oldOf.get(id); return o && oldIdx.get(o) % 64 !== (j + 1) % 64; }).length;

// ---- GarrisonFarm's base index (gfexec.mjs baseIndex: visible, shop-eligible base chess, sorted — gamedata.js visibleChess)
const gfBases = (chess) => Object.keys(chess).filter((id) => { const c = chess[id]; return c && c.visible && !c.isGolden && !c.isDiy && !c.isHidden && Number.isInteger(c.tier); }).sort();
const GB0 = gfBases(OLD.chess), GB = gfBases(NEW.chess);
const gb0 = new Map(GB0.map((b, i) => [b, i]));

const map = {
  version: TARGET, base: V.BASE_VERSION, data: NEW_DIR, baseData: OLD_DIR,
  note: 'remap_version.py input. chess / items: the new vocab order, each [id, V3_1 id or null, V3_1 vocab index (1-based, 0 = new), tier, elite]; gfBases: GarrisonFarm base order, each [id, V3_1 id or null, V3_1 position (0-based, -1 = new), tier]',
  chess: VOC.chess.map((id) => { const r = NEW.chess[id], o = oldOf.get(id); return [id, o, o ? oldIdx.get(o) : 0, r.tier ?? 0, r.isGolden ? 1 : 0]; }),
  items: VOC.items.map((id) => [id, VOC0.items.includes(id) ? id : null, VOC0.items.indexOf(id) + 1, NEW.items[id]?.tier ?? 0, NEW.items[id]?.isGolden ? 1 : 0]),
  gfBases: { old: GB0.length, new: GB.map((id) => { const o = oldOf.get(id); return [id, o, o != null && gb0.has(o) ? gb0.get(o) : -1, NEW.chess[id].tier]; }) },
  added: added.map((id) => [id, nm(NEW.chess[id]), NEW.chess[id].tier]), removed: removed.map((id) => [id, nm(OLD.chess[id]), OLD.chess[id].tier]),
  renumbered, bondsChanged, statsChanged, tabFills: fills, zoneCurvesDropped: zoneDropped, hslotKeptButMoved: hslotMoved,
  itemsAdded: VOC.items.filter((id) => !VOC0.items.includes(id)), itemsRemoved: VOC0.items.filter((id) => !VOC.items.includes(id)),
};

fs.mkdirSync(`${OUT}full`, { recursive: true });
const w = (f, o) => fs.writeFileSync(`${OUT}${f}`, JSON.stringify(o));
w('full/vocab.json', VOC);
if (!VOCAB_ONLY) { w('cycle_dps2.json', TAB); w('zones.json', ZON); for (const [f, t] of Object.entries(tables)) if (t) w(f, remapKeys(t)); }
else { map.tabFills = '(--vocab-only: the version\'s own cycle_dps2.json)'; map.zoneCurvesDropped = '(--vocab-only: the version\'s own zones.json)'; }
fs.writeFileSync(`${OUT}map.json`, JSON.stringify(map, null, 1));
console.log(`${TARGET} from ${NEW_DIR} → ${path.relative(process.cwd(), OUT) || OUT}`);
console.log(`chess ${VOC0.chess.length} → ${VOC.chess.length} (added ${added.length}: ${map.added.map((x) => x[1]).join(' ')}; removed ${removed.length}: ${map.removed.map((x) => x[1]).join(' ')}; renumbered ${renumbered.length}), items ${VOC0.items.length} → ${VOC.items.length} (+${map.itemsAdded.length} −${map.itemsRemoved.length})`);
console.log(`bond memberships changed ${bondsChanged.length}, stats changed ${statsChanged.length}, zone curves dropped ${zoneDropped.length}; GarrisonFarm bases ${GB0.length} → ${GB.length}; kept operators whose sorted-index hash slot would have moved: ${hslotMoved} (hslot keeps them)`);
for (const [, [n, f]] of Object.entries(fills)) console.log(`  TAB fill ${n}: ${f}`);
