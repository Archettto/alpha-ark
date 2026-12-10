// The 选择自编 (ECON_DIY) tables the Rust port reads (src/diy.rs) instead of composing 自选 records itself:
//   * `tiers`: stronghold-rl econ/full/diy.mjs's candidate table, exactly as `node econ/full/diy.mjs --version <v>` exports
//     it (per tier the slot ids and every (operator, skill) candidate: pick, module, bonds, the static 48 dyn, Y) — made by
//     that module's own makeDiy, so a JS-side restriction of the pool (a config read by diy.mjs) carries over on re-export;
//   * per candidate `forms` [normal, elite]: the player's data view of the tier's first slot with that pick
//     (PlayerState.setDiy on a bot seat set up like env_full.mjs, `allowBot`) — the composed record (stripped of the
//     display-only parts), the placement / range / summon rows tools/gen_tables.mjs computes for a preset chess (placeClass,
//     basePositionClass, placeableTokens, the loadout's attack range, bot.js rangeRec) and cultivationFor (potential, 练度;
//     null for a prototype). The forms are the same for every slot of a tier but the ids (checked here on the second slot).
//   * `pool`: the pool config the table was made with (diy.mjs loadPoolConfig, env ECON_DIY_POOL; stronghold-rl 150abbb):
//     "diy_pool.json" (unset: the default pool file), "all" (the whole pool) or a pool file's
//     basename. src/diy.rs refuses a table whose `pool` is not the one ECON_DIY_POOL names.
// Re-run whenever the data, the remake or diy.mjs (its pool) changes — once per pool:
//   SP_REPO=<remake> ECON_VERSION=act3autochess@V3_1_1 node tools/gen_diy.mjs diy_v3_1_1.json --version act3autochess@V3_1_1
//   SP_REPO=<remake> ECON_VERSION=act3autochess@V3_1_1 ECON_DIY_POOL=all node tools/gen_diy.mjs diy_v3_1_1_all.json --version act3autochess@V3_1_1
// SRL=<stronghold-rl checkout> (default: this repository's training/) picks the diy.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));   // the repository root (ends with /)
const REPO = process.env.SP_REPO || `${ROOT}third_party/Stronghold-Protocol`;
const SRL = process.env.SRL || `${ROOT}training`;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { Match } = await import(R('server/match/Match.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { getData } = await import(R('server/data.js'));
const { placeClass, basePositionClass, positionClass } = await import(R('server/match/board.js'));
const { attackRangeGrid, loadoutRecord, resolveRecordLoadout } = await import(R('shared/loadoutRecord.js'));
const B = await import(R('server/match/bot.js'));
const { makeDiy } = await import(pathToFileURL(`${SRL}/econ/full/diy.mjs`).href);
const C = await import(pathToFileURL(`${SRL}/econ/full/cands.mjs`).href);
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const out = process.argv.slice(2).filter((x, i, a) => x !== '--version' && a[i - 1] !== '--version')[0] || 'diy.json';

const D = await makeDiy({ REPO, data });
const m = new Match({ roomCode: 'EF', mode: 'solo', difficulty: 'ABYSS', modeId: 'mode_single_20', seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
  seed: 1, data, log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0, send: () => true, broadcast: () => {}, onEnd: () => {} });
const ps = m.order[0];
// display-only parts of a composed record (no rule of the economy reads them)
const STRIP = ['skills', 'talents', 'talentsBase', 'modules', 'assets', 'trait', 'traitBase', 'appellation', 'subProfessionName', 'immunities'];
const strip = (r) => Object.fromEntries(Object.entries(r).filter(([k]) => !STRIP.includes(k)));
const IDS = ['chessId', 'baseId', 'goldenId', 'upgradeChessId', 'identifier', 'shopSortId', 'diyFor'];
const sameBody = (a, b) => JSON.stringify(Object.fromEntries(Object.entries(a.rec).filter(([k]) => !IDS.includes(k)))) === JSON.stringify(Object.fromEntries(Object.entries(b.rec).filter(([k]) => !IDS.includes(k))))
  && JSON.stringify({ ...a, rec: 0 }) === JSON.stringify({ ...b, rec: 0 });

/** the forms of `pick` in slot `slotId` (normal, elite) under the seat's data view */
function forms(slotId, pick) {
  if (!ps.setDiy({ [slotId]: pick }, { allowBot: true }) || !ps.diy[slotId]) throw new Error(`setDiy refused ${slotId} ${JSON.stringify(pick)}`);
  // bot.js caches per seat by slot id and skill (rangeRec's ps._botRangeRecs): one game holds one pick per slot, this
  // export cycles every pick through the same slot
  for (const k of Object.keys(ps)) if (k.startsWith('_bot')) ps[k] = null;
  const gd = ps.gd;
  const slot = D.SD.diySlot(slotId, data);
  return [slot.baseId, slot.goldenId].map((id) => {
    const rec = gd.chess(id);
    const lo = ps.loadoutFor(rec);
    const body = ps.fieldRecord(rec);
    const grid = attackRangeGrid(loadoutRecord(body, resolveRecordLoadout(body, lo))) || body.rangeGrid || null;
    const cv = ps.cultivationFor(rec);
    return { rec: strip(rec), kept: ps.diy[slotId], place: placeClass(ps, rec), basePos: basePositionClass(rec),
      tokens: gd.placeableTokens(id, lo).map((t) => [t.tokenId, t.count]), ownerGrid: grid, skillIndex: lo.skillIndex, moduleId: lo.moduleId,
      rangeRecGrid: (B.rangeRec(ps, rec) || rec).rangeGrid ?? null, cult: cv ? [cv.potential, cv.cultivate] : null };
  });
}

const tiers = {};
let n = 0, checked = 0;
for (const [t, v] of Object.entries(D.tiers)) {
  const cands = [];
  for (const c of v.cands) {
    const f0 = forms(v.slots[0], c.pick);
    if (v.slots[1]) { const f1 = forms(v.slots[1], c.pick); for (let k = 0; k < 2; k++) if (!sameBody(f0[k], f1[k])) throw new Error(`${c.charId} ${JSON.stringify(c.pick)}: ${v.slots[1]} differs from ${v.slots[0]} beyond the ids`); checked++; }
    cands.push({ charId: c.charId, name: c.name, proto: c.proto, pick: c.pick, skillIndex: c.skillIndex, uniEquipId: c.uniEquipId, bonds: c.bonds, Y: c.Y, f: [...c.f], forms: f0 });
    n++;
  }
  tiers[t] = { slots: v.slots, cands };
}
// the 自选 summons (data/backups.json `tokens`, the seat's view gd.token): gen_tables.mjs's token rows
const tokens = {};
for (const v of Object.values(tiers)) for (const c of v.cands) for (const f of c.forms) for (const [tid] of f.tokens) {
  if (tid in tokens || data.tokens?.[tid]) continue;
  const t = data.backups?.tokens?.[tid];
  if (!t) throw new Error(`no token ${tid}`);
  tokens[tid] = { place: positionClass(t), ownerRange: t.ownerRange === true, ownerRangeOutside: t.ownerRangeOutside === true };
}
ps.setDiy({}, { allowBot: true });
// `limits` as diy.mjs exports it; `bringLimits` = GameData.diyBringLimits (null: the version has no 选择自编 step)
const json = { version: data.config?.version?.id, pool: D.pool === 'all' || D.pool == null ? 'all' : path.basename(D.pool), T_DIY: C.T.DIY, Y_DIY_STOP: C.Y_DIY_STOP, DIY_OBS: D.size, limits: data.config?.diyBringLimits ?? null, bringLimits: m.gd.diyBringLimits ?? null, tiers, tokens };
fs.writeFileSync(out, JSON.stringify(json));
console.log(`wrote ${out}: ${json.version}, ${n} candidates (${Object.entries(tiers).map(([t, v]) => `tier ${t} ${v.cands.length}`).join(', ')}), ${checked} checked on the second slot`);
