// Static tables the Rust port reads instead of re-implementing the remake's record composition (pure functions of the
// data + the bot loadout of stronghold-rl/econ/loadout.json, computed with the remake's own code on a bot PlayerState
// set up exactly like env_full.mjs does). Re-run whenever loadout.json, the data or the remake changes:
//   node tools/gen_tables.mjs tables.json --version act3autochess@V3_1
import fs from 'node:fs';
import crypto from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));   // the repository root (ends with /)
const REPO = process.env.SP_REPO || `${ROOT}third_party/Stronghold-Protocol`;
const ECON = `${ROOT}training/econ/`;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { Match } = await import(R('server/match/Match.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { checkLoadout } = await import(R('shared/protocol.js'));
const { getData } = await import(R('server/data.js'));
const { placeClass, positionClass, basePositionClass } = await import(R('server/match/board.js'));
const { attackRangeGrid, loadoutRecord, resolveRecordLoadout } = await import(R('shared/loadoutRecord.js'));
const { equippedItemProgress } = await import(R('server/match/itemProgress.js')).catch(() => ({}));
const B = await import(R('server/match/bot.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const out = process.argv.slice(2).filter((x, i, a) => x !== '--version' && a[i - 1] !== '--version')[0] || 'tables.json';
// the version's loadout (stronghold-rl econ/version.mjs econPath: econ/loadout.json, or econ/versions/<tag>/ under ECON_VERSION)
const { econPath } = await import(pathToFileURL(`${ECON}version.mjs`).href);
const loadoutText = fs.readFileSync(econPath('loadout.json'), 'utf8');
const LOADOUT = JSON.parse(loadoutText);

const m = new Match({ roomCode: 'EF', mode: 'solo', difficulty: 'ABYSS', modeId: 'mode_single_20', seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
  seed: 1, data, log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0, send: () => true, broadcast: () => {}, onEnd: () => {} });
const ps = m.order[0];
const res = checkLoadout(LOADOUT, (id) => (ps.gd || m.gd).chess(id));
if (res && res.ok) ps.loadout = Object.freeze(Object.fromEntries(Object.entries(res.loadout).map(([id, e]) => [id, Object.freeze({ skill: e.skill, module: e.module ?? null })])));
const gd = ps.gd || m.gd;
const chess = {};
for (const id of Object.keys(data.chess)) {
  const rec = gd.chess(id);
  const lo = ps.loadoutFor(rec);
  const body = ps.fieldRecord(rec);
  const grid = attackRangeGrid(loadoutRecord(body, resolveRecordLoadout(body, lo))) || body.rangeGrid || null;
  chess[id] = {
    place: placeClass(ps, rec), basePos: basePositionClass(rec),
    tokens: gd.placeableTokens(id, lo).map((t) => [t.tokenId, t.count]),
    ownerGrid: grid, skillIndex: lo.skillIndex, moduleId: lo.moduleId,
    rangeRecGrid: (B.rangeRec(ps, rec) || rec).rangeGrid ?? null,
  };
}
const tokens = {};
for (const [id, t] of Object.entries(data.tokens || {})) tokens[id] = { place: positionClass(t), ownerRange: t.ownerRange === true, ownerRangeOutside: t.ownerRangeOutside === true };
fs.writeFileSync(out, JSON.stringify({ loadoutSha: crypto.createHash('sha256').update(loadoutText).digest('hex'), loadout: ps.loadout, chess, tokens }));
console.log(`wrote ${out}: ${Object.keys(chess).length} chess, ${Object.keys(tokens).length} tokens`);
void equippedItemProgress;
