// Reference outputs of the remake's co-op helpers (联合模拟) for engine/tests/coop_ref.rs: finalAssault.js pairPlayers on the
// boss-pair seeds and waves.js buildUniteWave on fixed leak lists, computed by the remake itself (SP_REPO, default
// third_party/Stronghold-Protocol) for mode_multi_abyss.
//   node tools/coop_ref.mjs tests/data/coop_ref.json --version act3autochess@V3_1_1
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const REPO = process.env.SP_REPO || `${ROOT}third_party/Stronghold-Protocol`;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { Match } = await import(R('server/match/Match.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { getData } = await import(R('server/data.js'));
const { pairPlayers } = await import(R('server/match/finalAssault.js'));
const { buildUniteWave, isFlyKey } = await import(R('server/match/waves.js'));
const { createRng, deriveSeed } = await import(R('server/sim/rng.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const out = process.argv.slice(2).find((x, i, a) => !x.startsWith('--') && a[i - 1] !== '--version') || 'coop_ref.json';
const SEATS = [0, 1, 2, 3].map((i) => ({ seat: i, playerId: `ai_${i}`, name: `AI${i}`, isBot: true, connected: true }));
const m = new Match({ roomCode: 'EF', mode: 'coop', difficulty: 'ABYSS', modeId: 'mode_multi_abyss', seats: SEATS, seed: 1, data,
  log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0, send: () => true, broadcast: () => {}, onEnd: () => {} });
const gd = m.order[0].gd || m.gd;
// pairs
const pairs = [];
for (const alive of [[0, 1, 2, 3], [0, 1, 3], [1, 2], [2]]) for (const salt of ['boss-pairs', 'boss-pairs:15']) for (let seed = 1; seed <= 40; seed++) {
  const ps = alive.map((s) => ({ seat: s, playerId: `ai_${s}` }));
  const g = pairPlayers(ps, createRng(deriveSeed(seed, salt)));
  pairs.push({ seed, salt, alive, pairs: g.map((x) => x.map((p) => p.seat)) });
}
// unite waves: walkers / flyers / a token-only enemy from the data, owners ai_0..ai_2, with and without mods and bounties
const keys = Object.keys(data.enemies).sort().filter((k) => gd.enemy(k));
const walk = keys.filter((k) => !isFlyKey(gd, k) && gd.enemy(k).tokenOnly !== true).slice(0, 4);
const fly = keys.filter((k) => isFlyKey(gd, k)).slice(0, 2);
const tok = keys.filter((k) => gd.enemy(k).tokenOnly === true).slice(0, 1);
const L = (k, o, extra = {}) => ({ enemyKey: k, mods: extra.mods ?? null, lpr: 1, sourcePlayerId: `ai_${o}`, tag: extra.tag ?? null, bounty: extra.bounty ?? null });
const cases = [
  [L(walk[0], 0)],
  [L(walk[0], 0), L(walk[1], 0), L(walk[2], 1), L(fly[0], 1), L(walk[3], 2, { mods: { slot: 'E', hpMul: 1.5 } })],
  [L(fly[0], 2), L(fly[1], 2), L(tok[0] ?? walk[0], 0), L(walk[1], 1, { tag: 'bounty', bounty: { coins: 3, ownerPlayerId: 'ai_1' } })],
  Array.from({ length: 12 }, (_, i) => L(walk[i % walk.length], i % 3)),
];
const unite = [];
for (const leaked of cases) for (const helpers of [1, 2]) {
  const w = buildUniteWave(gd, leaked, helpers, 60);
  unite.push({ helpers, leaked, templateId: w.templateId, spawns: w.spawns });
}
fs.writeFileSync(out, JSON.stringify({ mode: 'mode_multi_abyss', pairs, unite }));
console.log(`wrote ${out}: ${pairs.length} pair draws, ${unite.length} unite waves (${walk.length} walkers, ${fly.length} flyers, ${tok.length} token)`);
