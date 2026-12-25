// Reference outputs of the remake's co-op helpers (联合模拟) for engine/tests/coop_ref.rs: finalAssault.js pairPlayers on the
// boss-pair seeds and waves.js buildUniteWave on fixed leak lists, and for tests/coop_team_card_*.rs: choices.js applyCard of every
// tactic card on a new four-seat match, for tests/coop_beacon_*.rs: 信标's gift and for tests/coop_item_pool_*.rs: the shared equipment stock in generated four-seat scenes, computed by the remake itself (SP_REPO, default third_party/Stronghold-Protocol) for
// mode_multi_abyss.
//   node tools/coop_ref.mjs tests/data/coop_ref.json --version act3autochess@V3_1_1
//   SP_REPO at 296bcc21 (r110, including the communicator fix) for the updated stock fixture
//   node tools/coop_ref.mjs tests/data/coop_ref_pool127.json --version act3autochess@V3_1_1 --pool127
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
const { applyCard, tacticCard, cardTargetBonds, generateDraft } = await import(R('server/match/choices.js'));
const { itemKey } = await import(R('server/match/gamedata.js'));
const { pieceBonds: bondsOfPiece } = await import(R('server/match/bondsMeta.js'));
// --pool127 records the revised copy counts in memory only. Keep the original
// data checkout and the historical fixture available for audit-switches.
const revised = process.argv.includes('--pool127');
let data = getData({ log: { warn() {}, error() {}, info() {} } });
if (revised) {
  const old = data.config.economy;
  const poolCopiesOverrides = { ...old.poolCopiesOverrides, chess_char_6_19_a: 4 };
  const itemPoolCopiesOverrides = { ...old.itemPoolCopiesOverrides,
    chess_item_3_15_e_a: 5, chess_item_3_16_e_a: 6, chess_item_5_05_e_a: 6,
    chess_item_5_06_e_a: 5, chess_item_5_09_e_a: 5, chess_item_5_11_e_a: 5,
    chess_item_5_12_e_a: 5, chess_item_6_01_e_a: 5, chess_item_6_07_e_a: 5, chess_item_6_09_e_a: 5,
  };
  data = { ...data, config: { ...data.config, economy: { ...old, poolCopiesOverrides, itemPoolCopiesOverrides } } };
}
const out = process.argv.slice(2).find((x, i, a) => !x.startsWith('--') && a[i - 1] !== '--version') || (revised ? 'coop_ref_pool127.json' : 'coop_ref.json');
const SEATS = [0, 1, 2, 3].map((i) => ({ seat: i, playerId: `ai_${i}`, name: `AI${i}`, isBot: true, connected: true }));
const newMatch = (seed) => new Match({ roomCode: 'EF', mode: 'coop', difficulty: 'ABYSS', modeId: 'mode_multi_abyss', seats: SEATS, seed, data,
  log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0, send: () => true, broadcast: () => {}, onEnd: () => {} });
const m = newMatch(1);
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
// tactic cards: a new match per case, the picks applied in order; after them every seat's layers, funds, free refreshes, pieces and
// effect refs, the uid sequence and the states of the RNG streams. Every card alone on a seed whose draft could offer it (a target bond
// alive: tacticDraftCards), the picker and the dead seat rotating, then drafts of four picks, one per seat
const tactic = gd.choices.cards.tactic;
const seedFor = (id, seed) => { const b = cardTargetBonds(gd, id), x = newMatch(seed); return !b || b.some((k) => x.bondLive(k)) ? seed : seedFor(id, seed + 1000); };
const runs = tactic.map((c, k) => ({ seed: seedFor(c.effectId, 100 + k), dead: k % 4 === 1 ? [(k + 2) % 4] : [], picks: [[k % 4, c.effectId]] }));
for (let s = 0; s < 8; s++) runs.push({ seed: 200 + s, dead: [], picks: createRng(s + 1).shuffle([0, 1, 2, 3]).map((seat, j) => [seat, tactic[(s * 4 + j * 3) % tactic.length].effectId]) });
const cards = runs.map((c) => {
  const x = newMatch(c.seed);
  for (const i of c.dead) x.order[i].alive = false;
  for (const [i, id] of c.picks) applyCard(x, x.order[i], { ...tacticCard(tactic.find((t) => t.effectId === id)), idx: 0, family: 'tactic' });
  const cells = (row) => row.filter(Boolean).map((p) => [p.uid, p.id]);
  return { ...c, uidSeq: x.uidSeq, rng: ['rngShop', 'rngWaves', 'rngDraft', 'rngBots', 'rngMeta'].map((k) => x[k].state()),
    seats: x.order.map((ps) => ({ layers: Object.fromEntries(Object.entries(ps.layers).filter((e) => e[1])), funds: ps.funds, free: ps.shop.freeRefreshes, hand: cells(ps.hand), temp: cells(ps.temp),
      effects: ps.effects.map((e) => [e.key, e.counter ?? null, e.iconKind, e.battle]) })) };
});
// 信标 (tests/coop_beacon_common.rs replays the steps): a new match in its prep, operators of tier ≤ 4 for every seat, some of them
// on the board (and some elites), one or two seats put a 信标 on one of theirs, then — before the round starts in which the gift is
// due — sometimes the giver, the receiver or everybody but the giver is out, or the gift's operator is gone from the pool; two round
// starts. A state after every 信标 and every round start
const BEACONS = Object.keys(data.items).filter((id) => itemKey(id) === 'chess_item_5_02_e').sort();
const beacon = [];
for (let s = 1; s <= 60; s++) {
  const x = newMatch(300 + s), rnd = createRng(7000 + s), steps = [];
  const ps = x.order;
  for (const p of ps) p.bandId = null;
  x.round = 5; x.phase = 'PREP';
  const left = () => { let h = 0; for (const id of x.pool.entries.keys()) h = (Math.imul(h, 31) + x.pool.left(id)) | 0; return h; };
  const cells = (row) => row.filter(Boolean).map((p) => [p.uid, p.id]);
  const state = () => ({ uidSeq: x.uidSeq, rng: x.rngMeta.state(), shop: x.rngShop.state(), pool: left(), seats: ps.map((p) => ({ board: [...p.board.entries()].map(([k, v]) => [k, v.uid, v.id]).sort(), hand: cells(p.hand), temp: cells(p.temp),
    layers: Object.fromEntries(Object.entries(p.layers).filter((e) => e[1])), funds: p.funds, offers: p.offers.map((o) => o.slots.map((v) => v.id)), gifts: p.effects.map((e) => [e.id, e.key, e.params]) })) });
  const step = (...a) => steps.push(a);
  const gain = (i, id) => { step('chess', i, id); return ps[i].acquireChess(id, { source: 'test' }); };
  for (const i of [0, 1, 2, 3]) {
    for (let k = 0, n = 5 + rnd.int(4); k < n; k++) {
      const base = x.pool.roll(rnd, { maxTier: 4 });
      const gid = gd.goldenIdOf(base);
      const p = gain(i, gid && x.pool.left(base) >= 3 && rnd.chance(0.3) ? gid : base);
      const at = ps[i].find(p.uid);
      if (!at || at.area === 'board' || !rnd.chance(0.7)) continue;
      const tile = rnd.shuffle([...ps[i].deployMap().entries()].map(([key]) => key.split(',').map(Number))).find(([r, c]) => !ps[i].board.has(`${r},${c}`) && ps[i].move(p.uid, { area: 'board', row: r, col: c }, 'RIGHT').ok);
      if (tile) step('place', i, p.uid, ...tile);
    }
  }
  const givers = rnd.shuffle([0, 1, 2, 3]).slice(0, 1 + rnd.int(2));
  const gifts = [];
  for (const i of givers) {
    const it = ps[i].acquireItem(rnd.pick(BEACONS), { source: 'test' });
    step('item', i, it.id);
    const own = [...ps[i].board.values(), ...ps[i].hand, ...ps[i].temp].filter((p) => p && p.kind === 'chess');
    const t = rnd.pick(own);
    const own2 = bondsOfPiece(gd, t), score = (p) => own2.reduce((m, b) => m + (p.bonds[b]?.count || 0), 0);
    const scores = ps.filter((p) => p !== ps[i] && p.alive).map(score), ties = scores.filter((v) => v === Math.max(...scores)).length;
    const r = ps[i].equip(it.uid, t.uid);
    step('equip', i, it.uid, t.uid, r.ok === true, state(), ties);
    gifts.push(...ps[i].effects.filter((e) => e.key === 'effect:builtin_gift').map((e) => e.params));
  }
  const out = (i) => { step('out', i); ps[i].eliminate(5); };
  const g = gifts[0], to = g ? Number(g.toPlayerId.slice(3)) : 0;
  const kind = s % 6;
  if (kind === 1) out(givers[0]);
  if (kind === 2) out(to);
  if (kind === 3) { out(givers[0]); out(to); }
  if (kind === 4) for (const i of [0, 1, 2, 3]) if (i !== givers[0]) out(i);
  if (kind === 5 && g) { const base = gd.baseIdOf(g.chessId), n = x.pool.left(base); x.pool.take(base, n); step('drain', base, n); }
  for (const r of [6, 7]) {
    x.round = r; x.phase = 'ROUND_START';
    const alive = x.alivePlayers();
    for (const p of alive) x.dispatch(p, 'onRoundStart', { round: r });
    for (const p of x.order) if (!p.alive) x.dispatcher.dispatchEliminated(p, 'onRoundStart', { round: r });
    for (const p of alive) p.recompute();
    step('round', r, state());
    if (r === 6 && kind === 5 && g) { const base = gd.baseIdOf(g.chessId); x.pool.give(base, 3); step('give', base, 3); }
  }
  beacon.push({ seed: 300 + s, kind, steps });
}
// the shared equipment stock (tests/coop_item_pool_common.rs replays the steps): a new match in its prep, four seats with operators and
// funds; then random steps of any seat, most of them on a few low-stock items — a grant (refused without stock), a gain of a
// displayed card (past the stock: owed), a shop roll, a purchase, an equip, a destroyed item, a seat out, a 机变 draft. After every
// step the stock left (a digit per item), what is owed, the streams and the acting seat; at the end every seat
const stockIds = Object.keys(data.items).filter((id) => Number.isInteger(m.itemPool.cap(id)) && !gd.isGolden(id)).sort();
const stock = [];
// More generous six-cost stock reduces refused gains. Exercise more seeds to
// retain the same minimum numbers of refusals and outstanding copies.
for (let s = 1; s <= (revised ? 24 : 14); s++) {
  const x = newMatch(500 + s), rnd = createRng(9000 + s), steps = [], ps = x.order;
  x.round = 11; x.phase = 'PREP';
  const few = rnd.shuffle(stockIds.filter((id) => x.itemPool.cap(id) <= 5)).slice(0, 5);
  const items = (p) => [...p.board.values(), ...p.hand, ...p.temp].filter(Boolean).flatMap((q) => [q, ...(q.items || [])]).filter((q) => q.kind === 'item').map((q) => [q.uid, q.id]).sort((a, b) => a[0] - b[0]);
  const seat = (p) => (p.alive ? { funds: p.funds, items: items(p), shop: p.shop.slots.map((v) => v && [v.id, v.sold]) } : null);
  const step = (op, i, ...a) => steps.push([op, i, ...a, { uidSeq: x.uidSeq, rng: ['rngShop', 'rngDraft', 'rngMeta'].map((k) => x[k].state()), left: stockIds.map((id) => x.itemPool.left(id)).join(''), debt: [...x.itemPool.debt.entries()].sort(), seat: seat(ps[i]) }]);
  for (const i of [0, 1, 2, 3]) {
    ps[i].funds = 300; ps[i].shop.level = 4 + rnd.int(3);
    step('level', i, ps[i].shop.level);
    for (let k = 0; k < 4; k++) { const id = x.pool.roll(rnd, { maxTier: 5 }); ps[i].acquireChess(id, { source: 'test' }); step('chess', i, id); }
  }
  for (let k = 0; k < 70; k++) {
    const alive = ps.filter((p) => p.alive), p = rnd.pick(alive), i = p.seat, u = rnd();
    if (u < 0.4) { const id = rnd.chance(0.8) ? rnd.pick(few) : rnd.pick(stockIds), shown = rnd.chance(0.25); step('gain', i, id, shown, !!p.acquireItem(id, { source: 'test', displayed: shown })); }
    else if (u < 0.55) { p.rollShop(); step('shop', i); }
    else if (u < 0.7) { const at = p.shop.slots.map((v, j) => (v && !v.sold ? j : -1)).filter((j) => j >= 0); if (at.length) { const j = rnd.pick(at); step('buy', i, j, p.buy(j).ok === true); } }
    else if (u < 0.82) { const it = rnd.pick([...p.temp, ...p.hand].filter((q) => q && q.kind === 'item')), t = rnd.pick(p.hand.filter((q) => q && q.kind === 'chess')); if (it && t) step('equip', i, it.uid, t.uid, p.equip(it.uid, t.uid).ok === true); }
    else if (u < 0.9) { const it = rnd.pick([...p.temp, ...p.hand].filter((q) => q && q.kind === 'item')); if (it) step('destroy', i, it.uid, p.destroy(it.uid).ok === true); }
    else if (u < 0.93) { if (alive.length > 1) { p.eliminate(11); step('out', i); } }
    else { const d = generateDraft(gd, x.rngDraft, 11, { stageId: x.stageId, bondAvailable: (b) => x.bondLive(b), itemAvailable: (id) => x.itemPool.canGain(id) }); step('draft', alive[0].seat, d.cards.map((c) => c.id)); }
  }
  stock.push({ seed: 500 + s, steps, end: ps.map(seat) });
}
// Only the beacon and equipment scenes depend on stock. Keep a separate reference
// for those two test suites so that the original capture stays byte-identical.
const fixture = { mode: 'mode_multi_abyss', ...(revised ? {} : {pairs, unite, cards}), beacon, stock: { ids: stockIds, scenes: stock } };
fs.writeFileSync(out, JSON.stringify(fixture));
console.log(`wrote ${out}: ${pairs.length} pair draws, ${unite.length} unite waves (${walk.length} walkers, ${fly.length} flyers, ${tok.length} token), ${cards.length} tactic card cases, ${beacon.length} 信标 scenes, ${stock.length} equipment stock scenes`);
