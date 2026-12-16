// econ/full/cands_invalid.test.mjs (2026-12-16): the economy candidates never offer an action the engine refuses —
//   1. a buy with a full 整备区, also a third copy that would complete a merge (economy.js buy: HAND_FULL since 0.1.3)
//   2. 博士投影 (normal or golden) onto an elite (builtinMeta.js: BAD_TARGET 'already elite')
// A real solo 规程 match on the remake checkout (SP_REPO), driven by demo/upeval_ai.mjs; at the first prep from round 3 the
// seat's state is set up for each case, the candidates are enumerated, and the engine itself confirms each verdict.
// usage: SP_REPO=… UPEVAL_NET=… (the formal-test switches, demo/upeval.sh) node --test econ/full/cands_invalid.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
const MODE = process.env.ECON_MODE || 'mode_single_20';

async function atPrep(fn) {
  // the remake picks its data version from --version (tools/versions/runtime.mjs), as demo/upeval.mjs's workers get it
  if (!process.argv.includes('--version')) process.argv.push('--version', process.env.ECON_VERSION || 'act3autochess@V3_1_1');
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { getData } = await import(R('server/data.js'));
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const { makeAI } = await import((process.env.UPEVAL_AI ? pathToFileURL(process.env.UPEVAL_AI).href : pathToFileURL(fileURLToPath(new URL('../../demo/upeval_ai.mjs', import.meta.url))).href));
  const AI = await makeAI({ REPO, data, cfg: { net: process.env.UPEVAL_NET, genPorts: [], coreChoice: 'model', potential: 1, cultivate: { 6: 3, '*': 0 } } });
  const C = await import(pathToFileURL(fileURLToPath(new URL('./cands.mjs', import.meta.url))).href);
  C.vocab(data);   // this module may not be the one the driver (UPEVAL_AI) initialised
  let done = false, result = null, summary = null;
  const strat = { ...AI.strategy };
  strat.prepBegin = function* (m, ps) {
    if (!done && m.round >= 3 && m.wave) { done = true; result = fn({ m, ps, C, gd: ps.gd || m.gd }); }
    return yield* AI.strategy.prepBegin(m, ps);
  };
  const m = new Match({
    roomCode: 'TEST', mode: 'solo', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
    seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
    seed: 9811000, data, log: { info() {}, debug() {}, warn() {}, error() {} },
    scheduler: new VirtualScheduler(), botRehearsal: 0, botStrategy: strat, botStrategySeats: {}, clientCombat: true,
    send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
  });
  AI.setup(m, m.order[0]);
  m.start();
  await runMatch(m, () => done || summary != null, { maxSteps: 5e6 });
  assert.ok(done, 'never reached a round-3 prep');
  if (result instanceof Error) throw result;
  return result;
}

const enumerateEcon = (C, m, ps) => C.enumerate(m, ps, C.context(m, ps), 'econ', { frozeThisPrep: false, fielded: new Set(), benched: new Set(), linked: new Set() });

test('full 整备区: no buy candidate, not even the third copy of a pair; the engine refuses that buy', async () => {
  const r = await atPrep(({ m, ps, C, gd }) => {
    try {
      // a pair of one normal operator, then distinct others until the 整备区 has no chess slot left
      const shopIds = ps.shop.slots.map((s, i) => [s, i]).filter(([s]) => s && s.kind === 'chess' && !s.sold && !gd.isGolden(s.id));
      assert.ok(shopIds.length, 'no operator in the shop');
      const [slot, idx] = shopIds[0];
      const base = gd.baseIdOf(slot.id);
      while (ps.countCopies(base) < 2) assert.ok(ps.acquireChess(slot.id, { silent: true }), 'grant the pair');
      const all = Object.keys(gd._chess).filter((id) => !gd.isGolden(id) && gd.baseIdOf(id) !== base && !gd.chess(id)?.isDiy);
      for (const id of all) { if (ps.handSlot('chess') < 0) break; if (ps.countCopies(gd.baseIdOf(id)) === 0) ps.acquireChess(id, { silent: true }); }
      assert.ok(ps.handSlot('chess') < 0, '整备区 is full');
      assert.ok(ps.completesChessMerge(slot.id), 'the shop copy would complete the merge');
      ps.funds = 50;
      const buys = enumerateEcon(C, m, ps).filter((c) => c.act.kind === 'buy' && ps.shop.slots[c.act.idx]?.kind === 'chess');
      const engine = ps.buy(idx);
      return { buys: buys.length, engineOk: C.okR(engine), err: engine?.error };
    } catch (e) { return e; }
  });
  assert.equal(r.engineOk, false, 'the engine lets the purchase through');
  assert.equal(r.err, 'HAND_FULL');
  assert.equal(r.buys, 0, `${r.buys} operator buy candidate(s) with a full 整备区`);
});

test('博士投影: no equip candidate onto an elite, still one onto a normal operator; the engine refuses the elite', async () => {
  const r = await atPrep(({ m, ps, C, gd }) => {
    try {
      const out = {};
      for (const itemId of ['chess_item_5_04_e_a', 'chess_item_5_04_e_b']) {
        const it = ps.acquireItem(itemId, { silent: true, requirePool: false });
        assert.ok(it, `grant ${itemId}`);
        const pick = ps.shop.slots.find((s) => s && s.kind === 'chess' && !gd.isGolden(s.id)) || null;
        const normalId = pick ? pick.id : [...ps.hand, ...ps.board.values()].find((p) => p?.kind === 'chess' && !gd.isGolden(p.id))?.id;
        assert.ok(normalId, 'a normal operator id');
        // free 整备区 room for the two test pieces
        for (const p of ps.hand) if (ps.handSlot('chess') < 0 && p?.kind === 'chess') ps.sell(p.uid);
        const elite = ps.acquireChess(gd.goldenIdOf(gd.baseIdOf(normalId)), { silent: true });
        const normal = (() => { for (const p of ps.hand) if (p?.kind === 'chess' && !gd.isGolden(p.id)) return p; return ps.acquireChess(normalId, { silent: true }); })();
        assert.ok(elite && gd.isGolden(elite.id) && normal && !gd.isGolden(normal.id), 'an elite and a normal operator');
        const eq = enumerateEcon(C, m, ps).filter((c) => c.act.kind === 'equip' && c.act.item === it.uid);
        const engine = ps.equip(it.uid, elite.uid);
        out[itemId] = { onElite: eq.filter((c) => c.act.target === elite.uid).length, onNormal: eq.filter((c) => c.act.target === normal.uid).length,
          engineOk: C.okR(engine), stillHeld: !!ps.find(it.uid) && ps.find(it.uid).area !== 'equipped' };
        const loc = ps.find(it.uid); if (loc && loc.area !== 'equipped') ps.sell(it.uid);
      }
      return out;
    } catch (e) { return e; }
  });
  for (const [id, v] of Object.entries(r)) {
    assert.equal(v.engineOk, false, `${id}: the engine equips it onto an elite`);
    assert.equal(v.stillHeld, true, `${id}: the refused item left the 整备区`);
    assert.equal(v.onElite, 0, `${id}: ${v.onElite} equip candidate(s) onto an elite`);
    assert.ok(v.onNormal >= 1, `${id}: no equip candidate onto the normal operator`);
  }
});
