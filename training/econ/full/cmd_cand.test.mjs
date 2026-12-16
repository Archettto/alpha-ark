// econ/full/cmd_cand.test.mjs (2026-12-16): ECON_CMD_CAND=1 — a seat on 小贾斯汀 (band_fund) gets the command candidate while
// its command is usable, applying it gains 1–6 funds and starts the cooldown, and the candidate is gone during it; the
// seat's other bands never get one. Driven like cands_invalid.test.mjs (a real solo 规程 match on SP_REPO, demo/upeval_ai.mjs).
// usage: ECON_CMD_CAND=1 SP_REPO=… UPEVAL_NET=… (the formal-test switches) node --test econ/full/cmd_cand.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
const MODE = process.env.ECON_MODE || 'mode_single_20';

async function atPrep(band, fn) {
  if (!process.argv.includes('--version')) process.argv.push('--version', process.env.ECON_VERSION || 'act3autochess@V3_1_1');
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { getData } = await import(R('server/data.js'));
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const { makeAI } = await import(pathToFileURL(fileURLToPath(new URL('../../demo/upeval_ai.mjs', import.meta.url))).href);
  const AI = await makeAI({ REPO, data, cfg: { net: process.env.UPEVAL_NET, genPorts: [], coreChoice: 'model', potential: 1, cultivate: { 6: 3, '*': 0 } } });
  const C = await import(pathToFileURL(fileURLToPath(new URL('./cands.mjs', import.meta.url))).href);
  C.vocab(data);
  let done = false, result = null, summary = null;
  const strat = { ...AI.strategy };
  strat.pickBand = () => band;
  strat.prepBegin = function* (m, ps) {
    if (!done && m.round >= 3 && m.wave) { done = true; result = fn({ m, ps, C }); }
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

const econ = (C, m, ps) => C.enumerate(m, ps, C.context(m, ps), 'econ', { frozeThisPrep: false, fielded: new Set(), benched: new Set(), linked: new Set() });

test('小贾斯汀: the command candidate while usable; applying it gains 1–6 funds and starts the cooldown', { skip: process.env.ECON_CMD_CAND !== '1' && 'ECON_CMD_CAND=1 only' }, async () => {
  const r = await atPrep('band_fund', ({ m, ps, C }) => {
    try {
      assert.equal(ps.bandId, 'band_fund', 'the seat took 小贾斯汀');
      // the bot of rounds 1–2 may have used it (the record's readyRound): no candidate while it cools down; then the cooldown
      // cleared (readyRound = this round) to test the use
      const rec = ps.command.records[ps.command.currentEffectId];
      const cooling = rec.readyRound > m.round ? econ(C, m, ps).filter((c) => c.act.kind === 'command').length : 0;
      rec.readyRound = m.round; rec.used = 0;
      const before = econ(C, m, ps).filter((c) => c.act.kind === 'command');
      const funds0 = ps.funds;
      const ok = before.length ? C.apply(m, ps, before[0]) : null;
      const gained = ps.funds - funds0;
      const after = econ(C, m, ps).filter((c) => c.act.kind === 'command');
      return { cooling, offered: before.length, type: before[0]?.t, ok, gained, after: after.length, ready: rec.readyRound, round: m.round };
    } catch (e) { return e; }
  });
  assert.equal(r.cooling, 0, 'no candidate while the command cools down');
  assert.equal(r.offered, 1, 'one command candidate while usable');
  assert.equal(r.type, 13, 'type T.CMD = 13');
  assert.ok(r.ok, 'the command applies');
  assert.ok(r.gained >= 1 && r.gained <= 6, `gained ${r.gained} funds`);
  assert.equal(r.after, 0, 'no candidate during the cooldown');
  assert.equal(r.ready, r.round + r.gained, 'cooldown rounds = funds gained');
});

test('复奏: never a command candidate', { skip: process.env.ECON_CMD_CAND !== '1' && 'ECON_CMD_CAND=1 only' }, async () => {
  const r = await atPrep('band_bonus', ({ m, ps, C }) => ({ band: ps.bandId, n: econ(C, m, ps).filter((c) => c.act.kind === 'command').length }));
  assert.equal(r.band, 'band_bonus');
  assert.equal(r.n, 0);
});
