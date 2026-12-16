// econ/full/cands_fuzz.test.mjs (2026-12-16): every candidate cands.mjs offers is an action the engine accepts.
//
// Why: the Rust/JS parity checks (training/demo/upeval_rustref.sh, engine sh_check) compare the two candidate generators with
// each other, so a rule both get wrong passes (the 12-16 full-整备区 buy and 博士投影→精锐 were in both). And the greedy policy only
// ever executes the candidates it likes, so a wrong candidate it never picks is never tried. Here the engine itself is the
// oracle, and the candidates are executed by a uniform random walk (the AutoTavern / TavernGym fuzzing idea: random legal actions,
// state invariants after every one).
//
// How: real solo 规程 matches on the remake checkout (SP_REPO), driven by training/demo/upeval_ai.mjs (the net decides everything else).
// At a share FUZZ_P of the preps, before the net plays it:
//   1. shape (a share FUZZ_SHAPE of them): grants through the engine's own acquire push the state to the edges the candidate
//      rules are about — a pair of a shop operator, a full 整备区, an elite, equipment with special rules, funds (see shape);
//   2. walk up to FUZZ_STEPS steps: the candidate set the net would see (phase offer / econ exactly as upeval_ai's loop:
//      OFFER_WAIT, NO_ITEM_SELL, the per-prep field / bench / link / freeze sets), a kind picked uniformly, then one of its
//      candidates, executed with C.apply. A refusal (C.apply false) is a counterexample; the engine's answer (error code or
//      exception) is captured by wrapping the PlayerState methods apply calls. After every accepted action the engine's own
//      invariants (server/match/invariants.js collectViolations) must not gain a violation.
// Then the net plays the rest of the prep as usual (its own failed steps are counted too).
// The engine catches what a bot strategy throws (server/match/match/prep.js drive: reportError, then the seat is made Ready
// as it stands), so a broken walk or net would pass silently: walk exceptions and every error the engine reported
// (m.errors) fail the test.
// Checked 2026-12-16 (t5i1398, remake 8c3c6696, 40 games from 9820000): before the 12-16 fix 17 refusals (16 buys HAND_FULL,
// 1 博士投影 → elite BAD_TARGET) and the net stuck at 13 failed steps in 7 preps; after it, 0.
//
// usage (the formal-test switches, training/demo/upeval.sh), from training/:
//   SP_REPO=… UPEVAL_NET=… ECON_VERSION=act3autochess@V3_1_1 ECON_MORPHFEAT=1 … node --test econ/full/cands_fuzz.test.mjs
// env: FUZZ_GAMES (6), FUZZ_SEED0 (9820000), FUZZ_P (0.5), FUZZ_SHAPE (0.5), FUZZ_STEPS (30, per prep),
//      FUZZ_OUT (a file: every failure, the coverage and the match ends as JSON). About 8 s a game on winpc.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO;
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
const MODE = process.env.ECON_MODE || 'mode_single_20';
const GAMES = +(process.env.FUZZ_GAMES || 6);
const SEED0 = +(process.env.FUZZ_SEED0 || 9820000);
const STEPS = +(process.env.FUZZ_STEPS || 30);
const P = +(process.env.FUZZ_P ?? 0.5);   // the share of preps that get a walk (the net plays the rest alone, so matches go deep)
const SHAPE = +(process.env.FUZZ_SHAPE ?? 0.5);   // the share of walks whose state is shaped first (shape below); 0 = actions only
const OFFER_WAIT = process.env.ECON_OFFER_WAIT === '1';
const NO_ITEM_SELL = process.env.ECON_NO_ITEM_SELL === '1';

/** xorshift32: the walk's own stream, so the match's RNG streams are untouched by how many candidates there were */
function rng(seed) { let s = (seed >>> 0) || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }

/** the PlayerState methods C.apply calls: each call's result or exception is kept, so a refusal can be reported with its reason */
const ENGINE_CALLS = ['refresh', 'levelUp', 'freeze', 'buy', 'sell', 'destroy', 'pickReward', 'equip', 'move'];
function tap(ps) {
  const log = [];
  for (const k of ENGINE_CALLS) {
    const f = ps[k]; if (typeof f !== 'function') continue;
    ps[k] = function (...args) {
      try { const r = f.apply(this, args); log.push({ call: k, args, r }); return r; } catch (e) { log.push({ call: k, args, threw: String(e?.stack || e).split('\n').slice(0, 3).join(' | ') }); throw e; }
    };
  }
  return { log, untap() { for (const k of ENGINE_CALLS) delete ps[k]; } };
}
const short = (v) => { try { const s = JSON.stringify(v, (k, x) => (k === 'gd' || k === 'm' ? undefined : x)); return s && s.length > 240 ? `${s.slice(0, 240)}…` : s; } catch { return String(v); } };

/** the engine's own invariants (server/match/invariants.js collectViolations, DESIGN §11) that hold now but did not before */
const newViolations = (collect, m, before) => collect(m, { limit: 50 }).filter((v) => !before.has(v));

/**
 * Shape the seat's state toward the edges the candidate rules are about (AutoTavern's scenes: a real state, reshaped), so the
 * walk meets them: a pair of a shop operator (a buy would merge), a full 整备区, an elite, equipment with special rules
 * (博士投影-like promotion, consumables, 信标-like 自选 bans), funds to act. Every grant goes through the engine's own acquire
 * (pool copies taken), so the engine invariants still hold; a grant that breaks one is reported apart from the candidates.
 */
function shape(m, ps, C, rand) {
  const gd = ps.gd || m.gd, did = [];
  const pick = (xs) => xs[Math.floor(rand() * xs.length)];
  const normals = Object.keys(gd._chess).filter((id) => { const c = gd.chess(id); return c && !c.isGolden && !c.isDiy && !c.isHidden && Number.isInteger(c.tier); });
  // a pair of a shop operator
  const shopOps = ps.shop.slots.filter((s) => s && !s.sold && s.kind === 'chess' && !gd.isGolden(s.id));
  if (shopOps.length && rand() < 0.6) {
    const base = gd.baseIdOf(pick(shopOps).id);
    for (let k = 0; k < 3 && ps.countCopies(base) < 2; k++) if (ps.acquireChess(base, { silent: true })) did.push(`pair ${base}`);
  }
  // an elite
  if (rand() < 0.5) { const id = gd.goldenIdOf(gd.baseIdOf(pick(normals))); if (id && ps.acquireChess(id, { silent: true })) did.push(`elite ${id}`); }
  // equipment: half the time one with a special rule
  const equips = Object.keys(gd._items).filter((id) => gd.item(id)?.itemType === 'EQUIP');
  // (the rule is spelled out here rather than taken from cands.mjs, which is what is under test)
  const promotes = (r) => (r.buffs || []).some((b) => b && (b.key === 'use_equip_upgrade_char' || b.key === 'equip_round_start_upgrade_char'));
  const special = equips.filter((id) => { const r = gd.item(id); return promotes(r) || (typeof r.kind === 'string' && r.kind.startsWith('consume_on_equip')); });
  for (let k = 1 + Math.floor(rand() * 2); k > 0; k--) {
    const id = pick(special.length && rand() < 0.5 ? special : equips);
    if (id && ps.acquireItem(id, { silent: true, requirePool: false })) did.push(`item ${id}`);
  }
  // a full 整备区
  if (rand() < 0.5) for (let k = 0; k < 12 && ps.handSlot('chess') >= 0; k++) {
    const id = pick(normals); if (ps.countCopies(gd.baseIdOf(id)) >= 2) continue;
    if (ps.acquireChess(id, { silent: true })) did.push(`fill ${id}`);
  }
  if (rand() < 0.5) { ps.funds = Math.max(ps.funds, 30); did.push('funds 30'); }
  ps.recompute?.(); ps.dirty?.();
  return did;
}

const offerBlocked = (ps) => {
  const o = ps.offers?.[0]; if (!o) return false;
  const open = (o.slots || []).filter((s) => s && !s.sold);
  return open.length > 0 && open.every((s) => ps.handSlot(s.kind) < 0);
};

async function fuzz() {
  if (!process.argv.includes('--version')) process.argv.push('--version', process.env.ECON_VERSION || 'act3autochess@V3_1_1');
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { getData } = await import(R('server/data.js'));
  const { collectViolations: collect } = await import(R('server/match/invariants.js'));
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const { makeAI } = await import(pathToFileURL(process.env.UPEVAL_AI || fileURLToPath(new URL('../../demo/upeval_ai.mjs', import.meta.url))).href);
  const AI = await makeAI({ REPO, data, cfg: { net: process.env.UPEVAL_NET, genPorts: [], coreChoice: 'model', potential: 1, cultivate: { 6: 3, '*': 0 } } });
  const C = await import(pathToFileURL(fileURLToPath(new URL('./cands.mjs', import.meta.url))).href);
  C.vocab(data);

  const failures = [], broken = [], cover = {}, netFails = [];
  const tally = (kind, ok) => { const e = (cover[kind] ??= { tried: 0, refused: 0 }); e.tried++; if (!ok) e.refused++; };
  let preps = 0, games = 0, shapes = 0; const ends = [], grantBroken = [], walkErrors = [], engineErrors = [];

  for (let g = 0; g < GAMES; g++) {
    const seed = SEED0 + g;
    const rand = rng(seed * 2654435761);
    let summary = null;
    const strat = { ...AI.strategy };
    // the walk, outside the generator: the engine catches a strategy's exception (reportError, the seat made Ready as it
    // stands), which would turn a broken walk into a silent pass — every exception here is recorded and fails the test
    const walk = (m, ps) => {
      {
        preps++;
        m.autoPickPersonalChoice?.(ps, 'bot');
        let known = new Set(collect(m, { limit: 50 }));      // what already fails before the walk is not the walk's
        let shaped = null;
        if (rand() < SHAPE) {
          shaped = shape(m, ps, C, rand); shapes++;
          const v = newViolations(collect, m, known);
          if (v.length) grantBroken.push({ seed, round: m.round, shaped, v });
          known = new Set(collect(m, { limit: 50 }));
        }
        let froze = false; const fielded = new Set(), benched = new Set(), linked = new Set();
        const n = 1 + Math.floor(rand() * STEPS);
        for (let s = 0; s < n; s++) {
          const phase = ps.offers?.length && !(OFFER_WAIT && offerBlocked(ps)) ? 'offer' : 'econ';
          let cands = C.enumerate(m, ps, C.context(m, ps), phase, { frozeThisPrep: froze, fielded, benched, linked });
          if (NO_ITEM_SELL && phase === 'econ') cands = cands.filter((c) => !(c.act.kind === 'sell' && ps.find(c.act.uid)?.piece?.kind === 'item'));
          const moves = cands.filter((c) => c.act.kind !== 'end');
          if (!moves.length) break;
          // a kind first, then one of its candidates: sells (one per piece) would otherwise crowd out the rest
          const kinds = [...new Set(moves.map((x) => x.act.kind))];
          const kind = kinds[Math.floor(rand() * kinds.length)];
          const ofKind = moves.filter((x) => x.act.kind === kind);
          const c = ofKind[Math.floor(rand() * ofKind.length)];
          const before = { funds: ps.funds, lvl: ps.shop.level, hand: ps.hand.filter(Boolean).length, deployed: ps.deployCount, cap: ps.deployCap };
          const t = tap(ps);
          let ok;
          try { ok = C.apply(m, ps, c); } finally { t.untap(); }
          tally(c.act.kind, ok);
          if (c.act.kind === 'skipOffer' || (!ok && phase === 'offer')) { ps.offers.shift(); ps.dirty?.(); }
          if (!ok) {
            failures.push({ seed, round: m.round, phase, shaped, act: c.act, what: C.describe(m, ps, c), before, engine: t.log.map((e) => ({ call: e.call, args: short(e.args), r: e.threw ?? short(e.r) })) });
            continue;
          }
          if (c.act.kind === 'freeze') froze = true;
          if (c.act.kind === 'field') fielded.add(c.act.uid);
          if (c.act.kind === 'bench') benched.add(c.act.uid);
          if (c.act.kind === 'link') linked.add(c.act.source);
          const bad = newViolations(collect, m, known);
          if (bad.length) { broken.push({ seed, round: m.round, shaped, act: c.act, what: C.describe(m, ps, c), bad }); for (const b of bad) known.add(b); }
        }
      }
    };
    strat.prepBegin = function* (m, ps) {
      if (ps.alive && !ps.ready && rand() < P) {
        try { walk(m, ps); } catch (e) { walkErrors.push({ seed, round: m.round, err: String(e?.stack || e).split('\n').slice(0, 4).join(' | ') }); }
      }
      yield* AI.strategy.prepBegin(m, ps);
      const rec = AI.stateOf?.(ps)?.prep;
      if (rec?.fails) netFails.push({ seed, round: m.round, fails: rec.fails });
      return null;
    };
    const m = new Match({
      roomCode: 'FUZZ', mode: 'solo', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
      seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
      seed, data, log: { info() {}, debug() {}, warn() {}, error() {} },
      scheduler: new VirtualScheduler(), botRehearsal: 0, botStrategy: strat, botStrategySeats: {}, clientCombat: true,
      send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
    });
    AI.setup(m, m.order[0]);
    m.start();
    await runMatch(m, () => summary != null, { maxSteps: 5e6 });
    games++;
    ends.push({ seed, round: m.round, victory: !!summary?.victory, reason: summary?.reason ?? null });
    for (const e of m.errors || []) engineErrors.push({ seed, label: e.label, message: e.message, stack: e.stack });
    try { m.dispose(); } catch { /* done */ }
  }
  const res = { games, preps, shapes, walkErrors, engineErrors, ends, cover, failures, broken, grantBroken, netFails };
  if (process.env.FUZZ_OUT) fs.writeFileSync(process.env.FUZZ_OUT, JSON.stringify(res, null, 1));
  return res;
}

let RES;
test.before(async () => { RES = await fuzz(); });

test('the walk itself ran without an exception', () => {
  assert.equal(RES.walkErrors.length, 0, `${RES.walkErrors.length} walk exception(s), e.g. ${JSON.stringify(RES.walkErrors[0])}`);
});

test('the engine reported no error (a strategy exception it caught, a timer, a dispatch)', () => {
  const e = RES.engineErrors[0];
  assert.equal(RES.engineErrors.length, 0, `${RES.engineErrors.length} engine error(s), e.g. seed ${e?.seed} ${e?.label}: ${e?.message}\n${e?.stack}`);
});

test('coverage: the walk executed candidates of the main kinds', (t) => {
  const kinds = Object.entries(RES.cover).sort().map(([k, v]) => `${k} ${v.tried}${v.refused ? ` (${v.refused} refused)` : ''}`);
  t.diagnostic(`${RES.games} games, ${RES.preps} preps walked (${RES.shapes} shaped); ${kinds.join(', ')}`);
  if (RES.grantBroken.length) t.diagnostic(`shaping broke an engine invariant ${RES.grantBroken.length}× (not counted against the candidates), e.g. ${JSON.stringify(RES.grantBroken[0]).slice(0, 400)}`);
  t.diagnostic(`ends: ${RES.ends.map((e) => `${e.seed} r${e.round} ${e.victory ? 'win' : e.reason}`).join(', ')}`);
  for (const k of ['buy', 'sell', 'refresh', 'level', 'field', 'bench', 'equip']) assert.ok(RES.cover[k]?.tried > 0, `no ${k} candidate was ever executed`);
});

test('every candidate the walk executed was accepted by the engine', () => {
  const byKind = {};
  for (const f of RES.failures) (byKind[f.act.kind] ??= []).push(f);
  const lines = Object.entries(byKind).map(([k, fs_]) => `${k}: ${fs_.length}× — e.g. seed ${fs_[0].seed} r${fs_[0].round} ${fs_[0].what} | engine ${JSON.stringify(fs_[0].engine)}`);
  assert.equal(RES.failures.length, 0, `${RES.failures.length} refused candidate(s):\n${lines.join('\n')}`);
});

test('the engine invariants (invariants.js) hold after every accepted action', () => {
  const lines = RES.broken.slice(0, 10).map((b) => `seed ${b.seed} r${b.round} ${b.what}: ${b.bad.join('; ')}`);
  assert.equal(RES.broken.length, 0, `${RES.broken.length} action(s) broke an invariant:\n${lines.join('\n')}`);
});

test('the net itself never had a step refused (its own preps after the walk)', () => {
  assert.equal(RES.netFails.length, 0, `failed net steps: ${RES.netFails.slice(0, 10).map((x) => `seed ${x.seed} r${x.round} ×${x.fails}`).join(', ')}`);
});
