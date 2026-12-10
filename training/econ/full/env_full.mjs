// Battle-free economy environment, full control (2026-11-29: every prep decision except placement is the
// model's): 规程 20, band 复奏 (band_bonus). Each prep step the policy scores every legal candidate (cands.mjs: buy, sell,
// refresh, level, freeze, field, bench, equip, reward offer, end; 机变 cards through pickCard); the legacy layout then
// places the fielded set. Battles are empty; estimated in-battle layers (rates.json) and 乌萨斯 temp layers are injected at
// the next prep start; kill bounties pay with the legacy kill-chance estimate (empty battles never kill), perfect bounties
// pay as the empty battle is perfect. The lineup is scored at every prep end (ECON_SCORE, default score6.mjs).
// The out-of-battle rules (empty battles, estimated layers, bounty coins) are ../rules.mjs — the same as the manual server.
// Bots fight with the chosen skills (../loadout.json).
// Modes: teacher (legacy plays; its calls are recorded as candidate choices), policy (net decides), dump (+ lineups).
// Placement labels (ECON_TEACH=1, policy mode): at the end of a prep (after the model's decisions and the legacy layout)
// ../../exp/teacher2.mjs searches the fielded set's placement with real battles on sampled normal rounds (ECON_TEACH_PN)
// and every boss round; records go to <out>/pdata.jsonl, the trajectory arrays are not written. The search does not
// change the board (the economy trajectory stays the model's).
// Real battles (ECON_REAL=1, 2026-12-01: now that the placement model is good, train the economy on real battles —
// the battle-free model levelled the shop too early and neglected survival and blocking): the battle-skip rules are off, so
// every normal battle is the game's own (LP loss, in-battle layers, bounty coins, elimination); the Final Assault (live
// layers, LP clock) and, when it opens, the Hidden Core (its prep is the model's) are played out. Placement: the legacy
// layout, plus the scorer's pick (ECON_PICK=<ports>, no measuring) on boss rounds (ECON_REAL_PICK=boss, the default) or on
// every round (all). The game's result replaces the economy score as R: ECON_REAL_SCALE × (FA + HC), each 1 when cleared,
// else the share of the leader pool depleted (0 when never reached). Per-game outcome in games.json `real`.
// Leader time bonus (ECON_REAL_TB_MODE=linear | inverse, 2026-12-02; the reward is ../real_reward.py's): `real` also carries
// faSec / hcSec (when the fight ended, in seconds of the in-game 120 s countdown) and faRem / hcRem (the share of that
// countdown left at the kill, 0 without a kill); off or unset: `real` as before.
// Data version (2026-12-02): ECON_VERSION (../version.mjs, default act3autochess@V3_1 — unchanged); another version (V3_1_1) plays on
// that version's data with its remapped tables (econ/versions/<tag>/: vocab, cycle_dps2, zones, rates, loadout).
// 选择自编 (ECON_DIY=1, 2026-12-02, diy.mjs): the policy decides which 自选 operators (and skills) the seat brings at
// CUSTOM_CHECK — tier 5 then tier 6, up to 2 each, or stop — and the game's own 自选 stock / shop rolls / rewards / grants
// follow; needs a widened net (rl/widen_diy.py: 13th type row, 62 more observation columns). Unset: no 自选, as before.
// games.json `diy`: the picks [tier, charId, skill, module, slot] and the candidates per bring step.
// Generator picker (ECON_GEN=<ports>, 2026-12-02, with ECON_REAL=1): the placement generator's servers
// (../../train/gen/serve_gen.py) pick the layout instead of ECON_PICK's edit picker, on the same rounds (ECON_REAL_PICK=all:
// every round, else boss rounds); ECON_GEN_MODE a | b and ECON_GEN_K override the servers' defaults. The game's own rules
// check the plan before it is applied (teacher2.mjs genPick). `real.picks` entries: [round, changed, applied, v5r gain,
// mode, src, fallback]. Unset: as before.
// Compact R14 lineup (ECON_LINEUP14=1, 2026-12-02, with ECON_REAL=1; for eval_stats.py): `real.l14` = { bonds: {bondId: [members,
// tier, layers]} (the bonds dump's lineups.json keeps: active or with layers), board: [[chessId, [itemIds]]] } at the end of the
// round-14 (Final Assault) prep, the moment of dump's r = 14 lineup; absent for games that did not reach it. Unset: as before.
// usage: node env_full.mjs <out_dir> <teacher|policy|dump> <games> <seed0> [net] [greedy=0] [jobs]
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';
import fs from 'node:fs';
import os from 'node:os';
import { VERSION, econPath } from '../version.mjs';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const GF = process.env.GF_SIM || fileURLToPath(new URL('../../../third_party/GarrisonFarm/garrison_sim', import.meta.url));
const MODE = process.env.ECON_MODE || 'mode_single_20';
const BAND = process.env.ECON_BAND || 'band_bonus';
const SCORE = process.env.ECON_SCORE || 'score7.mjs';
const SELF = fileURLToPath(import.meta.url);
const HERE = fileURLToPath(new URL('.', import.meta.url));
const ECON = fileURLToPath(new URL('..', import.meta.url));

if (!isMainThread) {
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { PlayerState } = await import(R('server/match/PlayerState.js'));
  const { checkLoadout } = await import(R('shared/protocol.js'));
  const rules = await import(pathToFileURL(`${ECON}rules.mjs`).href);
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { bannedChessForBonds, SharedPool } = await import(R('server/match/pool.js'));
  const { getData } = await import(R('server/data.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
  const B = await import(R('server/match/bot.js'));
  const X = await import(pathToFileURL(`${GF}/gfexec.mjs`).href);
  const C = await import(pathToFileURL(`${HERE}cands.mjs`).href);
  const { loadPolicy, forward: forwardRef, forwardFast, forwardTable, sample } = await import(pathToFileURL(`${HERE}policy.mjs`).href);
  // ECON_FASTFWD (default 2 since 2026-11-29: use it in the running fine-tunes): 0 = reference forward and the full
  // score breakdown, 1 = sparse forward (bit-identical), 2 = + candidate lookup tables (rounding-level differences);
  // ECON_FWDCHECK=1 runs the reference and the sparse forward and stops on any difference
  const FASTFWD = process.env.ECON_FASTFWD ?? '2';
  const forward = process.env.ECON_FWDCHECK === '1' ? (pol, obs, cands) => {
    const a = forwardRef(pol, obs, cands), b = forwardFast(pol, obs, cands);
    if (!Object.is(a.value, b.value) || a.logits.some((v, i) => !Object.is(v, b.logits[i]) && !(v === 0 && b.logits[i] === 0))) throw new Error(`fast forward differs: value ${a.value} vs ${b.value}`);
    return a;
  } : FASTFWD === '2' ? forwardTable : FASTFWD === '1' ? forwardFast : forwardRef;   // 2: lookup tables (float-rounding differences only)
  const { frontOf } = await import(R('server/sim/dir.js'));
  const { scoreLineup } = await import(pathToFileURL(`${ECON}${SCORE}`).href);
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const V = C.vocab(data);
  const RATES = JSON.parse(fs.readFileSync(econPath('rates.json'), 'utf8'));
  const GAR = new Map((Array.isArray(data.garrisons) ? data.garrisons : Object.values(data.garrisons || {})).map((g) => [g.garrisonId, g]));
  const W = workerData.cfg;
  const pol = W.net ? loadPolicy(W.net, V) : null;
  let BANS = null;                                           // whether the observation carries the match's bans (set on first encode)
  let DIYOBS = false;                                        // … and the 选择自编 block (diy.mjs; a widened net's input)
  const DIYM = W.diy ? await (await import(pathToFileURL(`${HERE}diy.mjs`).href)).makeDiy({ REPO, data }) : null;
  const DIY_OBS = 62;                                        // diy.mjs DIY_OBS
  const TEACH = !W.real && (W.teach || W.pick) ? await (await import(pathToFileURL(`${ECON}../exp/teacher2.mjs`).href)).makeTeacher({ REPO, Match, data, W: W.teach || { PN: 0, BN: 0, BB: 0, S: 1, LAM: 0.5 } }) : null;
  // ECON_REAL: the scorer picker (teacher2.pick without its measuring battles); boss-fight live layers (patches.mjs) either way
  const PICKER = W.real && W.pick && !W.gen ? await (await import(pathToFileURL(`${ECON}../exp/teacher2.mjs`).href)).makeTeacher({ REPO, Match, data, W: { PN: 0, BN: 0, BB: 0, S: 1, LAM: 0.5 } }) : null;
  // ECON_GEN: the generator picker (teacher2.genPick; makeTeacher applies the boss-fight live layers as above)
  const GEN = W.real && W.gen ? await (await import(pathToFileURL(`${ECON}../exp/teacher2.mjs`).href)).makeTeacher({ REPO, Match, data, W: { PN: 0, BN: 0, BB: 0, S: 1, LAM: 0.5 } }) : null;
  if (W.real && !PICKER && !GEN) { const { Battle } = await import(R('server/sim/Battle.js')); (await import(pathToFileURL(`${ECON}../exp/patches.mjs`).href)).apply({ Match, Battle, data }, { bossLayers: true }); }
  if (W.real) {
    // the share of the leader pool depleted when a Final Assault / Hidden Core ends (and the team LP then)
    const ff = Match.prototype._finishFinal;
    Match.prototype._finishFinal = function (hidden, resultOf) {
      const k = hidden ? 'hc' : 'fa'; const sh = (this._econShare ??= {});
      if (this.bossPool && sh[k] == null) {
        const p = this.bossPool; sh[k] = p.maxHp > 0 ? Math.max(0, Math.min(1, 1 - p.hp / p.maxHp)) : 0; sh[k + 'Lp'] = this.teamLp;
        if (W.realTime) {
          // the time bonus (real_reward.py): when the fight ended, in seconds of the in-game clock — the boss field's clock
          // (the FieldRunner's master clock, ticks × TICK game s) / combatTimeScale (2 game s per real s; the HUD's
          // countdown runs levelMaxPlayTime = 120 of these seconds) — and the share of that countdown left then if the
          // leader died: max(0, 1 − sec / levelTime); no level time in the data: the overtime start
          // (bossOvertimeAfterReal). 0 when not killed (the engine's own victory test) or killed after the countdown (solo:
          // = in the overtime drain)
          const gt = this.runner ? this.runner.time : null;
          const kill = this._finalEnding ? this._finalEnding === 'cleared' : p.hp <= 0;
          const sec = gt == null ? null : gt / this.gd.combatTimeScale;
          const tot = this.gd.bossLevelTime(this.round) ?? this.gd.bossOvertimeAfterReal;
          sh[k + 'Sec'] = sec == null ? null : +sec.toFixed(2);
          sh[k + 'Rem'] = sec == null ? null : kill ? +Math.max(0, 1 - sec / tot).toFixed(4) : 0;
        }
      }
      return ff.call(this, hidden, resultOf);
    };
  }

  let wrs = 0x9e3779b9;                                      // the rules' random draws (bounty coins): one stream per worker
  rules.install({ Match, PlayerState, garrisons: Array.isArray(data.garrisons) ? data.garrisons : Object.values(data.garrisons || {}), rng: () => ((wrs = (Math.imul(wrs, 1664525) + 1013904223) >>> 0) / 4294967296), forceBondGroup: 0, noBotDiy: !W.diy, realBattles: !!W.real });   // always 第一组 (5 core bonds banned at random), no 自选 roster (ECON_DIY: the policy's, teacher: the game's bot)
  const LOADOUT = (() => { try { return JSON.parse(fs.readFileSync(econPath('loadout.json'), 'utf8')); } catch { return {}; } })();
  const bucket = (r) => (r <= 5 ? 0 : r <= 9 ? 1 : 2);
  const enemiesOf = (wave) => (wave?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
  const tryDo = (f) => { try { return C.okR(f()); } catch { return false; } };

  async function one(t) {
    wrs = (Math.imul(t.seed ^ 0x27d4eb2f, 2246822519) ^ 0x9e3779b9) >>> 0;   // the rules' stream per game (runs reproducible per seed)
    let rs = ((t.seed * 2654435761) ^ Math.imul(+(process.env.ECON_SALT || 0), 0x9e3779b1)) >>> 0;   // ECON_SALT: another policy-sampling stream for the same seed (rules stay the same)
    const rnd = () => ((rs = (rs * 1664525 + 1013904223) >>> 0) / 4294967296);
    const traj = [];
    const scores = [];
    let phi = 0, done = false, lineup = null, l14 = null;
    let st = { refreshes: 0, buys: 0, sells: 0, steps: 0 };
    let lastScore = null;
    const D0 = X.obsSize(data.gd || { visibleChess: [] });   // placeholder, fixed per match below
    let obsDim = 0;

    let diyState = null, diyRec = null;                     // 选择自编 in progress (diy.mjs) / its record for games.json
    const encode = (m, ps, ctx, phase) => {
      const gd = ps.gd || m.gd;
      const base = X.obsSize(gd), ext = C.extraSize(gd);
      // this match's bans (C.encodeBans) are appended when the policy's input has room for them (nets from full4 on);
      // without a policy, ECON_BANOBS=1 adds them. A widened net (rl/widen_diy.py) has the 选择自编 block after them
      // (without a policy: ECON_DIY=1 adds both).
      if (BANS == null) {
        const w = pol ? pol.P['s0.w'].shape[1] : -1;
        DIYOBS = pol ? w === base + ext + C.banSize() + DIY_OBS : !!W.diy;
        BANS = pol ? w === base + ext + C.banSize() || DIYOBS : W.banObs || !!W.diy;
        if (W.diy && pol && !DIYOBS) throw new Error(`ECON_DIY=1: the net's input is ${w} wide, not ${base + ext + C.banSize() + DIY_OBS} (bans + 选择自编 block): widen it with rl/widen_diy.py`);
      }
      obsDim = base + ext + (BANS ? C.banSize() : 0) + (DIYOBS ? DIY_OBS : 0);
      const obs = new Float32Array(obsDim);
      X.encode(m, ps, X.view(m, ps), st, obs.subarray(0, base));
      C.encodeExtra(m, ps, ctx, phase, lastScore, obs, base);
      if (BANS) C.encodeBans(m, ps, gd, obs, base + ext);
      if (DIYOBS && DIYM) DIYM.encode(m, ps, phase === 'diy' ? diyState : null, obs, base + ext + C.banSize());
      return obs;
    };
    const record = (obs, cands, a, logp, value, round) => { traj.push({ obs, cands: cands.map((c) => ({ t: c.t, A: c.A, B: c.B, I: c.I, Y: c.Y, dyn: c.dyn })), a, logp, value, round, phi }); };
    /** the policy picks one candidate (and the step is recorded) */
    let decideExtra = {};
    const decide = (m, ps, ctx, phase, cands) => {
      const obs = encode(m, ps, ctx, phase);
      if (cands.length === 1) { record(obs, cands, 0, 0, 0, m.round); if (trace && cands[0].act.kind !== 'end') traceActs.push(C.describe(m, ps, cands[0], decideExtra) + '（唯一选项）'); return 0; }
      const { logits, value } = forward(pol, obs, cands);
      let { a, logp } = sample(logits, rnd, !!W.greedy);
      if (W.forceSpend && W.forceSpend.includes(m.round) && cands[a].act.kind === 'end' && ps.funds >= 3 && cands.length > 1) {   // diagnostic
        let bi = -1; for (let i = 0; i < cands.length; i++) if (cands[i].act.kind !== 'end' && (bi < 0 || logits[i] > logits[bi])) bi = i;
        if (bi >= 0) a = bi;
      }
      if (W.diag && m.round >= 12 && cands[a].act.kind === 'end') {   // diagnostic: what the policy passed up when it ended the prep
        const mx = Math.max(...logits); const ex = logits.map((x) => Math.exp(x - mx)); const z = ex.reduce((x, y) => x + y, 0);
        const alt = cands.map((c, i) => [i, ex[i] / z]).filter(([i]) => i !== a).sort((x, y) => y[1] - x[1]).slice(0, 3);
        diag.push({ r: m.round, kind: 'end', funds: ps.funds, pEnd: +(ex[a] / z).toFixed(3), value: +value.toFixed(3), steps: st.steps, alt: alt.map(([i, p]) => [C.describe(m, ps, cands[i], decideExtra), +p.toFixed(3)]) });
      }
      record(obs, cands, a, logp, value, m.round);
      if (trace) traceActs.push(C.describe(m, ps, cands[a], decideExtra));
      return a;
    };

    function scoreNow(m, ps) {
      const sc = scoreLineup(ps.gd || m.gd, ps, { round: m.round, enemies: enemiesOf(m.wave || m.bossGroupOf?.(ps)?.wave), bossId: m.bossId, breakdown: FASTFWD === '0' });   // the buff list is display-only; skipped with the fast paths
      return sc;
    }
    function finishPrep(m, ps) {
      if (W.diag && m.round >= 12) {   // diagnostic: free deploy slots, bench, and the score gain of fielding the best bench unit
        try {
          const base = scoreNow(m, ps).total, free = ps.deployCap - ps.deployCount;
          const bench = ps.hand.filter((p) => p && p.kind === 'chess');
          let best = null;
          if (free > 0) for (const p of bench) {
            if (!C.apply(m, ps, { act: { kind: 'field', uid: p.uid } })) continue;
            const g = scoreNow(m, ps).total - base;
            C.apply(m, ps, { act: { kind: 'bench', uid: p.uid } });
            if (!best || g > best[1]) best = [(ps.gd || m.gd).chess(p.id)?.name || p.id, +g.toFixed(2)];
          }
          diag.push({ r: m.round, kind: 'prepEnd', funds: ps.funds, cap: ps.deployCap, fielded: ps.deployCount, bench: bench.length, score: +base.toFixed(1), bestField: best, steps: st.steps });
        } catch (e) { diag.push({ r: m.round, kind: 'prepEnd', err: String(e).slice(0, 200) }); }
      }
      try {
        const sc = scoreNow(m, ps);
        scores.push({ r: m.round, total: sc.total, dmg: sc.dmg, surv: sc.surv, pen: sc.pen });
        phi = W.PHI * sc.total;
        // ECON_LINEUP14=1: the compact R14 lineup (`real.l14`) at the same moment as dump's r = 14 entry (the first, as lineup_bonds.py reads it)
        if (W.l14 && m.round === 14 && !l14) l14 = { bonds: Object.fromEntries(Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b, v]) => [b, [v.count, v.tier, v.layers || 0]])),
          board: [...ps.board.values()].filter((p) => p?.kind === 'chess').map((p) => [p.id, (p.items || []).map((x) => x.id)]) };
        if (W.dump && m.round >= 10) (lineup ??= []).push({ r: m.round, boss: m.bossId, bossPair: sc.boss?.key, funds: ps.funds, lvl: ps.shop.level, lp: ps.lp, score: { total: sc.total, dmg: sc.dmg, surv: sc.surv, pen: sc.pen }, per: sc.per,
          bonds: Object.fromEntries(Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b, v]) => [b, [v.count, v.tier, v.layers || 0]])),
          bench: ps.hand.filter((p) => p && p.kind === 'chess').map((p) => p.id), items: ps.hand.filter((p) => p && p.kind === 'item').map((p) => p.id),
          board: [...ps.board.entries()].filter(([, p]) => p?.kind === 'chess').map(([k, p]) => [k, p.id, p.dir || 'RIGHT', (p.items || []).map((x) => x.id)]) });
        if (trace) {
          const gd2 = ps.gd || m.gd; const cn = (id) => (gd2.chess(id)?.name || id) + (gd2.isGolden(id) ? '★' : '');
          const log = (ps._econLog || []).slice(traceLog0); traceLog0 = (ps._econLog || []).length;
          trace.push({ r: m.round, boss: m.bossId, pair: sc.boss?.key, funds: ps.funds, lvl: ps.shop.level, lp: ps.lp, acts: traceActs, log,
            score: { total: +sc.total.toFixed(1), dmg: +sc.dmg.toFixed(1), surv: +sc.surv.toFixed(1), pen: +sc.pen.toFixed(1) },
            board: [...ps.board.entries()].filter(([, p]) => p?.kind === 'chess').map(([k, p]) => ({ tile: k, name: cn(p.id), dir: p.dir || 'RIGHT', items: (p.items || []).map((x) => gd2.item(x.id)?.name || x.id) })),
            bench: ps.hand.filter((p) => p && p.kind === 'chess').map((p) => cn(p.id)), items: (ps.itemCards?.() || []).map((p) => gd2.item(p.id)?.name || p.id),
            bonds: Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b2, v]) => [gd2.bond?.(b2)?.name || b2, v.count, v.tier, v.layers || 0, !!v.active]),
            links: [...(ps._econLinks || [])].map(([s2, t2]) => [ps.find(s2)?.piece ? cn(ps.find(s2).piece.id) : '?', ps.find(t2)?.piece ? cn(ps.find(t2).piece.id) : '?']),
            per: sc.per.map((p) => ({ name: p.name + (p.elite ? '★' : ''), dps: p.dps, dmg: +p.dmg.toFixed(1) })).sort((x, y) => y.dmg - x.dmg) });
          traceActs = [];
        }
        // labelling plays the match out: the Final Assault and, when reached, the Hidden Core (its prep is the model's too,
        // beyond its training) are fought for real with the teacher's layout; the match result ends the run
        if (TEACH ? m.round > (m.gd.hiddenRound || m.gd.bossRound) : W.real ? false : (!m.wave || m.round >= 14)) done = true;   // TEACH: labelling or picker test; ECON_REAL: until the match ends
      } catch (e) { scores.push({ r: m.round, err: String(e?.stack || e).slice(0, 300) }); done = true; }
    }

    // ---- legacy layout for the fielded set only (no lineup change)
    function* layoutOnly(m, ps) {
      const chosen = C.boardChess(ps).map(([, p]) => p);
      if (!chosen.length) return;
      const plan = yield* B.planLayoutSteps(m, ps, chosen);
      const dirOf = (uid) => (plan && plan.dirs instanceof Map ? plan.dirs.get(uid) : null) ?? 'RIGHT';
      for (const p of [...ps.board.values()]) if (p && p.kind === 'token') { const i = C.freeHandIdx(ps); if (i >= 0) tryDo(() => ps.move(p.uid, { area: 'hand', idx: i })); }
      for (let pass = 0; pass < 3; pass++) {
        let moved = false;
        for (const p of chosen) {
          const k = plan.get(p.uid); if (!k) continue;
          const loc = ps.find(p.uid); if (!loc) continue;
          if (loc.area === 'board' && loc.key === k && (loc.piece.dir || 'RIGHT') === dirOf(p.uid)) continue;
          const [r, c] = k.split(',').map(Number);
          if (tryDo(() => ps.move(p.uid, { area: 'board', row: r, col: c }, dirOf(p.uid))) && loc.key !== k) moved = true;
        }
        if (!moved) break;
      }
      // anything that fell off the board (a swap into the hand): back onto any free tile
      for (const p of chosen) { const loc = ps.find(p.uid); if (loc && loc.area !== 'board' && ps.deployCount < ps.deployCap) C.apply(m, ps, { act: { kind: 'field', uid: p.uid } }); }
      C.autoLinks(m, ps);
      C.placeLinks(m, ps, frontOf);      // prep-time front / behind traits next to their chosen target
    }

    // ---- teacher: record the legacy calls as candidate choices
    let teacherLive = false, phaseNow = 'econ';
    const trace = W.trace ? [] : null; let traceActs = []; let traceLog0 = 0;
    const unmatched = {}; let unmatchedEx = null;
    const pdata = [], lpTrack = [], diag = [], picks = []; let tms = 0, faLp = null;
    let trs = (Math.imul(t.seed ^ 0x5bd1e995, 2654435761)) >>> 0;   // the teacher's own stream (sampling + moves)
    const trnd = () => ((trs = (Math.imul(trs, 1664525) + 1013904223) >>> 0) / 4294967296);
    const wrapTeacher = (m, ps) => {
      if (ps._fullWrapped) return; ps._fullWrapped = true;
      const hook = (name, toCall) => {
        const orig = ps[name].bind(ps);
        ps[name] = (...args) => {
          let pending = null;
          if (teacherLive) {
            const call = toCall(...args);
            if (call) {
              const phase = ps.offers?.length ? 'offer' : 'econ';
              const ctx = C.context(m, ps);
              const cands = C.enumerate(m, ps, ctx, phase);
              const k = C.matchCall(cands, call);
              if (k >= 0) pending = { obs: encode(m, ps, ctx, phase), cands, k };
              else { const key = `${call.kind}@${phase}`; unmatched[key] = (unmatched[key] || 0) + 1; if (call.kind === 'equip' && !unmatchedEx) { const it = ps.find(call.item), tg = ps.find(call.target); unmatchedEx = { item: it?.area + ':' + it?.piece?.id, itemType: (ps.gd || m.gd).item(it?.piece?.id)?.itemType, kind: (ps.gd || m.gd).item(it?.piece?.id)?.kind, target: tg?.area, nItems: tg?.piece?.items?.length, cap: (ps.gd || m.gd).equipSlots?.(tg?.piece?.id) }; } }
            }
          }
          const r = orig(...args);
          if (pending && C.okR(r)) { record(pending.obs, pending.cands, pending.k, 0, 0, m.round); st.steps++; }
          return r;
        };
      };
      hook('buy', (i) => ({ kind: 'buy', idx: i }));
      hook('refresh', () => ({ kind: 'refresh' }));
      hook('levelUp', () => ({ kind: 'level' }));
      hook('freeze', () => ({ kind: 'freeze' }));
      hook('sell', (uid) => ({ kind: 'sell', uid }));
      hook('pickReward', (i) => ({ kind: 'offer', idx: i }));
      hook('equip', (item, target, rep) => (rep == null ? { kind: 'equip', item, target } : null));
      hook('move', (uid, to) => {
        const loc = ps.find(uid); if (!loc || loc.piece.kind !== 'chess') return null;
        if (loc.area === 'hand' && to?.area === 'board') return { kind: 'field', uid };
        if (loc.area === 'board' && to?.area === 'hand') return { kind: 'bench', uid };
        return null;
      });
    };

    const legacyPrep = B.createBotPrepSteps({});
    const strategy = defineBotStrategy({
      id: 'full', base: LEGACY_BOT,
      pickBand(m, ps) { return m.gd.bandIds().includes(BAND) && !m.bandTaken(BAND, ps.playerId) ? BAND : B.botPickBand(m, ps); },
      pickCard(m, ps, cards, available) {
        const killChance = (k) => { try { return B.bountyKillChance(m, ps, k); } catch { return 0.5; } };
        const ctx = C.context(m, ps);
        const cands = C.enumerate(m, ps, ctx, 'card', { cards, available, killChance });
        if (t.mode === 'teacher' || !pol) {
          const pick = LEGACY_BOT.pickCard(m, ps, cards, available);
          const k = cands.findIndex((c) => c.act.idx === pick);
          if (t.mode === 'teacher' && k >= 0) record(encode(m, ps, ctx, 'card'), cands, k, 0, 0, m.round);
          return pick;
        }
        if (!cands.length) return available[0];
        decideExtra = { cards }; const pick = cands[decide(m, ps, ctx, 'card', cands)].act.idx; decideExtra = {};
        return pick;
      },
      *prepBegin(m, ps, o) {
        m.botRehearsal = 0;
        if (W.real && ps.alive) lpTrack.push([m.round, ps.lp]);   // LP at every prep start (after the last battle's loss)
        st = { refreshes: 0, buys: 0, sells: 0, steps: 0 };
        lastScore = (() => { try { return scoreNow(m, ps); } catch { return null; } })();
        if (t.mode === 'teacher') { wrapTeacher(m, ps); teacherLive = true; return yield* legacyPrep.prepBegin(m, ps, o); }
        if (!ps.alive || ps.ready) return null;
        m.autoPickPersonalChoice?.(ps, 'bot');
        let steps = 0, fails = 0, froze = false;
        const fieldedNow = new Set(), benchedNow = new Set(), linkedNow = new Set();
        while (steps < 160) {
          const phase = ps.offers?.length ? 'offer' : 'econ';
          const ctx = C.context(m, ps);
          const cands = C.enumerate(m, ps, ctx, phase, { frozeThisPrep: froze, fielded: fieldedNow, benched: benchedNow, linked: linkedNow });
          const k = decide(m, ps, ctx, phase, cands);
          const c = cands[k]; steps++; st.steps++;
          if (c.act.kind === 'end') break;
          const ok = C.apply(m, ps, c);
          if (c.act.kind === 'skipOffer' || (!ok && phase === 'offer')) { ps.offers.shift(); ps.dirty?.(); }
          if (ok) {
            if (c.act.kind === 'freeze') froze = true;
            if (c.act.kind === 'field') fieldedNow.add(c.act.uid);
            if (c.act.kind === 'bench') benchedNow.add(c.act.uid);
            if (c.act.kind === 'link') linkedNow.add(c.act.source);
            if (c.act.kind === 'refresh') st.refreshes++;
            if (c.act.kind === 'buy') st.buys++;
            if (c.act.kind === 'sell') st.sells++;
            if (['field', 'bench', 'sell', 'equip', 'buy', 'offer'].includes(c.act.kind)) lastScore = (() => { try { return scoreNow(m, ps); } catch { return lastScore; } })();
          } else if (++fails > 12) break;
          if (steps % 6 === 0) yield;
        }
        yield* layoutOnly(m, ps);
        return null;
      },
      *prepEnd(m, ps, job) {
        if (t.mode === 'teacher') {
          if (teacherLive) { const ctx = C.context(m, ps); const cands = C.enumerate(m, ps, ctx, 'econ'); record(encode(m, ps, ctx, 'econ'), cands, 0, 0, 0, m.round); }
          teacherLive = false;
          C.autoLinks(m, ps);
          // score once the legacy prep is through (its resolveTemp is the last step before Ready)
          const ret = yield* legacyPrep.prepEnd(m, ps, job);
          return ret;
        }
        if (!ps.alive || ps.ready) return;
        // B.resolveTemp starts the legacy Final Assault item hunt on the boss round (faItemHunt: sells the bench, refreshes,
        // buys and equips damage items with the leftover funds) — a legacy decision after the model's END; it is marked done
        // so only the temp pieces are resolved (default since 2026-11-29; ECON_NOHUNT=0 restores the hunt)
        if (W.noHunt) ps._botFaHunt = m.round;
        try { B.resolveTemp(m, ps); } catch { /* none */ }
        if (W.forceField && W.forceField.includes(m.round)) {   // diagnostic: field the best bench unit into every free slot
          for (let k = 0; k < 3 && ps.deployCount < ps.deployCap; k++) {
            const base = scoreNow(m, ps).total; let best = null;
            for (const p of ps.hand.filter((q) => q && q.kind === 'chess')) {
              if (!C.apply(m, ps, { act: { kind: 'field', uid: p.uid } })) continue;
              const g = scoreNow(m, ps).total - base; C.apply(m, ps, { act: { kind: 'bench', uid: p.uid } });
              if (!best || g > best[1]) best = [p.uid, g];
            }
            if (!best || best[1] <= 0 || !C.apply(m, ps, { act: { kind: 'field', uid: best[0] } })) break;
          }
        }
        if (C.freeHandIdx(ps) < 0) { try { B.freeHandSlot(m, ps); } catch { /* keep */ } }
        if (W.real && !m.wave && m.round === m.gd.bossRound) faLp = ps.lp;
        if (W.real && lpTrack.length && lpTrack[lpTrack.length - 1][0] === m.round) lpTrack[lpTrack.length - 1].push(ps.shop.level, ps.deployCount, ps.deployCap);   // [round, LP at prep start, shop level, fielded, deploy cap]
        if (PICKER && (W.pick.all || !m.wave)) {
          // ECON_REAL: the scorer moves / turns the fielded pieces (normal rounds only past the gate), the pick is played
          const t0 = performance.now();
          try {
            const r = PICKER.pick(m, ps, trnd, { ...W.pick, noEval: true });
            if (r) { const ok = r.changed ? PICKER.apply(m, ps, r.pick) : false; picks.push([m.round, r.changed ? 1 : 0, ok ? 1 : 0, +(r.vPick - r.vStart).toFixed(3)]); }
          } catch (e) { picks.push([m.round, -1, 0, 0, String(e?.message || e).slice(0, 200)]); }
          tms += performance.now() - t0;
        }
        if (GEN && (W.gen.all || !m.wave)) {
          // ECON_GEN: the generator server's layout (checked with the game's rules, applied; a failure keeps the built-in one)
          const t0 = performance.now();
          try { const r = GEN.genPick(m, ps, W.gen); if (r) picks.push(r.rec); } catch (e) { picks.push([m.round, -1, 0, 0, String(e?.message || e).slice(0, 200)]); }
          tms += performance.now() - t0;
        }
        if (TEACH && W.pick) {
          // scorer picker test: pick without battles, measure pick vs start (paired seeds); boss picks are played for real
          const t0 = performance.now();
          try {
            let lpSet = null;
            const h = (k) => ((Math.imul(t.seed ^ (m.round * 40503), 2654435761) ^ Math.imul(k, 0x9e3779b9)) >>> 0) / 4294967296;   // same draw in every arm
            if (!m.wave && m.round === m.gd.bossRound && h(1) < (W.pick.bossLowLp ?? 0.5)) { lpSet = 4 + Math.floor(h(2) * 21); ps.lp = Math.min(ps.lp, lpSet); ps.dirty?.(); }
            const r = TEACH.pick(m, ps, trnd, W.pick);
            if (r) { if (r.boss && r.changed) r.applied = TEACH.apply(m, ps, r.pick); r.lpSet = lpSet; pdata.push(r); }
          } catch (e) { pdata.push({ round: m.round, err: String(e?.stack || e).slice(0, 400) }); }
          tms += performance.now() - t0;
        } else if (TEACH) {
          const t0 = performance.now();
          try {
            // the battle-free economy never loses LP; half the Final Assaults are fought at a random 4–24 LP instead
            // (the boss fight's LP clock depends on it) so the placement data covers low LP as well
            let lpSet = null;
            if (!m.wave && m.round === m.gd.bossRound && trnd() < (W.teach.bossLowLp ?? 0.5)) { lpSet = 4 + Math.floor(trnd() * 21); ps.lp = Math.min(ps.lp, lpSet); ps.dirty?.(); }
            const { rec, lp, leaks } = TEACH.label(m, ps, trnd);
            if (rec && lpSet != null) rec.lpSet = lpSet;
            if (lp != null) lpTrack.push([m.round, +lp.toFixed(2), +leaks.toFixed(1)]);
            // a boss fight is played for real with the teacher's layout (it decides the Hidden Core and its boss-fight layers)
            if (rec) { if (rec.boss) rec.applied = TEACH.apply(m, ps, rec.best); pdata.push(rec); }
          } catch (e) { pdata.push({ round: m.round, err: String(e?.stack || e).slice(0, 400) }); }
          tms += performance.now() - t0;
        }
        finishPrep(m, ps);
        m.autoPickPersonalChoice?.(ps, 'bot');
        tryDo(() => ps.setReady(true));
      },
    });
    // teacher: score after the legacy prep (its own Ready) — hook the ready call
    let summary = null;
    const m = new Match({
      roomCode: 'EF', mode: 'solo', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
      seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
      seed: t.seed, data, log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0,
      botStrategy: strategy, botStrategySeats: {}, send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
    });
    // hard-ban curriculum (2026-11-29: train more games where the main lines' bonds are greyed; evaluation keeps
    // the natural draw): ECON_HARDBAN=p greys 精准 and 奥术 in a fraction p of the games (chosen by seed), each replacing
    // another drawn add-on so the match still greys 5; the operator bans and the shared pool follow
    let hardBan = false;
    if (W.hardBan > 0 && ((Math.imul(t.seed ^ 0x5bd1e995, 2654435761) >>> 0) / 4294967296) < W.hardBan) {
      const want = ['preciShip', 'arcaneShip']; const drawn = [...m.disabledBonds];
      let h = (Math.imul(t.seed, 0x27d4eb2f) >>> 0);
      for (const b of want) {
        if (drawn.includes(b)) continue;
        const others = drawn.map((x, i) => [x, i]).filter(([x]) => !want.includes(x));
        if (!others.length) { drawn.push(b); continue; }
        drawn[others[h % others.length][1]] = b; h = (Math.imul(h, 1664525) + 1013904223) >>> 0;
      }
      m.disabledBonds = drawn.sort();
      m.bannedChess = bannedChessForBonds(m.gd, m.disabledBonds, m.staticInactiveBonds);
      m.pool = new SharedPool(m.gd, { banned: m.bannedChess });
      hardBan = true;
    }
    if (DIYM && pol && t.mode === 'policy') {
      // 选择自编: the AI seat's bring is the policy's (phases.js enterCustomCheck → _applyDiyBring with these slots)
      m._diyChoice = (ps) => {
        if (!ps.isBot) return Match.prototype._diyChoice.call(m, ps);
        const r = DIYM.bring(m, ps, V, (s2, cands) => { diyState = s2; try { return decide(m, ps, C.context(m, ps), 'diy', cands); } finally { diyState = null; } });
        diyRec = r.rec;
        if (r.slots.length) {
          // where the brought pieces come from (games.json diy.draws): every pool draw that returns one, by its caller —
          // the shop's rolls (economy.js), the promotion / merge reward (pushRewardOffer) or a random grant (effects, choices)
          const roll = m.pool.roll.bind(m.pool), draws = (diyRec.draws = {});
          m.pool.roll = (...a) => {
            const id = roll(...a);
            if (id && ps.diyPickOf(id)) {
              const sk = String(new Error().stack);
              const k = `${/player\/economy\.js/.test(sk) ? 'shop' : /pushRewardOffer/.test(sk) ? 'reward' : 'grant'}${(ps.gd || m.gd).tierOf(id)}`;
              draws[k] = (draws[k] || 0) + 1;
            }
            return id;
          };
        }
        return r.slots;
      };
    }
    if (t.mode === 'teacher') {
      const ps0 = () => m.order[0];
      const origStart = m.start.bind(m);
      m.start = (...a) => {
        const r = origStart(...a);
        const ps = ps0();
        const sr = ps.setReady.bind(ps);
        ps.setReady = (on) => { if (on && !ps.ready) finishPrep(m, ps); return sr(on); };
        return r;
      };
    }
    m.start();
    if (Object.keys(LOADOUT).length) {
      const ps = m.order[0]; const res = checkLoadout(LOADOUT, (id) => (ps.gd || m.gd).chess(id));
      if (res && res.ok) ps.loadout = Object.freeze(Object.fromEntries(Object.entries(res.loadout).map(([id, e]) => [id, Object.freeze({ skill: e.skill, module: e.module ?? null })])));
    }
    if (W.potential || W.cultivate) {
      // ECON_POTENTIAL=<1–6> (2026-12-02: train without potential): every operator the player owns fights at that
      // 潜能; ECON_CULTIVATE=<rarity>=<0–3>,…,*=<0–3> (6★ keep full 练度, the others none → "6=3,*=0") sets the 练度
      // by the character's rarity — both through the game's per-player `ps.ops` (shared/potential.js cultivationOf; an unset
      // field keeps its default, 潜能 6 / 练度 3). Covers the season's chess and the 自选 pool (stand-ins and prototypes have
      // neither anyway).
      const ps = m.order[0]; const rar = new Map();
      for (const r of Object.values(data.chess || {})) if (r && typeof r.charId === 'string' && Number.isInteger(r.rarity)) rar.set(r.charId, r.rarity);
      const dops = data.backups?.diy?.operators || {};
      for (const c of (data.backups?.diy?.ownedPool || [])) if (typeof c === 'string' && !rar.has(c)) rar.set(c, dops[c]?.rarity ?? null);
      const cult = (rr) => (W.cultivate ? (W.cultivate[rr] ?? W.cultivate['*']) : undefined);
      ps.ops = Object.freeze(Object.fromEntries([...rar.keys()].sort().map((c) => {
        const e = {}; if (W.potential) e.potential = W.potential;
        const cv = cult(rar.get(c)); if (Number.isInteger(cv)) e.cultivate = cv;
        return [c, Object.freeze(e)];
      })));
    }
    await runMatch(m, () => done || summary != null, { maxSteps: 5e6 });
    const ps = m.order[0];
    const scoredR = TEACH ? scores.filter((s) => s.r <= (m.gd.bossRound || 14)) : scores;
    const final = scoredR.length ? scoredR[scoredR.length - 1] : { total: 0 };
    const latePen = scores.filter((s) => s.r >= 8 && s.r <= 13).reduce((a, s) => a + (s.pen || 0), 0);
    let real = null, Rreal = null;
    if (W.real) {
      const sh = m._econShare || {};
      const fa = summary?.victory ? 1 : (sh.fa ?? 0), hc = summary?.hiddenCleared ? 1 : (sh.hc ?? 0);
      Rreal = W.realScale * (fa + hc);
      real = { win: summary ? !!summary.victory : null, hid: !!m.hiddenReached, hcl: summary ? !!summary.hiddenCleared : null, fa: +fa.toFixed(4), hc: +hc.toFixed(4),
        faLp, faEndLp: sh.faLp ?? null, hidSum: m.hiddenLayerSum ?? null, dead: ps ? !ps.alive && m.round < m.gd.bossRound : null, round: m.round, lp: lpTrack, lvl: ps?.shop?.level, picks: picks.length ? picks : undefined, pickMs: Math.round(tms) };
      // the time bonus's fields (W.realTime): null when the fight was not reached
      if (W.realTime) Object.assign(real, { faSec: sh.faSec ?? null, faRem: sh.faRem ?? null, hcSec: sh.hcSec ?? null, hcRem: sh.hcRem ?? null });
      if (W.l14 && l14) real.l14 = l14;   // ECON_LINEUP14=1, games alive at the end of the R14 prep
      // ECON_LINEUP14=1: the final lineup `real.lend` (same shape as l14) at the match end — after the Final Assault and the
      // Hidden Core, whose layer gains the game writes into the player's own layers; only for games that reached the Final
      // Assault (l14 written) — a player out earlier has an emptied board (2026-12-02: the final lineup and the layers
      // once the Hidden Core is over)
      if (W.l14 && ps && l14) real.lend = { bonds: Object.fromEntries(Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b, v]) => [b, [v.count, v.tier, v.layers || 0]])),
        board: [...ps.board.values()].filter((p) => p?.kind === 'chess').map((p) => [p.id, (p.items || []).map((x) => x.id)]) };
    }
    if (W.diy) {
      // the policy's bring (diy.mjs) or, in teacher mode, the game bot's (synthesizeBotRoster + its rank); the stock left at the end
      const brought = (ps?.diyBring || []).filter((id) => ps.diy?.[id]);
      diyRec = { ...(diyRec || { picks: brought.map((id) => [(ps.gd || m.gd).tierOf(id), ps.diy[id].charId, ps.diy[id].skillIndex, ps.diy[id].uniEquipId ?? null, id]), steps: [], game: true }), stock: ps?.diyStock ? ps.diyStock.snapshot() : null };
    }
    const res = { seed: t.seed, hardBan, band: ps?.bandId, rounds: m.round, R: Rreal ?? (final.total || 0) - latePen, real, final, latePen, scores, injected: { bounty: ps?._econBounty || 0 }, n: traj.length, lineup: lineup || null, err: scores.find((s) => s.err)?.err || null, D: obsDim, unmatched, unmatchedEx, trace, diag: W.diag ? diag : null,
      pdata: TEACH ? pdata.map((s) => ({ ...s, match: { seed: t.seed, R: (final.total || 0) - latePen, rounds: m.round, win: summary ? !!summary.victory : null, hidden: !!m.hiddenReached, hidSum: m.hiddenLayerSum, hiddenCleared: summary ? !!summary.hiddenCleared : null } })) : null, tms,
      fin: TEACH ? { win: summary ? !!summary.victory : null, hidden: !!m.hiddenReached, hidSum: m.hiddenLayerSum, hiddenCleared: summary ? !!summary.hiddenCleared : null, round: m.round, lpTrack } : null,
      diy: W.diy ? diyRec : undefined };
    if (traj.length && !TEACH) {
      const n = traj.length, D = traj[0].obs.length, K = traj.reduce((s, x) => s + x.cands.length, 0);
      const obs = new Float32Array(n * D), a = new Int16Array(n), logp = new Float32Array(n), value = new Float32Array(n), round = new Int16Array(n), phiA = new Float32Array(n), kc = new Int32Array(n);
      const ct = new Uint8Array(K), cA = new Uint16Array(K), cB = new Uint16Array(K), cI = new Uint16Array(K), cY = new Uint8Array(K), cd = new Float32Array(K * C.DYN);
      let q = 0;
      traj.forEach((s, i) => {
        obs.set(s.obs, i * D); a[i] = s.a; logp[i] = s.logp; value[i] = s.value; round[i] = s.round; phiA[i] = s.phi; kc[i] = s.cands.length;
        for (const c of s.cands) { ct[q] = c.t; cA[q] = c.A; cB[q] = c.B; cI[q] = c.I; cY[q] = c.Y; cd.set(c.dyn, q * C.DYN); q++; }
      });
      res.traj = { n, D, K, obs, a, logp, value, round, phi: phiA, kc, ct, cA, cB, cI, cY, cd };
    }
    m.dispose();
    return res;
  }
  parentPort.on('message', async (t) => {
    try { parentPort.postMessage({ ok: true, res: await one(t) }); } catch (e) { parentPort.postMessage({ ok: false, res: { seed: t.seed, err: String(e?.stack || e).slice(0, 800), R: 0, n: 0 } }); }
  });
  parentPort.postMessage({ ready: true });
} else {
  const [OUT, MODE_, G = '8', S0 = '50000000', NET = '', GREEDY = '0', JOBS = String(Math.max(1, Math.min(10, os.cpus().length - 4)))] = process.argv.slice(2);
  const E = process.env;
  const cfg = { net: NET || null, greedy: GREEDY === '1', diy: E.ECON_DIY === '1', PHI: +(E.ECON_PHI ?? 0.5), real: E.ECON_REAL === '1', realScale: +(E.ECON_REAL_SCALE || 10),
    // real_reward.py's time bonus (ECON_REAL_TB_MODE linear / inverse; off or unset: `real` is as before): the kill time fields
    realTime: E.ECON_REAL === '1' && ['linear', 'inverse'].includes((E.ECON_REAL_TB_MODE || 'off').trim().toLowerCase()), dump: MODE_ === 'dump', trace: E.ECON_TRACE === '1', diag: E.ECON_DIAG === '1', banObs: E.ECON_BANOBS === '1', hardBan: +(E.ECON_HARDBAN || 0), noHunt: E.ECON_NOHUNT !== '0', forceSpend: E.ECON_FORCE_SPEND ? E.ECON_FORCE_SPEND.split(',').map(Number) : null, forceField: E.ECON_FORCE_FIELD ? E.ECON_FORCE_FIELD.split(',').map(Number) : null,
    pick: E.ECON_PICK ? { port: E.ECON_PICK.split(',').map(Number), gate: +(E.ECON_PICK_GATE ?? 0.5), bossLowLp: +(E.ECON_TEACH_LOWLP ?? 0.5), all: E.ECON_REAL_PICK === 'all' } : null,
    ...(E.ECON_GEN ? { gen: { port: E.ECON_GEN.split(',').map(Number), all: E.ECON_REAL_PICK === 'all', mode: E.ECON_GEN_MODE || null, K: E.ECON_GEN_K ? +E.ECON_GEN_K : null } } : {}),
    ...(E.ECON_LINEUP14 === '1' && E.ECON_REAL === '1' ? { l14: true } : {}),
    ...(/^[1-6]$/.test(E.ECON_POTENTIAL || '') ? { potential: +E.ECON_POTENTIAL } : {}),
    ...(/^([1-6*]=[0-3])(,[1-6*]=[0-3])*$/.test(E.ECON_CULTIVATE || '') ? { cultivate: Object.fromEntries(E.ECON_CULTIVATE.split(',').map((x) => x.split('=')).map(([k, v]) => [k, +v])) } : {}),
    teach: E.ECON_TEACH === '1' ? { PN: +(E.ECON_TEACH_PN || 0.4), BN: +(E.ECON_TEACH_BN || 24), BB: +(E.ECON_TEACH_BB || 60), S: +(E.ECON_TEACH_S || 2), LAM: +(E.ECON_TEACH_LAM || 0.5), bossLowLp: +(E.ECON_TEACH_LOWLP ?? 0.5) } : null };
  if (cfg.diy && NET && !(JSON.parse(fs.readFileSync(NET + '.json', 'utf8')).tensors.find(([n]) => n === 'embT')?.[1]?.[0] > 12)) { console.error(`ECON_DIY=1: ${NET} has no 选择自编 type row (12 types): widen it with rl/widen_diy.py`); process.exit(2); }
  fs.mkdirSync(OUT, { recursive: true });
  const tasks = Array.from({ length: +G }, (_, i) => ({ seed: +S0 + i, mode: MODE_ === 'teacher' || (MODE_ === 'dump' && !NET) ? 'teacher' : 'policy' }));
  const FILES = { obs: 'obs.f16', a: 'a.i16', logp: 'logp.f32', value: 'value.f32', round: 'round.i16', phi: 'phi.f32', kc: 'kc.i32', ct: 'ct.u8', cA: 'cA.u16', cB: 'cB.u16', cI: 'cI.u16', cY: 'cY.u8', cd: 'cd.f16' };
  const fd = Object.fromEntries(Object.entries(FILES).map(([k, f]) => [k, fs.openSync(`${OUT}/${f}`, 'w')]));
  const games = []; let N = 0, Kt = 0, D = 0, next = 0, done = 0; const t0 = Date.now();
  const lineups = []; const traces = []; const diags = []; const UNM = {}; let UNMX = null;
  const pws = (cfg.teach || (cfg.pick && !cfg.real)) ? fs.createWriteStream(`${OUT}/pdata.jsonl`) : null; let pstates = 0, perrs = 0, tms = 0;
  await new Promise((resolve) => {
    let alive = Math.min(+JOBS, tasks.length);
    for (let w = 0, n = alive; w < n; w++) {
      const worker = new Worker(SELF, { workerData: { cfg }, argv: ['--version', VERSION] });
      const feed = () => { if (next >= tasks.length) { worker.terminate(); if (--alive === 0) resolve(); return; } worker.postMessage(tasks[next++]); };
      worker.on('message', (msg) => {
        if (msg.ready) return feed();
        const r = msg.res; const tr = r.traj;
        if (tr && tr.n) {
          D = tr.D;
          for (const k of Object.keys(FILES)) {
            const arr = tr[k];
            if (k === 'obs' || k === 'cd') fs.writeSync(fd[k], new Uint16Array(new Float16Array(arr).buffer));
            else fs.writeSync(fd[k], new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
          }
        }
        games.push({ fin: r.fin, real: r.real, seed: r.seed, hardBan: r.hardBan, start: N, kstart: Kt, n: tr ? tr.n : 0, k: tr ? tr.K : 0, R: r.R, final: r.final, latePen: r.latePen, band: r.band, rounds: r.rounds, err: r.err, injected: r.injected,
          scores: r.scores?.map((s) => [s.r, +(s.total ?? 0).toFixed(3), +(s.dmg ?? 0).toFixed(3), +(s.surv ?? 0).toFixed(3), +(s.pen ?? 0).toFixed(2)]), diy: r.diy });
        if (r.lineup) lineups.push({ seed: r.seed, R: r.R, band: r.band, lineup: r.lineup });
        if (r.trace) traces.push({ seed: r.seed, R: r.R, trace: r.trace });
        if (r.diag) diags.push({ seed: r.seed, R: r.R, diag: r.diag });
        if (pws && r.pdata) { for (const s of r.pdata) { pws.write(JSON.stringify(s) + '\n'); pstates++; if (s.err) perrs++; } tms += r.tms || 0; }
        for (const [k2, v2] of Object.entries(r.unmatched || {})) UNM[k2] = (UNM[k2] || 0) + v2; if (r.unmatchedEx && !UNMX) UNMX = r.unmatchedEx;
        N += tr ? tr.n : 0; Kt += tr ? tr.K : 0; done++;
        if (done % (pws ? 10 : 100) === 0) process.stderr.write(`${done}/${tasks.length} ${((Date.now() - t0) / 1000) | 0}s${pws ? ` ${pstates} labelled states` : ''}\n`);
        feed();
      });
      worker.on('error', (e) => { console.error('worker error', e); if (--alive === 0) resolve(); });
    }
  });
  for (const f of Object.values(fd)) fs.closeSync(f);
  if (pws) { await new Promise((r) => pws.end(r)); process.stderr.write(`placement labels: ${pstates} states (${perrs} errors), teacher ${(tms / 1000).toFixed(0)} CPU-s → ${OUT}/pdata.jsonl\n`); }
  games.sort((a, b) => a.start - b.start);
  fs.writeFileSync(`${OUT}/games.json`, JSON.stringify({ N, K: Kt, D, DYN: 48, mode: MODE_, games }));
  if (lineups.length) fs.writeFileSync(`${OUT}/lineups.json`, JSON.stringify(lineups));
  if (traces.length) fs.writeFileSync(`${OUT}/traces.json`, JSON.stringify(traces));
  if (diags.length) fs.writeFileSync(`${OUT}/diag.json`, JSON.stringify(diags));
  if (Object.keys(UNM).length) process.stderr.write(`unmatched teacher calls: ${JSON.stringify(UNM)} e.g. ${JSON.stringify(UNMX)}\n`);
  const ok = games.filter((g) => !g.err);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
  const Rs = ok.map((g) => g.R).sort((a, b) => a - b);
  console.log(JSON.stringify({ out: OUT, mode: MODE_, games: games.length, errors: games.length - ok.length, N, K: Kt, D, R: +mean(Rs).toFixed(3), median: Rs.length ? +Rs[Rs.length >> 1].toFixed(3) : 0,
    dmg: +mean(ok.map((g) => g.final?.dmg || 0)).toFixed(3), surv: +mean(ok.map((g) => g.final?.surv || 0)).toFixed(3), sec: Math.round((Date.now() - t0) / 1000),
    ...(cfg.real ? (() => { const rl = ok.map((g) => g.real).filter(Boolean); const fr = (f) => +(rl.filter(f).length / Math.max(1, rl.length)).toFixed(4);
      return { dead: fr((x) => x.dead), faWin: fr((x) => x.win), hidden: fr((x) => x.hid), hcClear: fr((x) => x.hcl), fa: +mean(rl.map((x) => x.fa)).toFixed(4), hc: +mean(rl.map((x) => x.hc)).toFixed(4) }; })() : {}),
    ...(cfg.real && cfg.gen ? (() => { const P = ok.flatMap((g) => g.real?.picks || []); const n = (f) => P.filter(f).length;   // ECON_GEN: picks, changed, applied, fallbacks, errors
      return { gen: { picks: P.length, changed: n((p) => p[1] === 1), applied: n((p) => p[2] === 1), fallback: n((p) => p[1] >= 0 && p[6]), errors: n((p) => p[1] === -1) } }; })() : {}),
    ...(cfg.diy ? (() => { const P = ok.map((g) => g.diy?.picks).filter(Boolean); const n = (t) => +mean(P.map((p) => p.filter((x) => x[0] === t).length)).toFixed(3);
      return { diy5: n(5), diy6: n(6), diyNone: +(P.filter((p) => !p.length).length / Math.max(1, P.length)).toFixed(3) }; })() : {}) }));
}
