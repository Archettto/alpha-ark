// Our Stronghold AI as one player of a remake Match (2026-12-14, the web-remake evaluation): the attention economy net (T5;
// econ/full/attn/attn.mjs tokens + forward, econ/full/cands.mjs candidates,
// greedy argmax as stronghold-rs sh_env's formal test) makes every decision a player makes, the placement generator picks the
// layout through train/gen/serve_gen.py. It plugs into any Stronghold-Protocol checkout (SP_REPO) the way that checkout's
// contract allows — a trusted strategy object (server/match/botStrategyContract.js: pickBand, pickCard, prepBegin, prepEnd)
// plus the two pre-match choices a player makes on the briefing screens, taken on the seat's own Match instance:
//   * 确认本局信息 (core group, INFO_CHECK): m.pickBotBondGroup for this seat → the net's value of the match with each group
//     kept (stronghold-rs env.rs core_group_values, SH_CORE_CHOICE=model: read at the 选择自编 step's first tier, on the state
//     the group gives — applyBondGroup consumes no RNG or stock), then the game's own pickBondGroup
//   * 选择自编 (CUSTOM_CHECK): m._diyChoice for this seat → econ/full/diy.mjs bring with the net's choices (ECON_DIY_POOL,
//     ECON_DIY_TIERS), the slots go through the game's own _applyDiyBring
// Nothing of the remake's files is edited, and none of the Rust training env's rule changes are applied: the game's own rules
// play.
//
// Player-side switches the net was trained with (input / candidate shaping, read by cands.mjs / attn.mjs / here):
//   ECON_MORPHFEAT=1 (92 dyn columns), ECON_NO_ITEM_SELL=1, ECON_OFFER_WAIT=1, SH_ITEM_ROW=1 (no candidates for items in the
//   overflow past the 5-slot row), ECON_OFFER_FEAT=1, ECON_MERGE_FEAT=1, ECON_DIY_TIERS=5, ECON_NOHUNT (the legacy Final
//   Assault item hunt never runs after END), SH_MAP_FEAT=1 (2026-12-15: the map inputs — attn.mjs reads the stage and its special
//   tiles from this match: m.stageId, gd.stage(id), m.deployFieldOf(ps); only for a net trained with them, or one whose new fproj
//   columns 55–63 are zeroed). cfg.autosell (SH_NO_AUTOSELL=0 semantics: a full 整备区 at the prep end → the
//   legacy bot's freeHandSlot) is off by default, as in the formal test since T5 i1199's re-test.
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker, MessageChannel, receiveMessageOnPort } from 'node:worker_threads';

const ECON = fileURLToPath(new URL('../econ/', import.meta.url));
const ATTN = fileURLToPath(new URL('../econ/full/attn/', import.meta.url));
const BAND = process.env.UPEVAL_BAND || 'band_bonus';
const DIRS = ['RIGHT', 'UP', 'DOWN', 'LEFT'];

// ---- synchronous POST to serve_gen (a helper thread does the request, this one waits)
let helper = null;
const HELPER = `
const { workerData } = require('node:worker_threads'); const http = require('node:http');
const { sab, port } = workerData; const flag = new Int32Array(sab);
const done = (s) => { port.postMessage(s); Atomics.store(flag, 0, 1); Atomics.notify(flag, 0); };
port.on('message', ({ p, body }) => {
  const req = http.request({ host: '127.0.0.1', port: p, method: 'POST', path: '/', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) } }, (res) => {
    const chunks = []; res.on('data', (c) => chunks.push(c)); res.on('end', () => done(Buffer.concat(chunks).toString()));
  });
  req.on('error', (e) => done(JSON.stringify({ error: 'http: ' + String(e) })));
  req.end(body);
});`;
function postSync(port, body) {
  if (!helper) {
    const sab = new SharedArrayBuffer(4); const { port1, port2 } = new MessageChannel();
    const w = new Worker(HELPER, { eval: true, workerData: { sab, port: port2 }, transferList: [port2] }); w.unref();
    helper = { flag: new Int32Array(sab), port: port1 };
  }
  Atomics.store(helper.flag, 0, 0);
  helper.port.postMessage({ p: port, body });
  for (;;) {
    Atomics.wait(helper.flag, 0, 0, 1000);
    const m = receiveMessageOnPort(helper.port);
    if (m) return m.message;
  }
}

/**
 * @param {{ REPO: string, data: any, cfg: {
 *   net: string, genPorts: number[], genMode?: string|null, genK?: number|null, autosell?: boolean,
 *   coreChoice?: 'model'|'off', potential?: number|null, cultivate?: Record<string, number>|null, logSteps?: boolean } }} o
 */
export async function makeAI({ REPO, data, cfg }) {
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  const { Match } = await import(R('server/match/Match.js'));
  const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
  const B = await import(R('server/match/bot.js'));
  const { frontOf } = await import(R('server/sim/dir.js'));
  const { checkLoadout } = await import(R('shared/protocol.js'));
  const { PHASE } = await import(R('shared/constants.js'));
  const C = await import(pathToFileURL(`${ECON}full/cands.mjs`).href);
  const A = await import(pathToFileURL(`${ATTN}attn.mjs`).href);
  const { makeDiy } = await import(pathToFileURL(`${ECON}full/diy.mjs`).href);
  const { econPath, VERSION } = await import(pathToFileURL(`${ECON}version.mjs`).href);
  const { scoreLineup } = await import(pathToFileURL(`${ECON}score7.mjs`).href);
  if (data?.config?.version?.id !== VERSION) throw new Error(`upeval: data ${data?.config?.version?.id} ≠ ECON_VERSION ${VERSION}`);
  if (!C.MORPH) throw new Error('upeval: the T5 nets read 92 dyn columns — set ECON_MORPHFEAT=1');
  const V = C.vocab(data);
  const NET = A.loadAttn(cfg.net);
  const TOK = await A.makeTokenizer({ REPO, C, V });
  const DIYM = await makeDiy({ REPO, data });
  const LOADOUT = JSON.parse(fs.readFileSync(econPath('loadout.json'), 'utf8'));
  const NO_ITEM_SELL = process.env.ECON_NO_ITEM_SELL === '1';
  const OFFER_WAIT = process.env.ECON_OFFER_WAIT === '1';
  const GEN_PORTS = cfg.genPorts || [];
  if (!!NET.pool !== (process.env.SH_POOL_FEAT === '1')) throw new Error(`upeval: the net ${NET.pool ? 'reads' : 'has no'} pool_emb — set SH_POOL_FEAT=${NET.pool ? 1 : 0}`);
  // UPEVAL_DUMP=<file>: 1 % of the decisions' inputs and outputs, one JSON line each (a check of the JS forward against model.py)
  let dumpN = 0;
  const DUMP = process.env.UPEVAL_DUMP ? (m, phase, tk, cands, logits, value) => { if (dumpN++ % 100 === 0) fs.appendFileSync(process.env.UPEVAL_DUMP, JSON.stringify({ seed: m.seed, r: m.round, phase, ti: [...tk.ti], tf: [...tk.tf], tp: tk.tp && [...tk.tp], ptr: tk.ptr, c: cands.map((c) => [c.t, c.A || 0, c.B || 0, c.I || 0, c.Y || 0, [...c.dyn]]), logits: [...logits], value }) + '\n'); } : null;
  const tryDo = (f) => { try { return C.okR(f()); } catch { return false; } };
  const enemiesOf = (wave) => (wave?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
  const scoreNow = (m, ps) => scoreLineup(ps.gd || m.gd, ps, { round: m.round, enemies: enemiesOf(m.wave || m.bossGroupOf?.(ps)?.wave), bossId: m.bossId, breakdown: false });

  // ---- per-seat state (the Rust env's closure variables of one game)
  const S0 = () => ({ st: { refreshes: 0, buys: 0, sells: 0, steps: 0 }, lastScore: null, steps: [], rounds: [], prep: null, core: null, diy: null, errs: [] });
  const stateOf = (ps) => (ps._up ??= S0());

  /** the net's greedy pick among `cands` (stronghold-rs env.rs decide: one candidate → 0 without a forward) */
  function choose(m, ps, phase, cands, { st, score } = {}) {
    const S = stateOf(ps);
    let a = 0, v = null, p = null;
    if (cands.length > 1) {
      const ctx = C.context(m, ps);
      const tk = TOK(m, ps, ctx, st || S.st, phase, score === undefined ? S.lastScore : score, cands);
      const { logits, value } = A.forward(NET, tk.ti, tk.tf, tk.ptr, cands, tk.tp);
      if (DUMP) DUMP(m, phase, tk, cands, logits, value);
      let mx = -Infinity; for (const x of logits) if (x > mx) mx = x;
      let z = 0, bv = -1; const e = new Float64Array(logits.length);
      for (let i = 0; i < logits.length; i++) { e[i] = Math.exp(logits[i] - mx); z += e[i]; if (e[i] > bv) { bv = e[i]; a = i; } }
      v = value; p = e[a] / z;
    }
    if (cfg.logSteps) S.steps.push([m.round, phase, cands.length, a]);
    return { a, v, p };
  }

  // ---- 确认本局信息: the net's value of the match with each core group (env.rs core_group_values)
  function coreValue(m, ps) {
    const lp0 = ps.lp;
    try {
      ps.lp = m.gd.startLp(BAND);
      const off = new Set([...(m.disabledBonds || []), ...(m.staticInactiveBonds || [])]);
      const st = { tier: 5, picks: [], usedOwned: new Set(), off, limits: m.gd.diyBringLimits || {} };
      const cands = DIYM.candidates(m, ps, V, st);
      const ctx = C.context(m, ps);
      const tk = TOK(m, ps, ctx, { refreshes: 0, buys: 0, sells: 0, steps: 0 }, 'diy', null, cands);
      return A.forward(NET, tk.ti, tk.tf, tk.ptr, cands, tk.tp).value;
    } finally { ps.lp = lp0; }
  }
  function pickBotBondGroup(m, ps) {
    const choice = m.bondChoice;
    if (!choice || m.phase !== PHASE.INFO_CHECK || m.setupVote) return;
    if (choice.picked !== null && !m._bondPreset) return;
    let pick = 0; const S = stateOf(ps);
    if (cfg.coreChoice !== 'off') {
      const v = [0, 1].map((idx) => { m.applyBondGroup(idx); return coreValue(m, ps); });
      pick = v[1] > v[0] ? 1 : 0;
      S.core = { pick, v: v.map((x) => +x.toFixed(4)), groups: choice.groups.map((g) => [...g]) };
    } else S.core = { pick, v: null, groups: choice.groups.map((g) => [...g]) };
    m.applyBondGroup(null);
    m.pickBondGroup(ps, pick, m.setupRevision);
  }

  // ---- 选择自编: diy.mjs bring with the net's choices
  function diyChoice(m, ps) {
    const S = stateOf(ps);
    try {
      const steps = [];
      const r = DIYM.bring(m, ps, V, (st, cands) => { const { a, p } = choose(m, ps, 'diy', cands, { st: { refreshes: 0, buys: 0, sells: 0, steps: 0 }, score: null }); steps.push([a, cands.length, p == null ? null : +p.toFixed(3)]); return a; });
      S.diy = { slots: r.slots, picks: r.rec.picks, steps };
      return r.slots;
    } catch (e) { S.errs.push(`diy: ${String(e?.message || e).slice(0, 300)}`); S.diy = { error: String(e?.message || e).slice(0, 300) }; return []; }
  }

  // ---- placement through serve_gen (the request state, the legality check of the returned plan, applying it, the pick record)
  const isBoss = (m, ps) => { const g = !m.wave && typeof m.bossGroupOf === 'function' ? m.bossGroupOf(ps) : null; return !!(g && g.wave); };
  function genState(m, ps, boss) {
    const gd = ps.gd || m.gd;
    const pieces = [];
    const diyRec = (id) => { const r = gd.chess(id); return r?.diyFor ? { rec: { bonds: r.bonds || [], position: r.position ?? null, canHitFly: !!r.canHitFly, rangeGrid: r.rangeGrid ?? null } } : null; };
    for (const [k, p] of ps.board) pieces.push(p.kind === 'chess'
      ? { uid: p.uid, id: p.id, e: gd.isGolden(p.id) ? 1 : 0, t: gd.tierOf(p.id), it: (p.items || []).map((x) => x.id), at: k, d: p.dir || 'RIGHT', ...diyRec(p.id) }
      : { uid: p.uid, id: p.id, kind: p.kind, at: k, d: p.dir || 'RIGHT' });
    for (const p of ps.hand) if (p && p.kind === 'chess') pieces.push({ uid: p.uid, id: p.id, e: gd.isGolden(p.id) ? 1 : 0, t: gd.tierOf(p.id), it: (p.items || []).map((x) => x.id), at: null, ...diyRec(p.id) });
    const bonds = {};
    for (const [b, v] of Object.entries(ps.bonds || {})) if (v && (v.count || v.layers)) bonds[b] = [v.count, v.tier, v.layers || 0];
    const wave = boss ? m.bossGroupOf(ps)?.wave : m.wave;
    const counts = {};
    for (const sp of wave?.spawns || []) { const ek = sp.key ?? sp.enemyKey; if (ek) counts[ek] = (counts[ek] || 0) + (sp.count || 1); }
    const hidden = boss && m.round === gd.hiddenRound && m.round !== gd.bossRound;
    return {
      round: m.round, boss, hidden, stage: m.stageId, bossId: hidden ? m.hiddenBossId : m.bossId, lp: ps.lp, actLayers: ps.activatedLayers(), lvl: ps.shop.level, cap: ps.deployCap, band: ps.bandId, P: null,
      pieces, bonds, layers: { ...ps.layers }, deployMap: [...ps.deployMap().entries()],
      wave: { id: wave?.templateId ?? null, enemies: counts, routes: (wave?.routes || []).map((r) => (r ? { m: r.motion, s: r.start, e: r.end, c: r.checkpoints } : null)) },
    };
  }
  function genCheck(ps, plan) {
    if (!Array.isArray(plan)) return 'no plan';
    const byUid = new Map([...ps.board].map(([k, p]) => [p.uid, { p, k }]));
    const seen = new Set(), occ = new Set(), where = new Map();
    for (const e of plan) {
      if (!Array.isArray(e) || e.length < 3) return 'bad entry';
      const [u, k, d] = e; const b = byUid.get(u);
      if (!b) return `${u} not on the board`;
      if (seen.has(u)) return `${u} twice`;
      if (occ.has(k)) return `${k} twice`;
      if (!DIRS.includes(d)) return `bad dir ${d}`;
      const [r, c] = String(k).split(',').map(Number);
      if (!Number.isInteger(r) || !Number.isInteger(c)) return `bad tile ${k}`;
      seen.add(u); occ.add(k); where.set(u, { k, d, r, c });
    }
    if (seen.size !== byUid.size) return 'missing pieces';
    for (const [u, w] of where) {
      const { p, k } = byUid.get(u);
      if (p.kind === 'chess') { if (!ps._legal(p, w.r, w.c)) return `${u} (${p.id}) on ${w.k}`; }
      else if (p.kind === 'token') {
        const o = p.ownerUid != null ? byUid.get(p.ownerUid) : null;
        const owner = o && o.p.kind === 'chess' ? { key: where.get(o.p.uid).k, piece: o.p, dir: where.get(o.p.uid).d } : null;
        if (!ps._legal(p, w.r, w.c, owner)) return `summon ${u} (${p.id}) on ${w.k}`;
      } else if (w.k !== k || w.d !== (p.dir || 'RIGHT')) return `${u} (${p.kind}) moved`;
    }
    return null;
  }
  function applyPlan(ps, plan, passes = 8) {
    for (let pass = 0; pass < passes; pass++) {
      let moved = false;
      for (const [u, k, d] of plan) {
        const loc = ps.find(u); if (!loc) continue;
        if (loc.area === 'board' && loc.key === k && (loc.piece.dir || 'RIGHT') === d) continue;
        const [r, c] = k.split(',').map(Number);
        if (tryDo(() => ps.move(u, { area: 'board', row: r, col: c }, d))) moved = true;
      }
      if (!moved) break;
    }
    return plan.every(([u, k, d]) => { const loc = ps.find(u); return loc && loc.area === 'board' && loc.key === k && (loc.piece.dir || 'RIGHT') === d; });
  }
  /** → [round, changed, applied, gain, mode, src, fallback] (env_full real.picks) or null (nothing to lay out) */
  function genPick(m, ps) {
    const boss = isBoss(m, ps);
    if ((!boss && !m.wave) || !ps.board.size) return null;
    if (![...ps.board.values()].some((p) => p.kind === 'chess')) return null;
    const st = genState(m, ps, boss);
    const start = [...ps.board].map(([k, p]) => [p.uid, k, p.dir || 'RIGHT']);
    const seed = (Math.imul(m.seed ^ 0x2545f491, 2654435761) ^ Math.imul(m.round + 1, 0x9e3779b9)) >>> 0;
    const body = { state: st, seed };
    if (cfg.genMode) body.mode = cfg.genMode;
    if (cfg.genK != null) body.K = cfg.genK;
    const out = postSync(GEN_PORTS[m.seed % GEN_PORTS.length], JSON.stringify(body));
    let r; try { r = JSON.parse(out); } catch { r = null; }
    if (!r || !Array.isArray(r.plan)) throw new Error('gen: ' + String(out).slice(0, 200));
    const sig = (plan) => plan.map(([u, k, d]) => `${u}@${k}:${d}`).sort().join(' ');
    const changed = sig(r.plan) !== sig(start);
    let ok = false, fb = r.fallback || null;
    if (changed) {
      const bad = genCheck(ps, r.plan);
      if (bad) fb = 'illegal: ' + bad;
      else { ok = applyPlan(ps, r.plan); if (!ok) fb = applyPlan(ps, start) ? 'apply' : 'apply, restore failed'; }
    }
    return [m.round, changed ? 1 : 0, ok ? 1 : 0, r.gain == null ? null : +Number(r.gain).toFixed(3), r.mode || cfg.genMode || null, r.src || null, fb];
  }

  // ---- the legacy layout of the fielded set (env_full layoutOnly; the generator's start layout)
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
    for (const p of chosen) { const loc = ps.find(p.uid); if (loc && loc.area !== 'board' && ps.deployCount < ps.deployCap) C.apply(m, ps, { act: { kind: 'field', uid: p.uid } }); }
    C.autoLinks(m, ps);
    C.placeLinks(m, ps, frontOf);
  }

  // ---- strategy hooks (stronghold-rs env.rs run_game: the policy-mode game, ECON_REAL=1, ECON_REAL_PICK=all)
  function pickBand(m, ps) { return m.gd.bandIds().includes(BAND) && !m.bandTaken(BAND, ps.playerId) ? BAND : B.botPickBand(m, ps); }
  function pickCard(m, ps, cards, available) {
    const killChance = (k) => { try { return B.bountyKillChance(m, ps, k); } catch { return 0.5; } };
    const ctx = C.context(m, ps);
    const cands = C.enumerate(m, ps, ctx, 'card', { cards, available, killChance });
    if (!cands.length) return available[0];
    const { a } = choose(m, ps, 'card', cands);
    const c = cands[a];
    stateOf(ps).rounds.push({ t: 'card', r: m.round, a: C.describe(m, ps, c, { cards }) });
    return c.act.idx;
  }
  const offerBlocked = (ps) => {
    const o = ps.offers?.[0]; if (!o) return false;
    const open = (o.slots || []).filter((s) => s && !s.sold);
    return open.length > 0 && open.every((s) => ps.handSlot(s.kind) < 0);
  };
  function* prepBegin(m, ps) {
    m.botRehearsal = 0;
    const S = stateOf(ps);
    S.st = { refreshes: 0, buys: 0, sells: 0, steps: 0 };
    S.lastScore = (() => { try { return scoreNow(m, ps); } catch { return null; } })();
    if (!ps.alive || ps.ready) return null;
    m.autoPickPersonalChoice?.(ps, 'bot');
    const rec = { r: m.round, boss: !m.wave, lp: ps.lp, funds: ps.funds, lvl: ps.shop.level, acts: 0, fails: 0 };
    S.prep = rec;
    let steps = 0, fails = 0, froze = false;
    const fieldedNow = new Set(), benchedNow = new Set(), linkedNow = new Set();
    while (steps < 160) {
      const phase = ps.offers?.length && !(OFFER_WAIT && offerBlocked(ps)) ? 'offer' : 'econ';
      const ctx = C.context(m, ps);
      let cands = C.enumerate(m, ps, ctx, phase, { frozeThisPrep: froze, fielded: fieldedNow, benched: benchedNow, linked: linkedNow });
      if (NO_ITEM_SELL && phase === 'econ') cands = cands.filter((c) => !(c.act.kind === 'sell' && ps.find(c.act.uid)?.piece?.kind === 'item'));
      const { a } = choose(m, ps, phase, cands);
      const c = cands[a]; steps++; S.st.steps++;
      if (c.act.kind === 'end') break;
      rec.acts++;
      const ok = C.apply(m, ps, c);
      if (c.act.kind === 'skipOffer' || (!ok && phase === 'offer')) { ps.offers.shift(); ps.dirty?.(); }
      if (ok) {
        if (c.act.kind === 'freeze') froze = true;
        if (c.act.kind === 'field') fieldedNow.add(c.act.uid);
        if (c.act.kind === 'bench') benchedNow.add(c.act.uid);
        if (c.act.kind === 'link') linkedNow.add(c.act.source);
        if (c.act.kind === 'refresh') S.st.refreshes++;
        if (c.act.kind === 'command') rec.cmds = (rec.cmds || 0) + 1;
        if (c.act.kind === 'buy') S.st.buys++;
        if (c.act.kind === 'sell') S.st.sells++;
        if (['field', 'bench', 'sell', 'equip', 'buy', 'offer'].includes(c.act.kind)) S.lastScore = (() => { try { return scoreNow(m, ps); } catch { return S.lastScore; } })();
      } else { rec.fails++; if (++fails > 12) break; }
      if (steps % 6 === 0) yield;
    }
    rec.endFunds = ps.funds;
    yield* layoutOnly(m, ps);
    return null;
  }
  function* prepEnd(m, ps) {
    if (!ps.alive || ps.ready) return;
    const S = stateOf(ps);
    const rec = S.prep && S.prep.r === m.round ? S.prep : { r: m.round, acts: 0 };
    ps._botFaHunt = m.round;   // ECON_NOHUNT: no legacy Final Assault item hunt after the net's END
    try { B.resolveTemp(m, ps); } catch { /* none */ }
    if (C.freeHandIdx(ps) < 0) {
      if (cfg.autosell) { try { B.freeHandSlot(m, ps); rec.autoSell = 1; } catch { /* keep */ } } else rec.handFull = 1;
    }
    if (GEN_PORTS.length) {
      const t0 = performance.now();
      try { const r = genPick(m, ps); if (r) rec.pick = r.slice(1); } catch (e) { rec.pick = [-1, 0, null, null, null, String(e?.message || e).slice(0, 200)]; S.errs.push(`gen r${m.round}: ${String(e?.message || e).slice(0, 200)}`); }
      rec.pickMs = Math.round(performance.now() - t0);
    }
    m.autoPickPersonalChoice?.(ps, 'bot');
    rec.board = C.boardChess(ps).map(([k, p]) => [p.id, k, p.dir || 'RIGHT', (p.items || []).map((x) => x.id)]);
    rec.bonds = Object.fromEntries(Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b, v]) => [b, [v.count, v.tier, v.layers || 0, v.active ? 1 : 0]]));
    rec.layers = ps.activatedLayers?.();
    rec.cap = ps.deployCap; rec.fielded = ps.deployCount;
    tryDo(() => ps.setReady(true));
    S.rounds.push(rec);
    S.prep = null;
  }

  const strategy = defineBotStrategy({ id: 'upeval', base: LEGACY_BOT, pickBand, pickCard, prepBegin, prepEnd });

  /**
   * Seat setup before m.start(): the core-group and 选择自编 choices on this match instance, the operators' 潜能 / 练度 (the
   * training's ECON_POTENTIAL / ECON_CULTIVATE) and the fixed skill / module choices (econ loadout.json, SH_LOADOUT).
   */
  function setup(m, ps) {
    m.pickBotBondGroup = function (p) { return p === ps ? pickBotBondGroup(this, p) : Match.prototype.pickBotBondGroup.call(this, p); };
    m._diyChoice = function (p) { return p === ps ? diyChoice(this, p) : Match.prototype._diyChoice.call(this, p); };
    if (cfg.potential || cfg.cultivate) {
      const rar = new Map();
      for (const r of Object.values(data.chess || {})) if (r && typeof r.charId === 'string' && Number.isInteger(r.rarity)) rar.set(r.charId, r.rarity);
      const dops = data.backups?.diy?.operators || {};
      for (const c of (data.backups?.diy?.ownedPool || [])) if (typeof c === 'string' && !rar.has(c)) rar.set(c, dops[c]?.rarity ?? null);
      const cult = (rr) => (cfg.cultivate ? (cfg.cultivate[rr] ?? cfg.cultivate['*']) : undefined);
      ps.ops = Object.freeze(Object.fromEntries([...rar.keys()].sort().map((c) => {
        const e = {}; if (cfg.potential) e.potential = cfg.potential;
        const cv = cult(rar.get(c)); if (Number.isInteger(cv)) e.cultivate = cv;
        return [c, Object.freeze(e)];
      })));
    }
    const res = checkLoadout(LOADOUT, (id) => (ps.gd || m.gd).chess(id));
    if (res && res.ok) ps.loadout = Object.freeze(Object.fromEntries(Object.entries(res.loadout).map(([id, e]) => [id, Object.freeze({ skill: e.skill, module: e.module ?? null })])));
    else stateOf(ps).errs.push(`loadout refused: ${res?.detail || '?'}`);
  }

  return { strategy, setup, stateOf, net: cfg.net, diyPool: DIYM.pool };
}
