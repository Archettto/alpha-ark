// Validation copy of env.mjs (2026-11-29: check the score against the simulator directly).
// Same economy rollouts (dump mode); at the R14 (leader) prep end every fielded operator fights once in the real battle sim
// with the player's actual battle input (bonds and layers, 特质, items, band — ps.battleInput + onBattleStart), against one
// immovable dummy with this match's leader DEF / RES placed at the operator's best tile (cycle_dps2.json spot, turned to
// its facing). In-battle layer gains are off (the score uses the prep-end layers). Its damage from 0–60 s and 30–90 s is
// stored next to the score's prediction (lineups.json → lineup[].val).
// usage: node env_val.mjs <out_dir> dump <games> <seed0> [net] [greedy] [jobs]
// Battle-free economy environment (规程 20, strategy fixed to 复奏 band_bonus) and rollout collector.
//
// Each prep runs the remake's real economy (shop, merges, merge rewards, prep-start / prep-end / on-gain / refresh
// layer traits, 助力, items); the decisions buy / sell / refresh / level / end come from the policy network (or, in
// teacher mode, from the legacy rule AI, recorded for behaviour cloning). Placement, equipment, merge-reward picks and
// 机变 stay with the legacy AI. Battles are empty (no enemies, no LP lost): instead, at the start of the next prep each
// fielded operator adds its estimated in-battle layers (rates.json, only into active bonds), and 乌萨斯 temp layers are
// emulated (0.7 × the round's enemies × per-kill layers, 烈夏's battle-start temp, converted by 乌啾 / 折桠). After every
// prep the lineup is scored (score.mjs); the episode ends after the R14 (leader) prep.
// Reward: shaping γΦ(s′) − Φ(s) with Φ = PHI_W × score of the last finished prep, terminal = score(R14) − Σ late
// penalties of R8–R13 (applied in ppo.py from the recorded fields).
//
// usage: node env.mjs <out_dir> <teacher|policy|dump> <games> <seed0> [net] [greedy=0] [jobs]
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';
import fs from 'node:fs';
import os from 'node:os';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const GF = process.env.GF_SIM || fileURLToPath(new URL('../../third_party/GarrisonFarm/garrison_sim', import.meta.url));
const VERSION = 'act3autochess@V3_1';
const MODE = process.env.ECON_MODE || 'mode_single_20';
const BAND = process.env.ECON_BAND || 'band_bonus';
const SELF = fileURLToPath(import.meta.url);
const HERE = fileURLToPath(new URL('.', import.meta.url));

if (!isMainThread) {
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { getData } = await import(R('server/data.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
  const B = await import(R('server/match/bot.js'));
  const X = await import(pathToFileURL(`${GF}/gfexec.mjs`).href);
  const { scoreLineup } = await import(pathToFileURL(`${HERE}${process.env.ECON_SCORE || 'score.mjs'}`).href);
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const RATES = JSON.parse(fs.readFileSync(`${HERE}rates.json`, 'utf8'));
  const GAR = new Map((Array.isArray(data.garrisons) ? data.garrisons : Object.values(data.garrisons || {})).map((g) => [g.garrisonId, g]));
  const W = workerData.cfg;
  const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
  const TAB = JSON.parse(fs.readFileSync(`${HERE}cycle_dps2.json`, 'utf8'));
  const NORM = (() => { const a = Object.entries(TAB.ops).filter(([k]) => !k.startsWith('diy:')).map(([, o]) => o.t?.['300/30']?.[0]).filter((x) => x > 0).sort((x, y) => x - y); return a[a.length >> 1]; })();
  const tabKey = (ps, gd, id) => { if (!id.includes('_diy')) return id; const rec = gd.chess(id); return `diy:${rec?.tier}:${ps.diyPickOf?.(id)?.charId || rec?.charId}:${gd.isGolden(id) ? 1 : 0}`; };
  function validate(m, ps, sc) {
    const gd = ps.gd || m.gd;
    const base = ps.battleInput({ side: 'L', colOffset: 0 });
    const ev = { input: base, kind: 'normal', round: m.round, spawns: [], waveSpawns: [], routes: null, side: null, preview: true };
    try { m.dispatcher?.dispatch(ps, 'onBattleStart', ev); } catch { /* keep the plain input */ }
    const input = JSON.parse(JSON.stringify(ev.input || base));
    const dummy = enemyRec({ key: 'val_dummy', hp: 1e9, speed: 0, def: sc.boss.def, res: sc.boss.res, blockCnt: 1, mass: 99 });
    const out = [];
    for (const row of sc.per) {
      const piece = ps.board.get(row.tile); if (!piece || piece.kind !== 'chess') continue;
      const spot = TAB.ops[tabKey(ps, gd, piece.id)]?.spot || [10, 5]; const k = spot[1] - 5;
      const [r, c] = row.tile.split(',').map(Number); const d = row.dir;
      let pos = d === 'LEFT' ? [r, c - k] : d === 'UP' ? [r - k, c] : d === 'DOWN' ? [r + k, c] : [r, c + k];
      pos = [Math.min(12, Math.max(9, pos[0])), Math.min(18, Math.max(2, pos[1]))];
      try {
        const h = makeBattle({ players: [JSON.parse(JSON.stringify(input))], defs: { enemies: { val_dummy: dummy } }, kind: 'normal', modeId: m.modeId, round: m.round,
          timeLimit: 300, autoFinish: false, seed: 7, flags: { layerGainsEnabled: false }, enemies: [{ key: 'val_dummy', pos }] });
        h.step(1);
        for (const e of h.b.enemies) h.b.addBuff(e, { key: 'val:pin', flags: { noDisplace: true }, persist: true });
        const mine = () => h.b.units.filter((x) => x.side === 'ally' && (x.uid === piece.uid || x.ownerUid === piece.uid || x.owner?.uid === piece.uid));
        const dealt = () => mine().reduce((s2, x) => s2 + (x.stats?.dmg || 0), 0);
        const by = {};
        h.b.on('damaged', (cx) => {
          const cr = cx.credit || cx.source; if (!cr || cr.side !== 'ally' || h.b.time < 30) return;
          if (!(cr.uid === piece.uid || cr.ownerUid === piece.uid || cr.owner?.uid === piece.uid)) return;
          const tags = (cx.dmg?.tags || []).filter((t) => /^bond:|^item:|^gar:|^band:|dot|addition|splash/.test(t)).join('+');
          const key = `${cx.type}${tags ? '|' + tags : ''}`; by[key] = (by[key] || 0) + (cx.amount || 0);
        }, { priority: -2000 });
        h.run(29.98); const d30 = dealt(); h.run(30); const d60 = dealt(); h.run(30); const d90 = dealt();
        // control: the same input with this operator alone (bonds / layers as listed) → teammate synergy vs bond buffs
        const solo = JSON.parse(JSON.stringify(input)); solo.units = solo.units.filter((u2) => u2.uid === piece.uid || u2.ownerUid === piece.uid);
        const h2 = makeBattle({ players: [solo], defs: { enemies: { val_dummy: dummy } }, kind: 'normal', modeId: m.modeId, round: m.round,
          timeLimit: 300, autoFinish: false, seed: 7, flags: { layerGainsEnabled: false }, enemies: [{ key: 'val_dummy', pos }] });
        h2.step(1); for (const e of h2.b.enemies) h2.b.addBuff(e, { key: 'val:pin', flags: { noDisplace: true }, persist: true });
        const dealt2 = () => h2.b.units.filter((x) => x.side === 'ally').reduce((s2, x) => s2 + (x.stats?.dmg || 0), 0);
        h2.run(29.98); const e30 = dealt2(); h2.run(60); const e90 = dealt2();
        const top = Object.entries(by).sort((p, q2) => q2[1] - p[1]).slice(0, 4).map(([k2, v2]) => [k2, +(v2 / 60).toFixed(0)]);
        out.push({ tile: row.tile, name: row.name + (row.elite ? '★' : ''), type: row.type, pred: +(row.dmg * NORM).toFixed(1), d0_60: +(d60 / 60).toFixed(1), d30_90: +((d90 - d30) / 60).toFixed(1), solo30_90: +((e90 - e30) / 60).toFixed(1), parts: top, pos });
      } catch (e) { out.push({ tile: row.tile, name: row.name, err: String(e?.message || e).slice(0, 160) }); }
    }
    // single-battle variant: every damage dealer gets an immovable dummy at its own best tile, one battle for the lineup;
    // an operator's damage = what it deals to the single dummy it hits most (splash onto other dummies left out)
    const t0 = performance.now();
    const posKey = new Map(); const spots = [];
    for (const row of sc.per) {
      const piece = ps.board.get(row.tile); if (!piece || piece.kind !== 'chess' || row.type === 'heal') continue;
      const spot = TAB.ops[tabKey(ps, gd, piece.id)]?.spot || [10, 5]; const k = spot[1] - 5;
      const [r, c] = row.tile.split(',').map(Number); const d = row.dir;
      let pos = d === 'LEFT' ? [r, c - k] : d === 'UP' ? [r - k, c] : d === 'DOWN' ? [r + k, c] : [r, c + k];
      pos = [Math.min(12, Math.max(9, pos[0])), Math.min(18, Math.max(2, pos[1]))];
      const pk = pos.join(','); if (!posKey.has(pk)) { posKey.set(pk, spots.length); spots.push(pos); }
    }
    try {
      const h = makeBattle({ players: [JSON.parse(JSON.stringify(input))], defs: { enemies: { val_dummy: dummy } }, kind: 'normal', modeId: m.modeId, round: m.round,
        timeLimit: 300, autoFinish: false, seed: 7, flags: { layerGainsEnabled: false }, enemies: spots.map((pos) => ({ key: 'val_dummy', pos })) });
      h.step(1);
      for (const e of h.b.enemies) h.b.addBuff(e, { key: 'val:pin', flags: { noDisplace: true }, persist: true });
      const acc = new Map();   // board uid → Map(enemy id → damage)
      const uidOf = (u) => (u?.uid != null && ps.board.size ? u.uid : null);
      const owner = new Map(); for (const [, p] of ps.board) if (p?.uid != null) owner.set(p.uid, p.uid);
      h.b.on('damaged', (cx) => {
        if (h.b.time < 30) return; const cr = cx.credit || cx.source; if (!cr || cr.side !== 'ally' || !cx.target) return;
        const id = cr.ownerUid ?? cr.owner?.uid ?? cr.uid; if (id == null) return;
        let mm = acc.get(id); if (!mm) acc.set(id, (mm = new Map()));
        mm.set(cx.target.id, (mm.get(cx.target.id) || 0) + (cx.amount || 0));
      }, { priority: -2000 });
      h.run(89.98);
      const single = {};
      for (const row of sc.per) { const piece = ps.board.get(row.tile); const mm = piece && acc.get(piece.uid); single[row.tile] = mm ? +(Math.max(...mm.values()) / 60).toFixed(1) : 0; }
      for (const o of out) o.single = single[o.tile] ?? 0;
      out.push({ singleMs: +(performance.now() - t0).toFixed(0), dummies: spots.length });
    } catch (e) { out.push({ singleErr: String(e?.message || e).slice(0, 160) }); }
    return out;
  }

  // empty battles: the economy runs, no enemy is spawned (no LP lost, no in-battle traits: their layers are injected)
  const no = Match.prototype._normalOpts;
  Match.prototype._normalOpts = function (ps, o) { const r = no.call(this, ps, o); return { ...r, spawns: [] }; };

  // legal mask: GarrisonFarm's, with the shop allowed up to the mode's max level (6) instead of 5
  function legalMask(m, ps, v, st) {
    const mask = X.legalMask(m, ps, v, st);
    const gd = ps.gd || m.gd;
    mask[X.A.LEVEL] = ps.shop.level < gd.maxShopLevel && ps.funds >= Math.max(0, ps.shop.upgradePrice) ? 1 : 0;
    return mask;
  }
  const loadNet = (path) => {
    const spec = JSON.parse(fs.readFileSync(path + '.json', 'utf8'));
    const buf = fs.readFileSync(path); const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    let off = 0;
    return { layers: spec.layers.map(([inp, out]) => { const Wt = f32.slice(off, off + inp * out); off += inp * out; const b = f32.slice(off, off + out); off += out; return { in: inp, out, W: Wt, b }; }) };
  };
  const net = W.net ? loadNet(W.net) : null;
  const bucket = (r) => (r <= 5 ? 0 : r <= 9 ? 1 : 2);
  const enemiesOf = (wave) => (wave?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);

  async function one(t) {
    let rs = (t.seed * 2654435761) >>> 0;
    const rnd = () => ((rs = (rs * 1664525 + 1013904223) >>> 0) / 4294967296);
    const traj = [];
    const scores = [];              // per finished prep: { r, total, dmg, surv, pen }
    let phi = 0;                    // Φ of the last finished prep
    let snap = null;                // what fought in the (empty) battle of the last prep
    const acc = {};                 // fractional layer accumulators
    let done = false, lineup = null;
    const injected = { battle: 0, ursus: 0 };

    const decider = (m, ps, v, mask, st) => {
      const obs = X.encode(m, ps, v, st, new Float32Array(net ? net.layers[0].in : X.obsSize(v.gd)));
      const out = X.mlpForward(net, obs);
      const { a, logp } = X.sampleMasked(out, mask, rnd, !!W.greedy);
      traj.push({ obs, mask: Uint8Array.from(mask), a, logp, value: out[X.N_ACT], round: m.round, phi });
      return a;
    };
    // teacher (legacy) recording: wrap the PlayerState shop calls, record the visible observation before each
    let st = null, ended = true;
    const rec = (m, ps, a) => {
      const v = X.view(m, ps); const mask = legalMask(m, ps, v, st);
      if (!mask[a]) mask[a] = 1;
      traj.push({ obs: X.encode(m, ps, v, st, new Float32Array(X.obsSize(v.gd))), mask, a, logp: 0, value: 0, round: m.round, phi });
      st.steps++;
    };
    const wrapTeacher = (m, ps) => {
      if (ps._econWrapped) return; ps._econWrapped = true;
      const hook = (name, toA, after) => {
        const orig = ps[name].bind(ps);
        ps[name] = (...args) => {
          const live = st && !ended; const a = live ? toA(...args) : null; const n0 = traj.length;
          if (a != null) rec(m, ps, a);
          const r = orig(...args);
          if (a != null) { if (r && r.ok === false) traj.length = n0; else after(); }
          return r;
        };
      };
      hook('buy', (i) => (i >= 0 && i < 5 ? X.A.BUY0 + i : null), () => st.buys++);
      hook('refresh', () => X.A.REFRESH, () => st.refreshes++);
      hook('levelUp', () => X.A.LEVEL, () => {});
      hook('sell', (uid) => { const j = ps.hand.findIndex((p) => p && p.uid === uid); return j < 0 ? null : X.A.SELL0 + j; }, () => st.sells++);
    };

    function inject(m, ps) {
      if (!snap) return;
      const r0 = snap.round;
      for (const cid of snap.board) {
        const rr = RATES[cid]; if (!rr) continue;
        for (const [b, v] of Object.entries(rr)) {
          if (!snap.active.has(b)) continue;
          acc[b] = (acc[b] || 0) + v[bucket(r0)];
          const n = Math.floor(acc[b]);
          if (n > 0) { acc[b] -= n; injected.battle += ps.addLayers(b, n, { requireActive: true, reason: 'est-battle' }); }
        }
      }
      if (snap.ursusTemp > 0 && snap.convertCap > 0) injected.ursus += ps.addLayers('ursusShip', Math.floor(Math.min(snap.ursusTemp, snap.convertCap)), { requireActive: false, reason: 'est-ursus' });
    }

    function takeSnap(m, ps, sc) {
      const gd = ps.gd || m.gd;
      const board = [], active = new Set(Object.entries(ps.bonds || {}).filter(([, v]) => v && v.active).map(([b]) => b));
      let cap = 0, nUrsus = 0, extraTemp = 0, perKill = (ps.bonds?.ursusShip?.tier || 0) >= 2 ? 4 : 2;
      for (const p of ps.board.values()) if (p && p.kind === 'chess') { board.push(p.id); if ((gd.chess(p.id)?.bonds || []).includes('ursusShip')) nUrsus++; }
      for (const p of ps.board.values()) {
        if (!p || p.kind !== 'chess') continue;
        for (const gid of gd.chess(p.id)?.garrisonIds || []) {
          const g = GAR.get(gid); if (!g) continue;
          if (g.effectKey === 'SERVER_CONVERT_TEMP_BOND_BY_BOND_CHAR') cap += (Number(g.bb?.count) || 0) * nUrsus;
          if (g.effectKey === 'SERVER_CONVERT_TEMP_BOND') cap += Number(g.bb?.count) || 0;
          if (g.garrisonId?.startsWith('garrison_13_')) extraTemp += Number(g.bb?.bond_add_count) || 0;      // 烈夏
          if (g.garrisonId?.startsWith('garrison_23_')) perKill = Math.max(perKill, (ps.bonds?.ursusShip?.tier || 0) >= 2 ? Number(g.bb?.['ex_bond_cnt[power]']) + 4 : Number(g.bb?.ex_bond_cnt) + 2); // 塔露拉
        }
      }
      const ursusTemp = active.has('ursusShip') ? 0.7 * enemiesOf(m.wave) * perKill + extraTemp : 0;
      snap = { round: m.round, board, active, ursusTemp, convertCap: cap };
    }

    const resolveTemp = (m, ps) => {
      const out = B.resolveTemp(m, ps);
      try {
        const boss = !m.wave;
        const sc = scoreLineup(ps.gd || m.gd, ps, { round: m.round, enemies: enemiesOf(m.wave || m.bossGroupOf?.(ps)?.wave), bossId: m.bossId });   // the leader round counts its boss wave
        scores.push({ r: m.round, total: sc.total, dmg: sc.dmg, surv: sc.surv, pen: sc.pen });
        phi = W.PHI * sc.total;
        takeSnap(m, ps, sc);
        if (W.dump && m.round >= 10) (lineup ??= []).push({ r: m.round, boss: m.bossId, bossPair: sc.boss?.key, funds: ps.funds, lvl: ps.shop.level, lp: ps.lp, score: { total: sc.total, dmg: sc.dmg, surv: sc.surv, pen: sc.pen }, per: sc.per,
          bonds: Object.fromEntries(Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers)).map(([b, v]) => [b, [v.count, v.tier, v.layers || 0]])),
          bench: ps.hand.filter((p) => p && p.kind === 'chess').map((p) => p.id), board: [...ps.board.entries()].filter(([, p]) => p?.kind === 'chess').map(([k, p]) => [k, p.id, p.dir || 'RIGHT', (p.items || []).map((x) => x.id)]) });
        if ((boss || m.round >= 14) && lineup && lineup.length) lineup[lineup.length - 1].val = validate(m, ps, sc);
        if (boss || m.round >= 14) done = true;
      } catch (e) { scores.push({ r: m.round, err: String(e?.stack || e).slice(0, 300) }); done = true; }
      return out;
    };

    const prep = t.mode === 'teacher'
      ? B.createBotPrepSteps({ resolveTemp, *arrangeSteps(m, ps, o) { if (!ended && st) { rec(m, ps, X.A.END); ended = true; } return yield* B.arrangeSteps(m, ps, o); } })
      : B.createBotPrepSteps({ ...X.economyActions((m, ps, v, mask, st2) => decider(m, ps, v, legalMask(m, ps, v, st2), st2)), resolveTemp });
    const strategy = defineBotStrategy({
      id: 'econ', base: LEGACY_BOT, ...prep,
      pickBand(m, ps) { return m.gd.bandIds().includes(BAND) && !m.bandTaken(BAND, ps.playerId) ? BAND : B.botPickBand(m, ps); },
      *prepBegin(m, ps, o) {
        inject(m, ps);
        if (t.mode === 'teacher') { wrapTeacher(m, ps); st = { refreshes: 0, buys: 0, sells: 0, steps: 0 }; ended = false; }
        m.botRehearsal = 0;
        return yield* prep.prepBegin.call(this, m, ps, o);
      },
      *prepEnd(m, ps, job) { ended = true; return yield* prep.prepEnd.call(this, m, ps, job); },
    });
    let summary = null;
    const m = new Match({
      roomCode: 'EC', mode: 'solo', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
      seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
      seed: t.seed, data, log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0,
      botStrategy: strategy, botStrategySeats: {}, send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
    });
    m.start();
    await runMatch(m, () => done || summary != null, { maxSteps: 5e6 });
    const ps = m.order[0];
    const final = scores.length ? scores[scores.length - 1] : { total: 0 };
    const latePen = scores.filter((s) => s.r >= 8 && s.r <= 13).reduce((a, s) => a + (s.pen || 0), 0);
    const res = { seed: t.seed, band: ps?.bandId, rounds: m.round, R: (final.total || 0) - latePen, final, latePen, scores, injected, n: traj.length,
      lineup: lineup || null, err: scores.find((s) => s.err)?.err || null };
    if (traj.length) {
      const n = traj.length, D = traj[0].obs.length;
      const obs = new Float32Array(n * D), mask = new Uint8Array(n * X.N_ACT), a = new Int16Array(n), logp = new Float32Array(n), value = new Float32Array(n), round = new Int16Array(n), phiA = new Float32Array(n);
      traj.forEach((s, i) => { obs.set(s.obs, i * D); mask.set(s.mask, i * X.N_ACT); a[i] = s.a; logp[i] = s.logp; value[i] = s.value; round[i] = s.round; phiA[i] = s.phi; });
      res.traj = { n, D, obs, mask, a, logp, value, round, phi: phiA };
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
  const cfg = { net: NET || null, greedy: GREEDY === '1', PHI: +(process.env.ECON_PHI || 0.5), dump: MODE_ === 'dump' };
  fs.mkdirSync(OUT, { recursive: true });
  const tasks = Array.from({ length: +G }, (_, i) => ({ seed: +S0 + i, mode: MODE_ === 'teacher' || (MODE_ === 'dump' && !NET) ? 'teacher' : 'policy' }));
  const files = Object.fromEntries(['obs.f16', 'mask.u8', 'a.i16', 'logp.f32', 'value.f32', 'round.i16', 'phi.f32'].map((f) => [f, fs.openSync(`${OUT}/${f}`, 'w')]));
  const games = []; let N = 0, D = 0, next = 0, done = 0; const t0 = Date.now();
  const lineups = [];
  await new Promise((resolve) => {
    let alive = Math.min(+JOBS, tasks.length);
    for (let w = 0, n = alive; w < n; w++) {
      const worker = new Worker(SELF, { workerData: { gf: true, version: VERSION, cfg }, argv: ['--version', VERSION] });
      const feed = () => { if (next >= tasks.length) { worker.terminate(); if (--alive === 0) resolve(); return; } worker.postMessage(tasks[next++]); };
      worker.on('message', (msg) => {
        if (msg.ready) return feed();
        const r = msg.res; const tr = r.traj;
        if (tr && tr.n) {
          D = tr.D;
          fs.writeSync(files['obs.f16'], new Uint16Array(new Float16Array(tr.obs).buffer));
          for (const [f, k] of [['mask.u8', 'mask'], ['a.i16', 'a'], ['logp.f32', 'logp'], ['value.f32', 'value'], ['round.i16', 'round'], ['phi.f32', 'phi']]) fs.writeSync(files[f], tr[k]);
        }
        games.push({ seed: r.seed, start: N, n: tr ? tr.n : 0, R: r.R, final: r.final, latePen: r.latePen, band: r.band, rounds: r.rounds, err: r.err, injected: r.injected, scores: r.scores?.map((s) => [s.r, +(s.total ?? 0).toFixed(3), +(s.dmg ?? 0).toFixed(3), +(s.surv ?? 0).toFixed(3), +(s.pen ?? 0).toFixed(2)]) });
        if (r.lineup) lineups.push({ seed: r.seed, R: r.R, band: r.band, lineup: r.lineup });
        N += tr ? tr.n : 0; done++;
        if (done % 100 === 0) process.stderr.write(`${done}/${tasks.length} ${((Date.now() - t0) / 1000) | 0}s\n`);
        feed();
      });
      worker.on('error', (e) => { console.error('worker error', e); if (--alive === 0) resolve(); });
    }
  });
  for (const fd of Object.values(files)) fs.closeSync(fd);
  games.sort((a, b) => a.start - b.start);
  fs.writeFileSync(`${OUT}/games.json`, JSON.stringify({ N, D, nAct: 18, mode: MODE_, games }));
  if (lineups.length) fs.writeFileSync(`${OUT}/lineups.json`, JSON.stringify(lineups));
  const ok = games.filter((g) => !g.err);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
  console.log(JSON.stringify({ out: OUT, mode: MODE_, games: games.length, errors: games.length - ok.length, N, D, R: +mean(ok.map((g) => g.R)).toFixed(3),
    dmg: +mean(ok.map((g) => g.final?.dmg || 0)).toFixed(3), surv: +mean(ok.map((g) => g.final?.surv || 0)).toFixed(3), band: [...new Set(ok.map((g) => g.band))].join(','), sec: Math.round((Date.now() - t0) / 1000) }));
}
