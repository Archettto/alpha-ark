// Formal evaluation on the web remake (2026-12-14; the remake may differ from the real game, but anyone can run it, so it is a
// common yardstick): N solo matches (规程 mode_single_20, seeds s0 … s0+N−1) of any
// Stronghold-Protocol checkout (SP_REPO; the upstream one unmodified), our AI as the seat's player (demo/upeval_ai.mjs: the
// attention net decides every prep step, 机变 card, the band 复奏, the core group and 选择自编; serve_gen lays out every round),
// in worker threads, virtual time. One JSON line per game (seed, map, leaders, core group, bans, 自选, LP by round, Final
// Assault / Hidden Core outcome and kill time, lineups, errors) to <out>/games.jsonl; demo/upeval_stats.py aggregates.
// `lp` rows: [round, LP at the prep start (= after the previous round), shop level at the prep start, fielded, deploy cap,
// active layers at the prep end] (sh_env real.lp has the level at the prep end and the layers after onPrepEnd); `fa` / `hc`:
// { share of the pool depleted, team LP at the end, kill, sec (in-game seconds as sh_env faSec / hcSec), hidSum }.
//
// usage: node demo/upeval.mjs <out_dir> <games> <seed0> [jobs=8]
// env:
//   SP_REPO           the remake checkout (required)
//   UPEVAL_NET        the attention net export (required; <net> + <net>.json)
//   UPEVAL_GEN_PORTS  serve_gen ports, comma list (required unless UPEVAL_GEN=0); the match seed picks the port
//   UPEVAL_GEN_MODE / UPEVAL_GEN_K  sent with each request (unset: the server's own --mode / --K)
//   UPEVAL_AUTOSELL=1     a full 整备区 at the prep end → the legacy bot sells (SH_NO_AUTOSELL=0); default off
//   UPEVAL_CORE=off       core group 0 instead of the net's choice
//   UPEVAL_STEPS=1        every decision [round, phase, candidates, action] in the record (validation)
//   UPEVAL_RESUME=1       skip seeds already in games.jsonl
//   ECON_VERSION (act3autochess@V3_1_1), ECON_MODE (mode_single_20), ECON_POTENTIAL / ECON_CULTIVATE (潜能 / 练度 as training),
//   ECON_DIY_POOL, ECON_DIY_TIERS, ECON_MORPHFEAT=1, ECON_NO_ITEM_SELL, ECON_OFFER_WAIT, SH_ITEM_ROW, ECON_OFFER_FEAT,
//   ECON_MERGE_FEAT (the net's input / candidate switches; demo/upeval.sh sets them as the formal test)
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';
import fs from 'node:fs';
import os from 'node:os';

const SELF = fileURLToPath(import.meta.url);
const VERSION = process.env.ECON_VERSION || 'act3autochess@V3_1_1';
const MODE = process.env.ECON_MODE || 'mode_single_20';

if (!isMainThread) {
  const REPO = workerData.repo;
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { getData } = await import(R('server/data.js'));
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const { makeAI } = await import(pathToFileURL(fileURLToPath(new URL('./upeval_ai.mjs', import.meta.url))).href);
  const AI = await makeAI({ REPO, data, cfg: workerData.cfg });

  async function play(seed) {
    const t0 = Date.now();
    let summary = null;
    const logErrs = [];
    const m = new Match({
      roomCode: 'UPEVAL', mode: 'solo', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
      seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
      seed, data, log: { info() {}, debug() {}, warn() {}, error: (...a) => logErrs.push(a.map(String).join(' ').slice(0, 300)) },
      scheduler: new VirtualScheduler(), botRehearsal: 0, botStrategy: AI.strategy, botStrategySeats: {}, clientCombat: true,
      send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
    });
    const ps = m.order[0];
    AI.setup(m, ps);
    // each leader fight's end: the share of the pool depleted, the team LP, when it ended (in-game seconds) and whether the
    // leader fell (env_full's _finishFinal wrapper; observation only)
    const fin = {};
    m._finishFinal = function (hidden, resultOf) {
      const k = hidden ? 'hc' : 'fa';
      if (this.bossPool && fin[k] == null && this.phase === (hidden ? 'HIDDEN_CORE' : 'FINAL_ASSAULT')) {
        const p = this.bossPool;
        const gt = this.runner ? this.runner.time : null;
        const kill = this._finalEnding ? this._finalEnding === 'cleared' : p.hp <= 0;
        fin[k] = { share: p.maxHp > 0 ? +Math.max(0, Math.min(1, 1 - p.hp / p.maxHp)).toFixed(4) : 0, lp: this.teamLp, kill,
          sec: gt == null ? null : +(gt / this.gd.combatTimeScale).toFixed(2), hidSum: this.hiddenLayerSum };
      }
      return Match.prototype._finishFinal.call(this, hidden, resultOf);
    };
    let err = null;
    try {
      m.start();
      const ok = await runMatch(m, () => summary != null, { maxSteps: 5e6 });
      if (!ok) err = 'match did not end';
    } catch (e) { err = String(e?.stack || e).slice(0, 600); }
    const S = AI.stateOf(ps);
    const preps = S.rounds.filter((x) => x.t !== 'card');
    const last = preps[preps.length - 1] || null;
    const r14 = preps.find((x) => x.r === m.gd.bossRound) || null;
    const rec = {
      seed, repo: REPO, map: m.stageId, faBoss: m.bossId, hcBoss: m.hiddenBossId, band: ps.bandId,
      bans: [...(m.disabledBonds || [])], core: S.core, bondGroup: m.bondChoice?.picked ?? null, diy: S.diy,
      win: summary ? !!summary.victory : null, hid: !!m.hiddenReached, hcl: summary ? !!summary.hiddenCleared : null,
      dead: !ps.alive && m.round < m.gd.bossRound, round: m.round, lvl: ps.shop.level, lpEnd: ps.lp,
      fa: fin.fa || null, hc: fin.hc || null, hidSum: m.hiddenLayerSum ?? null,
      lp: preps.map((x) => [x.r, x.lp, x.lvl, x.fielded ?? null, x.cap ?? null, x.layers ?? null]),
      picks: preps.filter((x) => x.pick).map((x) => [x.r, ...x.pick]), pickMs: preps.reduce((a, x) => a + (x.pickMs || 0), 0),
      handFull: preps.filter((x) => x.handFull).map((x) => x.r), autoSell: preps.filter((x) => x.autoSell).map((x) => x.r),
      acts: preps.reduce((a, x) => a + x.acts, 0), fails: preps.reduce((a, x) => a + (x.fails || 0), 0), cmds: preps.reduce((a, x) => a + (x.cmds || 0), 0),
      cards: S.rounds.filter((x) => x.t === 'card').map((x) => [x.r, x.a]),
      l14: r14 ? { board: r14.board, bonds: r14.bonds, layers: r14.layers } : null,
      fin: last ? { r: last.r, board: last.board, bonds: last.bonds, layers: last.layers } : null,
      summary: summary ? { victory: summary.victory, reason: summary.reason ?? null, hiddenCleared: summary.hiddenCleared ?? null } : null,
      err, errors: [...(m.errors || []).map((e) => `${e.label}: ${e.message}`.slice(0, 300)), ...logErrs.slice(0, 5), ...S.errs],
      sec: +((Date.now() - t0) / 1000).toFixed(1),
    };
    if (workerData.cfg.logSteps) rec.steps = S.steps;
    try { m.dispose(); } catch { /* done */ }
    return rec;
  }

  parentPort.on('message', async (msg) => {
    if (msg.seed == null) { process.exit(0); }
    let rec;
    try { rec = await play(msg.seed); } catch (e) { rec = { seed: msg.seed, err: String(e?.stack || e).slice(0, 600), errors: [] }; }
    parentPort.postMessage({ rec, rss: process.memoryUsage().rss });
  });
  parentPort.postMessage({ ready: true });
} else {
  const [OUT, G = '10', S0 = '9700000', J = '8'] = process.argv.slice(2);
  if (!OUT) { console.error('usage: node demo/upeval.mjs <out_dir> <games> <seed0> [jobs]'); process.exit(2); }
  const REPO = process.env.SP_REPO;
  if (!REPO || !fs.existsSync(`${REPO}/server/match/Match.js`)) throw new Error('SP_REPO: a Stronghold-Protocol checkout');
  const NET = process.env.UPEVAL_NET;
  if (!NET || !fs.existsSync(NET) || !fs.existsSync(NET + '.json')) throw new Error('UPEVAL_NET: an attention net export');
  const genOff = process.env.UPEVAL_GEN === '0';
  const genPorts = genOff ? [] : String(process.env.UPEVAL_GEN_PORTS || '').split(',').map((x) => +x.trim()).filter((x) => x > 0);
  if (!genOff && !genPorts.length) throw new Error('UPEVAL_GEN_PORTS: serve_gen ports (or UPEVAL_GEN=0)');
  const POT = /^[1-6]$/.test(process.env.ECON_POTENTIAL || '') ? +process.env.ECON_POTENTIAL : null;
  const CULT = /^([1-6*]=[0-3])(,[1-6*]=[0-3])*$/.test(process.env.ECON_CULTIVATE || '') ? Object.fromEntries(process.env.ECON_CULTIVATE.split(',').map((x) => x.split('=')).map(([k, v]) => [k, +v])) : null;
  const cfg = {
    net: NET, genPorts, genMode: process.env.UPEVAL_GEN_MODE || null, genK: process.env.UPEVAL_GEN_K ? +process.env.UPEVAL_GEN_K : null,
    autosell: process.env.UPEVAL_AUTOSELL === '1', coreChoice: process.env.UPEVAL_CORE === 'off' ? 'off' : 'model',
    potential: POT, cultivate: CULT, logSteps: process.env.UPEVAL_STEPS === '1',
  };
  fs.mkdirSync(OUT, { recursive: true });
  const file = `${OUT}/games.jsonl`;
  const done = new Set();
  if (process.env.UPEVAL_RESUME === '1' && fs.existsSync(file)) for (const l of fs.readFileSync(file, 'utf8').split('\n')) { try { const r = JSON.parse(l); if (r && r.seed != null && !r.err) done.add(r.seed); } catch { /* partial line */ } }
  else if (fs.existsSync(file)) fs.renameSync(file, `${file}.${Date.now()}.bak`);
  const seeds = Array.from({ length: +G }, (_, i) => +S0 + i).filter((s) => !done.has(s));
  let git = null; try { git = (await import('node:child_process')).execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'HEAD']).toString().trim(); } catch { /* not a git checkout */ }
  const meta = { repo: REPO, repoHead: git, version: VERSION, mode: MODE, games: +G, seed0: +S0, jobs: +J, cfg, env: Object.fromEntries(Object.entries(process.env).filter(([k]) => /^(ECON_|SH_|UPEVAL_|SP_)/.test(k))), start: new Date().toISOString(), host: os.hostname() };
  fs.writeFileSync(`${OUT}/meta.json`, JSON.stringify(meta, null, 1));
  const fd = fs.openSync(file, 'a');
  let next = 0, fin = 0, live = 0;
  const t0 = Date.now();
  const n = Math.min(+J, seeds.length);
  console.log(`upeval ${seeds.length} games (${done.size} done before) seeds ${S0}… on ${REPO} (${git}) net ${NET} jobs ${n}`);
  if (!seeds.length) process.exit(0);
  let tally = { win: 0, hid: 0, hcl: 0, dead: 0, err: 0 };
  await new Promise((resolve) => {
    for (let j = 0; j < n; j++) {
      const w = new Worker(SELF, { workerData: { repo: REPO, cfg, version: VERSION }, resourceLimits: { maxOldGenerationSizeMb: 3072 } });
      live++;
      const feed = () => { if (next < seeds.length) w.postMessage({ seed: seeds[next++] }); else w.postMessage({ seed: null }); };
      w.on('message', (msg) => {
        if (msg.ready) { feed(); return; }
        const r = msg.rec;
        fs.writeSync(fd, JSON.stringify(r) + '\n');
        fin++;
        if (r.win) tally.win++; if (r.hid) tally.hid++; if (r.hcl) tally.hcl++; if (r.dead) tally.dead++; if (r.err || (r.errors || []).length) tally.err++;
        const el = (Date.now() - t0) / 1000;
        console.log(`[${fin}/${seeds.length}] seed ${r.seed} ${r.err ? 'ERR ' + String(r.err).slice(0, 120) : `r${r.round} ${r.dead ? 'dead' : r.win ? (r.hid ? (r.hcl ? 'FA+HC' : 'FA, HC lost') : 'FA') : 'FA lost'} core ${r.core?.pick ?? '-'} ${r.sec}s`} | FA ${tally.win} HC ${tally.hcl}/${tally.hid} dead ${tally.dead} err ${tally.err} | ${(el / fin * (seeds.length - fin) / 60).toFixed(1)} min left, rss ${(msg.rss / 1e9).toFixed(1)} GB`);
        feed();
      });
      w.on('error', (e) => { console.error(`worker ${j} error:`, e?.stack || e); });
      w.on('exit', () => { if (--live === 0) resolve(); });
    }
  });
  fs.closeSync(fd);
  meta.end = new Date().toISOString(); meta.sec = Math.round((Date.now() - t0) / 1000);
  fs.writeFileSync(`${OUT}/meta.json`, JSON.stringify(meta, null, 1));
  console.log(`done ${fin} games in ${meta.sec} s: FA ${tally.win} HC ${tally.hcl}/${tally.hid} dead ${tally.dead} err ${tally.err}`);
}
