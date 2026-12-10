// Manual battle-free play (2026-11-29): the remake's own server and browser client, with the training env's
// out-of-battle rules (../rules.mjs: empty 2 s battles, estimated layer gains at every prep start, bounties paid at once)
// and a side panel (http://127.0.0.1:3301) that shows, for the human player of a 规程 match, every operator's buffs by
// source (bond / item → ATK %, ASPD, damage ×, riders, HP, DEF, damage reduction) and the score the training uses, plus
// a skill page whose choices (../loadout.json) the measurements and the training use.
// Loaded into the server AND its version match hosts through NODE_OPTIONS (a host is a forked child that inherits the
// environment):  NODE_OPTIONS="--import file://<this file>" node server/index.js   (see manual/start.sh)
import http from 'node:http';
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const HERE = fileURLToPath(new URL('.', import.meta.url));
const ECON = fileURLToPath(new URL('..', import.meta.url));
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
const PORT = +(process.env.ECON_PANEL_PORT || 3301);
const LOADOUT = `${ECON}loadout.json`;

const { Match } = await import(R('server/match/Match.js'));
const { PlayerState } = await import(R('server/match/PlayerState.js'));
const rules = await import(pathToFileURL(`${ECON}rules.mjs`).href);
rules.install({ Match, PlayerState });

const live = new Map();              // playerId → ps (human seats of 规程 matches in this process)
const lastState = new Map();         // playerId → last state shown (kept after the match ends)
const history = new Map();           // playerId → [state at each battle start = the prep's final lineup]
fs.mkdirSync(`${HERE}logs`, { recursive: true });
let panel = null, scoreMod = null, scoreStamp = Date.now(), remeasure = { running: false, log: '' };
const readLoadout = () => { try { return JSON.parse(fs.readFileSync(LOADOUT, 'utf8')); } catch { return {}; } };

const start = PlayerState.prototype.startRound;
PlayerState.prototype.startRound = function (...a) {
  const out = start.apply(this, a);
  try {
    if (rules.isRegulation(this.m) && !this.isBot) {
      if (!this._econLoadout) { this._econLoadout = true; const lo = readLoadout(); if (Object.keys(lo).length) this.setLoadout(lo); }
      live.set(this.playerId, this);
      ensurePanel();
    }
  } catch { /* the panel never breaks a match */ }
  return out;
};

const enemiesOf = (wave) => (wave?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
// the leader round has no normal battle: snapshot its final prep when the Final Assault starts
const startFA = Match.prototype.startFinalAssault;
Match.prototype.startFinalAssault = function (...a) {
  if (rules.isRegulation(this)) for (const ps of this.order || []) if (ps && !ps.isBot && live.get(ps.playerId) === ps) {
    stateOf(ps).then((st) => {
      st.snapshot = `第 ${st.round} 回合（领袖回合）休整期结束`;
      const h = history.get(ps.playerId) || []; h.push(st); history.set(ps.playerId, h); lastState.set(ps.playerId, st);
      fs.appendFile(`${HERE}logs/${this.roomCode}_${this.seed}.jsonl`, JSON.stringify(st) + '\n', () => {});
    }).catch(() => {});
  }
  return startFA.apply(this, a);
};
const normalOpts = Match.prototype._normalOpts;
Match.prototype._normalOpts = function (ps, o = {}) {
  const r = normalOpts.call(this, ps, o);
  if (!o.preview && rules.isRegulation(this) && ps && !ps.isBot) {
    stateOf(ps).then((st) => {
      st.snapshot = `第 ${st.round} 回合休整期结束（开战时）`;
      const h = history.get(ps.playerId) || []; h.push(st); history.set(ps.playerId, h);
      fs.appendFile(`${HERE}logs/${this.roomCode}_${this.seed}.jsonl`, JSON.stringify(st) + '\n', () => {});
    }).catch(() => {});
  }
  return r;
};
async function stateOf(ps) {
  scoreMod ??= await import(pathToFileURL(`${ECON}score7.mjs`).href + `?v=${scoreStamp}`);   // re-imported after a re-measure (fresh tables)
  const m = ps.m, gd = ps.gd || m.gd;
  let sc = null, err = null;
  try { sc = scoreMod.scoreLineup(gd, ps, { round: m.round, enemies: enemiesOf(m.wave || m.bossGroupOf?.(ps)?.wave), bossId: m.bossId }); } catch (e) { err = String(e?.stack || e).slice(0, 400); }
  const bn = (b) => gd.bond?.(b)?.name || b;
  return {
    player: ps.name || ps.playerId, room: m.roomCode, round: m.round, phase: m.phase, funds: ps.funds, lp: ps.lp, shop: ps.shop.level,
    deploy: `${ps.deployCount}/${ps.deployCap}`, boss: m.bossId ? (gd.boss?.(m.bossId)?.name || m.bossId) : null, bossPair: sc?.boss?.key,
    score: sc && { total: +sc.total.toFixed(2), dmg: +sc.dmg.toFixed(2), surv: +sc.surv.toFixed(2), pen: +sc.pen.toFixed(2), ursusTemp: +(sc.ursusTemp || 0).toFixed(1), sRaw: sc.sRaw }, err,
    bonds: Object.entries(ps.bonds || {}).filter(([, v]) => v && (v.active || v.layers || v.count)).map(([b, v]) => ({ id: b, name: bn(b), count: v.count || 0, tier: v.tier || 0, active: !!v.active, layers: v.layers || 0 }))
      .sort((x, y) => (y.active - x.active) || (y.layers - x.layers)),
    ops: (sc?.per || []).map((p) => {
      const piece = ps.board.get(p.tile);
      return { ...p, items: (piece?.items || []).map((it) => gd.item(it.id)?.name || it.id),
        src: (p.src || []).map((s) => ({ ...s, k: bn(s.k) })) };
    }).sort((a, b) => b.dmg - a.dmg),
    bench: ps.hand.filter((p) => p && p.kind === 'chess').map((p) => (gd.chess(p.id)?.name || p.id) + (gd.isGolden(p.id) ? '★' : '')),
    handItems: ps.hand.filter((p) => p && p.kind === 'item').map((p) => gd.item(p.id)?.name || p.id),
    lastGain: ps._econLastGain || null, bounty: ps._econBounty || 0, log: (ps._econLog || []).slice(-40),
  };
}

let skillCache = null;
async function skills() {
  if (skillCache) return skillCache;
  const { getVersionData } = await import(R('server/data.js'));
  const { loadoutOptions } = await import(R('shared/protocol.js'));
  const data = getVersionData('act3autochess@V3_1');
  const C = data.chess;
  const out = [];
  for (const [id, base] of Object.entries(C)) {
    if (base.isGolden || base.visible === false || base.isHidden || base.isDiy || (base.baseId && base.baseId !== id)) continue;
    const golden = base.goldenId ? C[base.goldenId] : null;
    const opt = loadoutOptions(base, golden);
    if (opt.skills.length <= 1 && opt.modules.length <= 1) continue;
    const sk = (base.skills || []).filter((s) => opt.skills.includes(s.index)).map((s) => ({ index: s.index, name: s.name || `技能${s.index + 1}`, desc: String(s.description || s.desc || '').replace(/<[^>]+>/g, '').slice(0, 160) }));
    const md = opt.modules.map((u) => ({ id: u, name: u === 'none' ? '不带模组' : ((golden?.modules || []).find((x) => x.uniEquipId === u)?.name || u) }));
    out.push({ id, name: base.name, tier: base.tier, skills: sk, defaultSkill: opt.defaultSkill, modules: md, defaultModule: opt.defaultModule });
  }
  out.sort((a, b) => a.tier - b.tier || a.name.localeCompare(b.name, 'zh'));
  return (skillCache = out);
}

function body(req) { return new Promise((res) => { let s = ''; req.on('data', (d) => { s += d; if (s.length > 2e6) req.destroy(); }); req.on('end', () => res(s)); }); }
function json(res, code, v) { res.writeHead(code, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' }); res.end(JSON.stringify(v)); }

function ensurePanel() {
  if (panel) return;
  panel = http.createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://x');
      if (u.pathname === '/' || u.pathname === '/index.html') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(fs.readFileSync(`${HERE}panel.html`)); return; }
      if (u.pathname === '/api/state') {
        const out = [];
        for (const [pid, ps] of [...live.entries()].reverse()) {
          let st = null;
          if (ps.m && !ps.m.disposed && !ps.m.ended) { try { st = await stateOf(ps); lastState.set(pid, st); } catch { st = null; } }
          st ??= lastState.get(pid) ? { ...lastState.get(pid), ended: true } : null;
          if (st) out.push({ ...st, pid, rounds: (history.get(pid) || []).map((h) => h.round) });
          if (out.length >= 3) break;
        }
        return json(res, 200, out);
      }
      if (u.pathname === '/api/history') { const h = history.get(u.searchParams.get('pid')) || []; return json(res, 200, h.find((x) => String(x.round) === u.searchParams.get('round')) || null); }
      if (u.pathname === '/api/skills' && req.method === 'GET') return json(res, 200, { ops: await skills(), loadout: readLoadout() });
      if (u.pathname === '/api/skills' && req.method === 'POST') {
        const lo = JSON.parse(await body(req) || '{}');
        fs.writeFileSync(LOADOUT, JSON.stringify(lo, null, 1));
        return json(res, 200, { ok: true, n: Object.keys(lo).length });
      }
      if (u.pathname === '/api/remeasure' && req.method === 'POST') {
        if (!remeasure.running) {
          remeasure = { running: true, log: '', started: Date.now() };
          const p = spawn('/bin/sh', ['-c', 'node measure_dps2.mjs cycle_dps2.json 6 && node measure_zones.mjs zones.json 6 && node measure_cal.mjs zones.json 4'], { cwd: ECON, env: process.env });
          const add = (d) => { remeasure.log = (remeasure.log + String(d)).slice(-4000); };
          p.stdout.on('data', add); p.stderr.on('data', add);
          p.on('exit', (code) => { remeasure.running = false; remeasure.code = code; remeasure.ended = Date.now(); scoreMod = null; scoreStamp = Date.now(); });
        }
        return json(res, 200, remeasure);
      }
      if (u.pathname === '/api/remeasure') return json(res, 200, remeasure);
      res.writeHead(404); res.end('not found');
    } catch (e) { json(res, 500, { error: String(e?.message || e) }); }
  });
  panel.on('error', () => { /* another process already serves the panel */ });
  panel.listen(PORT, '127.0.0.1');
}
