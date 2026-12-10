// Layer-gain review page (2026-11-29): every operator's estimated in-battle layer gain per battle as the training
// uses it (../rates.json, from the 2000-game legacy corpus), next to its trait text, per-battle cap, sample size and — for
// skill-triggered traits — a reference value from its measured skill rate with the chosen skill. Edits are saved to
// ../rates_user.json (per chess × bond: [R1–5, R6–9, R10–13]); the training and the manual server merge them later.
// Standalone: reads the data files only, never touches the running manual server.   node rates_server.mjs  → :3303
import http from 'node:http';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const ECON = fileURLToPath(new URL('..', import.meta.url));
const V = (process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url))) + '/data/versions/act3autochess-v3_1';
const PORT = +(process.env.RATES_PORT || 3303);
const rd = (p, d = {}) => { try { return JSON.parse(fs.readFileSync(p, 'utf8')); } catch { return d; } };
const asMap = (x, key) => (Array.isArray(x) ? Object.fromEntries(x.map((r) => [r[key], r])) : x);
const GAIN_KEYS = /useskill|onstart|enemykilled|selfkill|abflag|epbreak|sleepstun|switchhand|ADD_BOND|bondstackmax|battlestart|ursusexbondcnt/;
// what the training actually injects (../gains.mjs on the 规程 data): capped base, elite = 2× an edited normal, deploy
// traits at 不屈 off / 100 / 200 layers, skill traits from the chosen skill's measured rate
process.argv.push('--version', 'act3autochess@V3_1');
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const { pathToFileURL } = await import('node:url');
await import(pathToFileURL(`${REPO}/tools/versions/runtime.mjs`).href);
const { getData } = await import(pathToFileURL(`${REPO}/server/data.js`).href);
const { GameData } = await import(pathToFileURL(`${REPO}/server/match/gamedata.js`).href);
let GD = null, GN = null;
async function used(id, bonds) {
  GD ??= new GameData(getData({ log: { warn() {}, error() {}, info() {} } }));
  GN = await import(pathToFileURL(`${ECON}gains.mjs`).href + `?t=${Date.now()}`);     // fresh rates_user.json each request
  const rec = GD.chess(id); if (!rec) return null;
  const ops = [{ uid: 1, id, bonds: rec.bonds || [] }];
  const at = (indomL, round) => GN.battleGains(GD, { round, ops, active: new Set(bonds), indom: { active: indomL != null, layers: indomL || 0 }, links: new Map() }).perOp.get(1);
  const tr = GN.traitsOf(GD, id);
  const deploy = tr.gain.some((g) => g.type === 'deploy');
  return { late: at(null, 12), early: at(null, 3), mid: at(null, 7), deploy, d100: deploy ? at(100, 12) : null, d200: deploy ? at(200, 12) : null, link: tr.link };
}

async function rows() {
  const C = asMap(rd(`${V}/chess.json`), 'chessId'), G = asMap(rd(`${V}/garrisons.json`), 'garrisonId'), B = asMap(rd(`${V}/bonds.json`), 'bondId');
  const RATES = rd(`${ECON}rates.json`), META = rd(`${ECON}rates_meta.json`, { ops: {} }).ops, TAB = rd(`${ECON}cycle_dps2.json`, { ops: {} }).ops, USER = rd(`${ECON}rates_user.json`);
  const LO = rd(`${ECON}loadout.json`), REF = rd(`${ECON}rates_skillref.json`);
  const out = [];
  for (const [id, c] of Object.entries(C)) {
    if (c.visible === false || c.isHidden || id.includes('_diy')) continue;
    const gars = (c.garrisonIds || []).map((g) => G[g]).filter(Boolean);
    const gain = gars.filter((g) => (String(g.desc || '').includes('战斗中') || String(g.desc || '').includes('战斗开始') || String(g.desc || '').includes('休整期')) && (GAIN_KEYS.test(g.effectKey || '') || /SERVER_ADD_BOND_POSITION/.test(g.effectKey || '')));
    const linky = gars.some((g) => /bondstackmax|ADD_BOND|SERVER_ADD_BOND_POSITION|sleepstun/.test(g.effectKey || ''));
    if (!gain.length && !RATES[id] && !linky) continue;
    const base = C[c.baseId || id] || c;
    const skillName = (() => { const lo = LO[c.baseId || id]; const idx = lo?.skill ?? (base.skills || []).find((s) => s.isDefault)?.index ?? base.skill?.index; return (base.skills || []).find((s) => s.index === idx)?.name || base.skill?.name || ''; })();
    const bb = Object.assign({}, ...gain.map((g) => g.bb || {}));
    const sps = TAB[id]?.sps || 0;
    const bonds = new Set([...Object.keys(RATES[id] || {}), ...Object.keys(USER[id] || {})]);
    // a trait that adds to "已激活的【X】" / "自身已激活的盟约" with no corpus data yet: show its bonds anyway
    if (!bonds.size) for (const g of gain) {
      const named = [...String(g.desc || '').matchAll(/【([^】]+)】/g)].map((x) => Object.values(B).find((b) => b.name === x[1])?.bondId).filter(Boolean);
      for (const b of named.length ? named : (c.bonds || [])) bonds.add(b);
    }
    const u = await used(id, [...bonds]);
    out.push({
      id, name: c.name, elite: !!c.isGolden, tier: c.tier, skill: skillName, used: u,
      trait: gain.map((g) => g.desc).join('\n') || gars.map((g) => g.desc).filter((d) => String(d).includes('战斗中')).join('\n'),
      keys: gain.map((g) => g.effectKey), add: bb.bond_add_count ?? null, cap: bb.max_add_count_per_battle ?? null,
      skillRef: /useskill/.test(gain.map((g) => g.effectKey).join(' ')) && bb.bond_add_count ? (REF[id] ? { perMin: REF[id].in60s, est: Math.min(bb.max_add_count_per_battle ?? Infinity, bb.bond_add_count * REF[id].in60s), fresh: true } : { perMin: +(sps * 60).toFixed(2), est: Math.min(bb.max_add_count_per_battle ?? Infinity, bb.bond_add_count * sps * 60) }) : null,
      fielded: META[id]?._fielded?.n || [0, 0, 0],
      bonds: [...bonds].map((b) => ({ id: b, name: B[b]?.name || b, rate: RATES[id]?.[b] || [0, 0, 0], user: USER[id]?.[b] || null, n: META[id]?.[b]?.n || [0, 0, 0], member: (c.bonds || []).includes(b) })),
    });
  }
  out.sort((a, b) => a.tier - b.tier || a.name.localeCompare(b.name, 'zh') || (a.elite - b.elite));
  return out;
}

const body = (req) => new Promise((res) => { let s = ''; req.on('data', (d) => { s += d; }); req.on('end', () => res(s)); });
http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url, 'http://x');
    if (u.pathname === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); return res.end(fs.readFileSync(`${HERE}rates.html`)); }
    if (u.pathname === '/api/rates' && req.method === 'GET') { res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' }); return res.end(JSON.stringify({ rows: await rows(), games: rd(`${ECON}rates_meta.json`, {}).games || 0 })); }
    if (u.pathname === '/api/rates' && req.method === 'POST') {
      const user = JSON.parse(await body(req) || '{}');
      fs.writeFileSync(`${ECON}rates_user.json`, JSON.stringify(user, null, 1));
      res.writeHead(200, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ ok: true, n: Object.keys(user).length }));
    }
    res.writeHead(404); res.end();
  } catch (e) { res.writeHead(500); res.end(String(e?.message || e)); }
}).listen(PORT, '127.0.0.1', () => console.log(`layer-gain review on http://127.0.0.1:${PORT}`));
