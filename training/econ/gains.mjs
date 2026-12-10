// In-battle layer gains of one (skipped) battle — the estimate the battle-free rules inject at the next prep start
// (review 2026-11-29). Shared by rules.mjs (training env + manual server) and the review page.
//
//   base       rates.json (legacy corpus) with the manual edits (rates_user.json): an edited normal chess sets its elite to
//              2× the normal values; every bond capped at the trait's per-battle cap
//   deploy     "部署时 +N（每场至多 M）": min(M, N × deploys), deploys = 1 + KNOCKDOWNS × p, p = 不屈's redeploy chance
//              min(1, 0.18 + 0.004 L) while 不屈 is active (else 0) — more 不屈 layers, more redeploys, more gains
//   skill      "开启技能时 +N（每场至多 M）": min(M, N × skill activations in 60 s with the chosen skill, rates_skillref.json);
//              no activation against a dummy (healer skills) → the base value stays
//   cap        Mon3tr (+30 % / +60 %) and 凛御银灰 (+75 % / +150 %, 谢拉格 / 灵巧 only) on their target, 薇薇安娜 (+7 / +14) on
//              every other fielded operator sharing a bond with her: a bond at its cap rises to min(new cap, potential)
//              (skill / deploy traits: their formula; others [ASSUMED] ×1.5)
//   gift       阿米娅 (+1 / +2 per gain of the target), 华法琳 (the target gets "开启技能时 +1 / +2, 每场至多 7 / 14"),
//              佩佩 (the target gains with her triggers)
// Targets: the training env's model picks one per source (snap.links); the manual server takes the board geometry
// (front / behind / 8 neighbours).
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { econPath } from './version.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
export const KNOCKDOWNS = +(process.env.ECON_KNOCKDOWNS || 5);   // [ASSUMED] expected knockdowns of a ground operator per battle
const rd = (f, d = {}) => { try { return JSON.parse(fs.readFileSync(econPath(f), 'utf8')); } catch { return d; } };   // ECON_VERSION: econ/versions/<tag>/ for another version
const RATES = rd('rates.json'), USER = rd('rates_user.json'), SKILL = rd('rates_skillref.json');
export const bucket = (r) => (r <= 5 ? 0 : r <= 9 ? 1 : 2);
const num = (x, d = 0) => (Number.isFinite(+x) ? +x : d);

/** the in-battle traits of a chess, parsed once per data set */
const traitCache = new WeakMap();
export function traitsOf(gd, cid) {
  let m = traitCache.get(gd); if (!m) traitCache.set(gd, (m = new Map()));
  if (m.has(cid)) return m.get(cid);
  const rec = gd.chess(cid); const out = { gain: [], link: null, vivi: 0 };
  const bondIdByName = (name) => { for (const b of Object.values(gd.raw?.bonds || {})) if (b?.name === name) return b.bondId; return null; };
  for (const gid of rec?.garrisonIds || []) {
    const g = gd.garrison ? gd.garrison(gid) : null; if (!g) continue;
    const d = String(g.desc || ''), k = String(g.effectKey || ''), bb = g.bb || {};
    const named = [...d.matchAll(/【([^】]+)】/g)].map((x) => bondIdByName(x[1])).filter(Boolean);
    if (/SERVER_ADD_BOND_POSITION/.test(k)) out.link = { kind: 'prep', side: d.includes('身后') ? 'behind' : 'front' };
    else if (k === 'ADD_BOND' && d.includes('获得特质')) { const a = d.match(/\+(\d+)/), c = d.match(/至多叠加(\d+)/); out.link = { kind: 'grant', side: 'front', add: num(a?.[1], 1), cap: num(c?.[1], 7) }; }
    else if (k === 'ADD_BOND' && d.includes('额外')) { const a = d.match(/额外\+(\d+)/); out.link = { kind: 'amiya', side: 'front', add: num(a?.[1], 1) }; }
    else if (/bondstackmax/.test(k) && bb.max_factor) out.link = { kind: 'cap', side: d.includes('周围八格') ? 'around' : 'front', factor: num(bb.max_factor), bonds: named.length ? named : null };
    else if (/bondstackmax/.test(k) && bb.max_add) out.vivi = num(bb.max_add);
    else if (/sleepstun/.test(k) && d.includes('身后') && bb.bond_add_count) {
      out.link = { kind: 'pepe', side: 'behind', add: num(bb.bond_add_count, 1), cap: num(bb.max_add_count_per_battle, 9) };
      if (d.includes('自身及')) out.gain.push({ type: 'other', add: num(bb.bond_add_count, 1), cap: num(bb.max_add_count_per_battle, 9), bonds: named.length ? named : null });
    }
    if (d.includes('战斗中') && bb.bond_add_count != null && !/sleepstun/.test(k)) {
      const type = /useskill/.test(k) ? 'skill' : (/onstart/.test(k) && d.includes('部署时') && !d.includes('我方干员部署')) ? 'deploy' : 'other';
      out.gain.push({ type, add: num(bb.bond_add_count, 1), cap: bb.max_add_count_per_battle != null ? num(bb.max_add_count_per_battle) : null, bonds: named.length ? named : null });
    }
  }
  m.set(cid, out);
  return out;
}

/** base per-battle rates of a chess: corpus + manual edits (elite = 2× an edited normal), capped */
export function baseRates(gd, cid) {
  const rec = gd.chess(cid); if (!rec) return {};
  const baseId = rec.baseId || cid;
  let r;
  if (rec.isGolden && USER[baseId]) r = Object.fromEntries(Object.entries(USER[baseId]).map(([b, v]) => [b, v.map((x) => 2 * x)]));
  else r = { ...(RATES[cid] || {}), ...(USER[cid] || {}) };
  const tr = traitsOf(gd, cid);
  const capOf = (b) => { let c = 0, any = false; for (const g of tr.gain) if (g.cap != null && (!g.bonds || g.bonds.includes(b))) { c += g.cap; any = true; } return any ? c : null; };
  const out = {};
  for (const [b, v] of Object.entries(r)) { const c = capOf(b); out[b] = c == null ? v.slice() : v.map((x) => Math.min(c, x)); }
  return out;
}
export const skillActs = (cid) => num(SKILL[cid]?.in60s, 0);

/**
 * Layers each bond gains from one battle.
 * snap: { round, ops: [{ uid, id, tile, dir, bonds: [member bonds], elite }], active: Set, indom: { active, layers },
 *         links: Map(sourceUid → [targetUid…]) }
 * returns { total: { bond: layers }, perOp: Map(uid → { bond: layers }) }
 */
export function battleGains(gd, snap) {
  const k = bucket(snap.round);
  const p = snap.indom?.active ? Math.min(1, 0.18 + 0.004 * num(snap.indom.layers)) : 0;
  const deploys = 1 + KNOCKDOWNS * p;
  const byUid = new Map(snap.ops.map((o) => [o.uid, o]));
  const perOp = new Map();
  const potential = new Map();       // uid → { bond: uncapped estimate } for cap raisers
  const caps = new Map();            // uid → { bond: cap }
  // 1. own gains
  for (const o of snap.ops) {
    const tr = traitsOf(gd, o.id), base = baseRates(gd, o.id), g = {}, pot = {}, cp = {};
    for (const [b, v] of Object.entries(base)) if (snap.active.has(b)) { g[b] = v[k]; pot[b] = v[k] * 1.5; }
    for (const t of tr.gain) {
      const targets = (t.bonds || o.bonds).filter((b) => snap.active.has(b));
      for (const b of targets) {
        if (t.cap != null) cp[b] = (cp[b] || 0) + t.cap;
        if (t.type === 'deploy') { const v = t.add * deploys; g[b] = Math.min(t.cap ?? Infinity, v); pot[b] = v; }
        else if (t.type === 'skill' && skillActs(o.id) > 0) { const v = t.add * skillActs(o.id); g[b] = Math.min(t.cap ?? Infinity, v); pot[b] = v; }
      }
    }
    perOp.set(o.uid, g); potential.set(o.uid, pot); caps.set(o.uid, cp);
  }
  // 2. cap raisers
  const capMul = new Map(), capAdd = new Map();
  for (const o of snap.ops) {
    const tr = traitsOf(gd, o.id);
    if (tr.link?.kind === 'cap') for (const t of snap.links?.get(o.uid) || []) {
      if (!capMul.has(t)) capMul.set(t, {}); const m = capMul.get(t); const tgt = byUid.get(t); if (!tgt) continue;
      for (const b of tr.link.bonds || Object.keys(perOp.get(t) || {})) m[b] = Math.max(m[b] || 0, tr.link.factor);
    }
    if (tr.vivi) for (const t of snap.ops) if (t !== o && t.bonds.some((b) => o.bonds.includes(b))) capAdd.set(t.uid, Math.max(capAdd.get(t.uid) || 0, tr.vivi));
  }
  for (const o of snap.ops) {
    const g = perOp.get(o.uid), cp = caps.get(o.uid), pot = potential.get(o.uid), mul = capMul.get(o.uid) || {}, add = capAdd.get(o.uid) || 0;
    for (const b of Object.keys(g)) {
      const c = cp[b]; if (c == null || (!mul[b] && !add)) continue;
      if (g[b] >= 0.95 * c) g[b] = Math.min(c * (1 + (mul[b] || 0)) + add, pot[b] ?? g[b]);
    }
  }
  // 3. gifts
  for (const o of snap.ops) {
    const tr = traitsOf(gd, o.id); if (!tr.link) continue;
    for (const t of snap.links?.get(o.uid) || []) {
      const tgt = byUid.get(t); if (!tgt) continue;
      const g = perOp.get(t); const own = tgt.bonds.filter((b) => snap.active.has(b));
      if (tr.link.kind === 'amiya') {
        const tt = traitsOf(gd, tgt.id); const per = tt.gain[0]?.add || 1;
        for (const b of Object.keys(g)) g[b] += tr.link.add * g[b] / per;
      } else if (tr.link.kind === 'grant') {
        const v = Math.min(tr.link.cap, tr.link.add * skillActs(tgt.id)); for (const b of own) g[b] = (g[b] || 0) + v;
      } else if (tr.link.kind === 'pepe') {
        const mine = Math.max(0, ...Object.values(perOp.get(o.uid) || {})); for (const b of own) g[b] = (g[b] || 0) + Math.min(tr.link.cap, mine);
      }
    }
  }
  const total = {};
  for (const g of perOp.values()) for (const [b, v] of Object.entries(g)) if (v > 0) total[b] = (total[b] || 0) + v;
  return { total, perOp, deploys };
}
