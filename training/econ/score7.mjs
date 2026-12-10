// Lineup score for battle-free economy training (spec 2026-11-28; v7 2026-11-29 = v6 + per-operator buff
// breakdown `per[].src` for the manual panel; an operator also counts as a member of the bonds its 变形同构体 pair grants).
//
// damage: every fielded operator that deals damage contributes its buffed DPS against this match's leader.
//   * base curve: the operator alone in the sim vs the leader's DEF / RES at ATK ×1 … ×7 (cycle_dps2.json), its measured
//     ASPD response (+0 / +100 / +250) and weak-point variant;
//   * ATK (the rule): final ATK = base × (1 + 局外: bond + equipment ATK%, summed) × (1 + 局内: the operator's own
//     skill ATK%) — the 局外 part is not diluted. The per-operator table applies its multiplier on the final ATK, so the
//     bond ATK% read in the sim (where the remake sums bond and skill ATK%) is undiluted with the operator's calibrated
//     own ATK% (measure_cal.mjs: b = (ratio − 1) × (1 + X)) and summed with the equipment ATK%.
//   * bond zones: each operator's OWN measured formula (zones.json from measure_zones.mjs: every
//     bond that can buff it, tier 1 / 2, layers 0 … 300, read from the unit in the sim): ATK% (summed, 直接乘算), ASPD
//     (summed), DAMAGE (multiplied: what is left after ATK and ASPD, incl. hit-time multipliers and SP effects such as
//     迅捷 / 绝技), riders per ATK (附带 / 持续 / 真伤, added). Interpolated in layers, linear past 300.
//   * what one operator alone vs a dummy cannot show stays a formula: 萨尔贡 (stacks from every member's measured skill
//     rate), 谢拉格 (×1.25, vs cold / frozen ×(1.35 + 0.01 L), × the lineup's measured cold uptime; 6: ×1.1), 维多利亚
//     (needs items), 突袭 members' ATK (the raid redeploy never triggers on a dummy; 60 % uptime), 阿戈尔's ideal chain,
//     灵巧's aura on neighbours, 伊比利亚's dot once per target, 奥术 3's RES shred on every arts operator, 乌萨斯 temp
//     layers (the sim keeps them aside: they grow over time as the waves come, capped at 0.7 × enemies × 2 / 4).
//   normalised by NORM_DPS (the median ×1 DPS of damage dealers vs DEF 300 / RES 30 counts as 1.0).
// survival: tankiness, healing, revives / redeploys / summons through saturating curves, capped below the damage score;
//   late rounds with poor survival or no healer are penalised.
// Simplifications kept: 阿戈尔 ideal devour chain, 莱塔尼亚 summons as survival, 远见 / 奇迹 / 投资人 unscored.
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { econPath } from './version.mjs';   // ECON_VERSION: another version's tables under econ/versions/<tag>/

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const { placeClass } = await import(pathToFileURL(`${REPO}/server/match/board.js`).href);
const { rotateOffset } = await import(pathToFileURL(`${REPO}/server/sim/dir.js`).href);
const { grantedBondsByMorph } = await import(pathToFileURL(`${REPO}/shared/plugins/rules.js`).href);   // 变形同构体 + another item → an extra bond

const TAB = JSON.parse(fs.readFileSync(econPath('cycle_dps2.json'), 'utf8'));
const MULTS = TAB.mults;
const PAIRS = TAB.pairs.map((k) => { const [d, r] = k.split('/').map(Number); return { k, d, r }; });
const NORM_DPS = (() => { const a = Object.entries(TAB.ops).filter(([k]) => !k.startsWith('diy:')).map(([, o]) => o.t?.['300/30']?.[0]).filter((x) => x > 0).sort((x, y) => x - y); return a[a.length >> 1]; })();
/** table key of a fielded piece: its chess id, or diy:<tier>:<charId>:<elite> for a 自选 slot (the pick the slot holds) */
const tabKey = (ps, gd, id, rec) => {
  if (!id.includes('_diy')) return id;
  const charId = ps.diyPickOf?.(id)?.charId || rec?.charId;
  return `diy:${rec?.tier}:${charId}:${gd.isGolden(id) ? 1 : 0}`;
};
const S_W = +(process.env.ECON_SURV_W || 2.5);   // survival weight (damage units)
const BATTLE_S = 90;            // battle window for ramp buffs (萨尔贡, 炎国短刀, 动能加速器), = the zone measurement window
const CORE = new Set(['yanShip', 'sargonShip', 'victoriaShip', 'kjeragShip', 'egirShip', 'siracusaShip', 'kazimierzShip', 'ursusShip', 'iberiaShip', 'lethaniaShip']);

const sat = (x, k) => 1 - Math.exp(-Math.max(0, x) / k);
const resF = (r) => Math.max(0.05, 1 - r / 100);

const nearestPair = (d, r) => { let best = PAIRS[0], bd = Infinity; for (const p of PAIRS) { const x = Math.abs(p.d - d) + 10 * Math.abs(p.r - r); if (x < bd) { bd = x; best = p; } } return best; };
const pairOf = (gd, bossId) => {
  const b = bossId && gd.boss ? gd.boss(bossId) : null; const e = b && gd.enemy ? gd.enemy(b.enemyKey) : null; const st = e?.stats;
  if (!st) return { key: '300/30', def: 300, res: 30, penKey: '300/30' };
  const base = nearestPair(st.def, st.res), pen = nearestPair(0.7 * st.def, 0.7 * st.res);
  return { key: base.k, def: st.def, res: st.res, penKey: pen.k };
};
/** measured DPS of `id` vs pair `k` at ATK multiplier m: piecewise linear in m, linear extrapolation past ×7 */
function dpsAt(id, k, m, table = 't') {
  const row = TAB.ops[id]?.[table]?.[k]; if (!row) return 0;
  if (m <= MULTS[0]) return Math.max(0, row[0] * m);
  for (let i = 1; i < MULTS.length; i++) if (m <= MULTS[i]) { const f = (m - MULTS[i - 1]) / (MULTS[i] - MULTS[i - 1]); return row[i - 1] + f * (row[i] - row[i - 1]); }
  const n = MULTS.length - 1, slope = (row[n] - row[n - 1]) / (MULTS[n] - MULTS[n - 1]);
  return row[n] + slope * (m - MULTS[n]);
}
/** measured attack-speed response of an operator (ATK ×2 vs 300/30 at ASPD +0 / +100 / +250): value at `aspd` relative to
 *  +0 (`dps`) or absolute (`aps`), piecewise linear, linear past the ends; operators without a curve scale linearly */
function aspdCurve(op, aspd, field) {
  const c = op?.aspd; const L = c?.levels; const v = c?.[field];
  if (!L || !v || !(v[0] > 0)) return field === 'dps' ? Math.max(0.2, (100 + aspd) / 100) : null;
  const y = (i) => (field === 'dps' ? v[i] / v[0] : v[i]);
  let out;
  if (aspd <= L[1]) out = y(0) + (y(1) - y(0)) * (aspd - L[0]) / (L[1] - L[0]);
  else out = y(1) + (y(2) - y(1)) * (aspd - L[1]) / (L[2] - L[1]);
  return Math.max(field === 'dps' ? 0.2 : 0, out);
}

// ---------------- per-operator bond zones (zones.json)
const ZJ = JSON.parse(fs.readFileSync(econPath('zones.json'), 'utf8'));
const ZL = ZJ.layers;
const ZF = {};                                   // ZF[key][bond][tier] = [{ L, atk, aspd, amp, pen, rider: { arts, true, iberia } }]
const shredAt = (L) => Math.min(100, 30 + 0.05 * L);
for (const [tk, op] of Object.entries(ZJ.ops)) {
  if (op.err || !(op.base?.main > 0)) continue;
  const t1 = dpsAt(tk, '300/30', 1), opT = TAB.ops[tk];
  for (const [b, tiers] of Object.entries(op.bonds)) for (const [ti, rows] of Object.entries(tiers)) {
    (ZF[tk] ??= {})[b] ??= {};
    ZF[tk][b][ti] = rows.map((r) => {
      const pred = (t1 > 0 ? dpsAt(tk, '300/30', r.atk) / t1 : r.atk) * aspdCurve(opT, r.aspd, 'dps');
      let amp = pred > 0 ? r.main / pred : 1;
      amp = Math.min(10, Math.max(0.3, amp));
      if (b === 'preciShip') amp = 1;                                  // 3 精准's DEF / RES ignore comes from the pen tables
      const rider = { arts: 0, true: 0, iberia: 0 };
      for (const [k, v] of Object.entries(r.rider || {})) {
        const [type, tag] = k.split('|');
        const resAtMeasure = b === 'arcaneShip' && +ti >= 2 ? resF(Math.max(0, 30 - shredAt(r.L))) : resF(30);
        if (tag === 'bond:iberia') rider.iberia += v / resF(30); else if (type === 'arts') rider.arts += v / resAtMeasure; else rider.true += v;
      }
      return { L: r.L, atk: r.atk, atkRaw: (r.atk - 1) * (1 + (op.base.selfPct || 0)), aspd: r.aspd, amp, pen: r.pen || 0, rider };
    });
  }
}
// generic curve of a bond (median over its measured members) for an operator without its own (调和 picks, unmeasured)
const ZG = {};
for (const ops of Object.values(ZF)) for (const [b, tiers] of Object.entries(ops)) for (const [ti, rows] of Object.entries(tiers)) {
  const g = ((ZG[b] ??= {})[ti] ??= ZL.map((L) => ({ L, atk: [], raw: [], aspd: [], amp: [], pen: [], arts: [], tr: [], ib: [] })));
  rows.forEach((r, i) => { g[i].atk.push(r.atk); g[i].raw.push(r.atkRaw); g[i].aspd.push(r.aspd); g[i].amp.push(r.amp); g[i].pen.push(r.pen); g[i].arts.push(r.rider.arts); g[i].tr.push(r.rider.true); g[i].ib.push(r.rider.iberia); });
}
const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };
for (const tiers of Object.values(ZG)) for (const ti of Object.keys(tiers)) tiers[ti] = tiers[ti].map((g) => ({ L: g.L, atk: med(g.atk), atkRaw: med(g.raw), aspd: med(g.aspd), amp: med(g.amp), pen: med(g.pen), rider: { arts: med(g.arts), true: med(g.tr), iberia: med(g.ib) } }));
/** zone of bond b at tier / layers L from rows (piecewise linear in L, linear past the last point) */
function zoneRows(rows, L) {
  if (!rows) return null;
  let i = 1; while (i < rows.length - 1 && L > rows[i].L) i++;
  const a = rows[i - 1], b = rows[i], f = (L - a.L) / Math.max(1e-9, b.L - a.L);
  const lerp = (x, y) => x + (y - x) * f;
  return { atk: Math.max(0, lerp(a.atk, b.atk)), atkRaw: lerp(a.atkRaw, b.atkRaw), aspd: lerp(a.aspd, b.aspd), amp: Math.max(0.3, lerp(a.amp, b.amp)), pen: Math.max(a.pen, b.pen),
    rider: { arts: Math.max(0, lerp(a.rider.arts, b.rider.arts)), true: Math.max(0, lerp(a.rider.true, b.rider.true)), iberia: Math.max(0, lerp(a.rider.iberia, b.rider.iberia)) } };
}
function zoneOf(tk, b, tier, L, generic) {
  const t = String(Math.max(1, tier));
  const own = ZF[tk]?.[b]; const src = own || (generic ? ZG[b] : null);
  if (!src) return null;
  return zoneRows(src[t] || src['1'], L);
}
/** average 萨尔贡 stacks over the battle window: rate r activations / s, each stack lasts T s, cap 25 */
function sargonStacks(r, T) {
  let s = 0; const n = 120;
  for (let i = 0; i < n; i++) { const t = (i + 0.5) * BATTLE_S / n; s += Math.min(25, r * Math.min(t, T)); }
  return s / n;
}

export function scoreLineup(gd, ps, { round = 14, enemies = 0, baseWeight = true, bossId = null, breakdown = true } = {}) {
  // breakdown: false skips the manual panel's per-operator buff list (per[].src stays []); the scores are unchanged
  const BP = pairOf(gd, bossId);
  const B = ps.bonds || {};
  const act = (b) => !!(B[b] && B[b].active);
  const tier = (b) => (B[b] && B[b].tier) || 0;
  const L = (b) => (B[b] && B[b].layers) || 0;
  const nActive = Object.values(B).filter((v) => v && v.active).length;
  const board = [];
  for (const [k, p] of ps.board) {
    if (!p || p.kind !== 'chess') continue;
    const rec = gd.chess(p.id); if (!rec) continue;
    const [r, c] = k.split(',').map(Number);
    const st = rec.stats || {};
    const pos = placeClass(ps, rec);
    const items = (p.items || []).map((x) => gd.item(x.id)).filter(Boolean);
    const tk = tabKey(ps, gd, p.id, rec);
    const m = TAB.ops[tk] || {};
    board.push({ p, rec, tk, r, c, dir: p.dir || 'RIGHT', key: k, atk: st.atk || 0, hp: st.maxHp || 0, def: st.def || 0, bat: st.bat || 1.2,
      aps: m.aps || 1 / (st.bat || 1.2), sps: m.sps || 0, reach: Math.max(0, ...(rec.rangeGrid || [[0, 0]]).map(([a, b]) => Math.hypot(a, b))),
      elite: !!gd.isGolden(p.id), healer: rec.profession === 'MEDIC' || rec.dmgType === 'heal', ranged: String(rec.position || '').toUpperCase() === 'RANGED' || pos === 'ranged',
      melee: String(rec.position || '').toUpperCase() === 'MELEE', bonds: new Set([...(rec.bonds || []), ...grantedBondsByMorph(p.items || [], (id) => gd.item(id))]), items,
      zAtk: ZJ.ops[tk]?.base?.atk || st.atk || 0, cold: ZJ.ops[tk]?.base?.cold || 0, atkZ: 0, rA: 0, rT: 0, rI: 0,
      atkPct: 0, atkFlat: 0, atkX: 1, aspd: 0, amp: 1, xMagic: 0, xTrue: 0, pen: 0, weak: false, spBoost: 0,
      hpPct: 0, defPct: 0, dmgRed: 0, extraDps: 0 });
  }
  // ---- per-operator buff breakdown (the manual panel): every bond section and every item, its change to each operator
  const BNAME = {"yanShip": "炎", "sargonShip": "萨尔贡", "victoriaShip": "维多利亚", "kjeragShip": "谢拉格", "egirShip": "阿戈尔", "siracusaShip": "叙拉古", "kazimierzShip": "卡西米尔", "ursusShip": "乌萨斯", "iberiaShip": "伊比利亚", "lethaniaShip": "莱塔尼亚", "preciShip": "精准", "swiftShip": "迅捷", "skillfulShip": "灵巧", "steadShip": "坚守", "deputShip": "助力", "raidShip": "突袭", "indomShip": "不屈", "emptyShip": "协防", "soloShip": "独行", "suntShip": "绝技", "docShip": "聚合", "arcaneShip": "奥术"};
  const snapO = (o) => !breakdown ? null : [o.atkZ + o.atkPct, o.atkFlat, o.atkX, o.aspd, o.amp, o.rA + o.rT + o.xMagic + o.xTrue, o.rI, o.pen, o.hpPct, o.defPct, o.dmgRed];
  const snapAll = () => (breakdown ? new Map(board.map((o) => [o, snapO(o)])) : null);
  const diffO = (o, k, b) => {
    if (!breakdown) return;
    const a = snapO(o), r = (x) => +x.toFixed(3);
    const d = { k, atk: r(a[0] - b[0]), flat: r(a[1] - b[1]), atkX: r(b[2] ? a[2] / b[2] : 1), aspd: r(a[3] - b[3]), amp: r(b[4] ? a[4] / b[4] : 1), rider: r(a[5] - b[5]), dot: r(a[6] - b[6]), pen: r(a[7] - b[7]), hp: r(a[8] - b[8]), def: r(a[9] - b[9]), red: r(a[10] - b[10]) };
    if (d.atk || d.flat || d.atkX !== 1 || d.aspd || d.amp !== 1 || d.rider || d.dot || d.pen || d.hp || d.def || d.red) (o.src ??= []).push(d);
  };
  const diffAll = (k, m) => { if (m) for (const [o, b] of m) diffO(o, k, b); };
  // 调和: its operators enjoy every active core bond
  const _s154 = snapAll();
  if (act('maniShip')) for (const o of board) if (o.bonds.has('maniShip')) for (const b of CORE) if (act(b)) o.bonds.add(b);
  diffAll('maniShip', _s154);
  const at = new Map(board.map((o) => [o.key, o]));
  const members = (b) => board.filter((o) => o.bonds.has(b));


  // ---------------- equipment (before the bonds: 炎国短刀 / 浓茶 change skill rates the 萨尔贡 stacks read)
  let heal = 0, itemRevives = 0;
  const sideTiles = (o) => (o.dir === 'LEFT' || o.dir === 'RIGHT' ? [[o.r - 1, o.c], [o.r + 1, o.c]] : [[o.r, o.c - 1], [o.r, o.c + 1]]);
  for (const o of board) for (const it of o.items) {
    const _si = snapO(o);
    const eff = (gd.item(it.baseId || it.id) || it).effectId || it.effectId;
    const bb = Object.assign({}, ...(it.buffs || []).map((b) => b.bb || {}));
    const n = (k, d = 0) => (Number.isFinite(+bb[k]) ? +bb[k] : d);
    switch (eff) {
      case 'eff_acarm041': case 'eff_acarm045': case 'eff_acarm043': case 'eff_acarm125': case 'eff_acarm117': o.atkPct += n('atk'); break;   // 重锤 / 溶剂 / 天马之枪
      case 'eff_acarm044': case 'eff_acarm153': o.atkPct += n('atk'); o.aspd += n('attack_speed'); break;                                       // 加速重锤 / 汲取者之心
      case 'eff_acarm046': o.atkPct += n('atk'); o.aspd += n('attack_speed'); break;                                                             // 阿戈尔重刃
      case 'eff_acarm140': case 'eff_acarm042': o.atkPct += n('atk'); if (eff === 'eff_acarm042' && o.rec.dmgType === 'arts') o.amp *= 1 + 0.5 * n('damage_scale'); break; // 电流 / 灼燃重锤 ([ASSUMED] burn ½ counted)
      case 'eff_acarm067': o.atkPct += n('atk'); o.weak = true; break;                                                                           // 双模机械臂: 弱点伤害
      case 'eff_acarm155': o.atkPct += 0.4; o.aspd += n('attack_speed'); break;                                                                  // 终极重锤 [ASSUMED] 2 hammer effects
      case 'eff_acarm138': o.atkPct += n('atk_cell'); break;                                                                                     // 乌萨斯呼吸器 (1 stack)
      case 'eff_acarm141': o.atkPct += n('atk') * Math.min(n('max_layer', 8), nActive); o.hpPct += n('hp') * Math.min(n('max_layer', 8), nActive); break; // 佣兵名牌
      case 'eff_acarm040': o.atkPct += n('atk') * Math.min(n('atk_buff_cnt', 10), o.sps * BATTLE_S / 2); break;                                 // 炎国短刀: stacks per skill, ramp averaged
      case 'eff_acarm063': if (o.reach >= 3 - 1e-6) o.amp *= n('damage_scale', 1); break;                                                        // 狙击镜 ×1.3 / ×1.5, its own zone, each scope separately; only an operator whose range reaches 3 tiles [ASSUMED] the leader stands ≥ 3 tiles away
      case 'eff_acarm119': { const sc = n('damage_scale', 1) - 1, win = n('interval', 15), dec = -n('damage_scale_minus', -0.04), step = n('ex_interval', 0.5); o.amp *= 1 + (sc * win + (dec > 0 ? sc * sc / dec * step / 2 : 0)) / BATTLE_S; break; } // 竞技旗 time-averaged
      case 'eff_acarm144': o.amp *= 1 + 0.15 * (n('damage_scale', 1) - 1); break;                                                                // 警棍 [ASSUMED] 15 % of hits on stunned / frozen
      case 'eff_acarm150': o.atkX *= 1 + n('prob') * (n('atk_scale', 1) - 1); break;                                                             // 动能单手弩: 30 % × ATK ×1.3
      case 'eff_acarm149': o.aspd += n('attack_speed') * Math.min(n('layer_max', 60), o.aps * BATTLE_S / 2); break;                              // 动能加速器: +2 per attack, ramp averaged
      case 'eff_acarm132': o.aspd += n('attack_speed') * n('atk_speed_layer_max', 20) * (o.ranged ? 0.75 : 0.25); break;                        // 涡轮手套 [ASSUMED] lost when hit
      case 'eff_acarm121': o.aspd += 15; for (const [r, c] of sideTiles(o)) { const x = at.get(`${r},${c}`); if (x) x.aspd += n('attack_speed', 10); } break; // 叙拉古正装
      case 'eff_acarm133': o.xMagic += n('atk_scale'); break;                                                                                   // 骨刺刀
      case 'eff_acarm050': o.spBoost += n('sp_recovery_per_sec'); break;                                                                        // 萨尔贡浓茶
      case 'eff_acarm137': o.spBoost += 0.25 * 0.5; break;                                                                                       // 可靠怀表 [ASSUMED] net
      case 'eff_acarm051': o.amp *= 1.04; break;                                                                                                 // 迅捷作战粮 [ASSUMED]
      case 'eff_acarm152': o.healScale = n('heal_scale'); break;                                                                                // 汲取者之喙
      case 'eff_acarm047': o.defPct += n('def'); break;
      case 'eff_acarm127': case 'eff_acarm056': case 'eff_acarm054': case 'eff_acarm118': o.hpPct += n('max_hp'); break;
      case 'eff_acarm049': o.hpPct += n('init_max_hp') + 0.5 * n('ex_max_hp'); break;
      case 'eff_acarm147': o.hpPct += n('hp_cell'); o.defPct += n('def_cell'); break;
      case 'eff_acarm126': heal += n('value'); break;                                                                                            // 活血饮料
      case 'eff_acarm068': itemRevives += 1; break;                                                                                              // M3茧甲
      case 'eff_acarm062': o.coldItem = Math.max(o.coldItem || 0, n('prob', 0.12)); break;                                                     // 谢拉格不融冰: cold on hit
      default: break;
    }
    diffO(o, '装备 ' + (it.name || it.id), _si);
  }
  for (const o of board) if (o.spBoost) o.sps *= 1 + o.spBoost;        // [ASSUMED] SP recovery 1 / s base


  // ---------------- bonds: each operator's measured zones; formulas where a lone operator vs a dummy shows nothing
  const applyZ = (o, z) => { if (!z) return; o.atkZ += z.atkRaw; o.aspd += z.aspd; o.amp *= z.amp; o.pen = Math.max(o.pen, z.pen); o.rA += z.rider.arts; o.rT += z.rider.true; o.rI = Math.max(o.rI, z.rider.iberia); };
  for (const b of ['yanShip', 'siracusaShip', 'lethaniaShip', 'iberiaShip', 'preciShip', 'swiftShip', 'suntShip', 'raidShip', 'docShip']) {
    if (!act(b)) continue;
    for (const o of board) {
      if (b === 'suntShip' && !o.elite) continue;
      { const _b = snapO(o); applyZ(o, zoneOf(o.tk, b, tier(b), L(b), o.bonds.has(b))); diffO(o, BNAME[b] || b, _b); }          // own curve (member or the all-operator part), else the generic member curve
    }
  }
  // 卡西米尔: ATK +20 % per operator deployment (至多 50 % + 1 % × L) — the whole board deploys at the start (a lone operator
  // vs a dummy only ever sees its own deployment); the 6-member true damage and the rest from the operator's curve
  const _s211 = snapAll();
  if (act('kazimierzShip')) {
    const kz = Math.min(0.5 + 0.01 * L('kazimierzShip'), 0.2 * board.length);
    for (const o of members('kazimierzShip')) { const z = zoneOf(o.tk, 'kazimierzShip', tier('kazimierzShip'), L('kazimierzShip'), true); applyZ(o, z ? { ...z, atkRaw: kz } : { atkRaw: kz, aspd: 0, amp: 1, pen: 0, rider: { arts: 0, true: 0, iberia: 0 } }); }
  }
  diffAll('卡西米尔', _s211);
  // 奥术: riders from the operator's curve; its own DAMAGE part from tier 1 (the tier-2 RES shred is applied to every arts operator below)
  const _s216 = snapAll();
  if (act('arcaneShip')) for (const o of board) {
    const z = zoneOf(o.tk, 'arcaneShip', tier('arcaneShip'), L('arcaneShip'), o.bonds.has('arcaneShip')); if (!z) continue;
    const z1 = zoneOf(o.tk, 'arcaneShip', 1, L('arcaneShip'), o.bonds.has('arcaneShip'));
    applyZ(o, { ...z, amp: z1 ? z1.amp : 1 });
  }
  diffAll('奥术', _s216);
  const shred = act('arcaneShip') && tier('arcaneShip') >= 2 ? shredAt(L('arcaneShip')) : 0;
  // 乌萨斯: the measured curve at layers + the temp layers of this battle (they grow as the waves come, capped)
  let ursusTemp = 0;
  const _s224 = snapAll();
  if (act('ursusShip')) {
    const cap = 0.7 * enemies * (tier('ursusShip') >= 2 ? 4 : 2);
    ursusTemp = cap * (1 - 60 / (2 * BATTLE_S));                          // [ASSUMED] kills spread evenly over the first 60 s, averaged over the 90 s window
    const le = L('ursusShip') + ursusTemp;
    for (const o of members('ursusShip')) {
      applyZ(o, zoneOf(o.tk, 'ursusShip', tier('ursusShip'), le, true));
      o.hpPct += 0.1 + 0.003 * le;
      if (tier('ursusShip') >= 2) o.dmgRed += Math.min(0.5, 0.15 + 0.0005 * le);
    }
  }
  diffAll('乌萨斯', _s224);
  // 独行: only with exactly one member on the field
  const _s235 = snapAll();
  // 独行: active with exactly one distinct member (copies of one operator count once); every copy gets it
  if (act('soloShip')) { const ms = members('soloShip'); if (new Set(ms.map((o) => gd.baseIdOf(o.p.id))).size === 1) { for (const o of ms) { applyZ(o, zoneOf(o.tk, 'soloShip', 1, L('soloShip'), true)); o.hpPct += 0.6; } } }
  diffAll('独行', _s235);
  // 萨尔贡: every member's skill start gives all members an independent +12 ASPD stack (≤ 25, 5 + 0.22 L s)
  const _s237 = snapAll();
  if (act('sargonShip')) {
    const ms = members('sargonShip');
    const rate = ms.reduce((s, o) => s + o.sps, 0), T = 5 + 0.22 * L('sargonShip');
    const stacks = sargonStacks(rate, T);
    for (const o of ms) o.aspd += 12 * stacks;
  }
  diffAll('萨尔贡', _s237);
  // 谢拉格: ×1.25, vs cold / frozen ×(1.35 + 0.01 L); cold uptime of the leader from every operator's measured cold share
  const _s244 = snapAll();
  if (act('kjeragShip')) {
    let free = 1;
    for (const o of board) { const c = Math.max(o.cold, o.coldItem ? 1 - Math.exp(-o.coldItem * o.aps * 1.5) : 0); free *= 1 - Math.min(1, c); }
    const U = 1 - free, hi = 1.35 + 0.01 * L('kjeragShip');
    for (const o of members('kjeragShip')) o.amp *= (1.25 + (Math.max(1.25, hi) - 1.25) * U) * (tier('kjeragShip') >= 2 ? 1.1 : 1);   // 6: 雪山巨人 ×1.1
  }
  diffAll('谢拉格', _s244);
  const _s250 = snapAll();
  if (act('victoriaShip')) for (const o of members('victoriaShip')) {
    if (o.items.length) o.amp *= 1.25 + 0.008 * L('victoriaShip');
    if (tier('victoriaShip') >= 2 && o.items.length) o.atkPct += o.items.reduce((s, it) => s + (it.isGolden ? 0.8 : 0.4), 0);   // +40 % per item, advanced +80 %
  }
  diffAll('维多利亚', _s250);
  const _s254 = snapAll();
  if (act('raidShip')) for (const o of members('raidShip')) { o.atkPct += 0.6 * (0.25 + 0.01 * L('raidShip')); o.hpPct += 0.6 * (0.25 + 0.01 * L('raidShip')); }  // [ASSUMED] 60 % raid uptime
  diffAll('突袭', _s254);
  let summons = 0;
  const _s256 = snapAll();
  if (act('lethaniaShip')) summons += tier('lethaniaShip') >= 2 ? 20 : 10;
  diffAll('莱塔尼亚', _s256);
  let egirRevives = 0;
  const devoured = new Set();
  const _s259 = snapAll();
  if (act('egirShip')) {
    const ms = members('egirShip');
    for (const o of ms) o.hpPct += 0.35 + 0.01 * L('egirShip');
    if (ms.length >= 2) {
      const dmgOf = (o) => (o.healer ? 0 : TAB.ops[o.tk]?.t?.[BP.key]?.[0] || 0);
      const a = [...ms].sort((x, y) => dmgOf(y) - dmgOf(x))[0];
      const chain = ms.filter((o) => o !== a).sort((x, y) => y.hp * (1 + y.hpPct) - x.hp * (1 + x.hpPct)).slice(0, 4);
      a.atkFlat += chain.reduce((s, o) => s + o.atk, 0);
      for (const o of chain) if (o.hp * (1 + o.hpPct) <= 5000) devoured.add(o);
    }
    if (tier('egirShip') >= 2) egirRevives = 3;
  }
  diffAll('阿戈尔', _s259);
  const _s271 = snapAll();
  if (act('skillfulShip')) {
    const l = L('skillfulShip'), v = 10 + l, wide = l >= 40;
    const got = new Map();
    for (const s of members('skillfulShip')) {
      got.set(s, v);
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
        if (!dr && !dc) continue; if (!wide && dr && dc) continue;
        const o = at.get(`${s.r + dr},${s.c + dc}`); if (o) got.set(o, v);
      }
    }
    for (const [o, x] of got) o.aspd += x;
  }
  diffAll('灵巧', _s271);
  const _s283 = snapAll();
  if (act('emptyShip')) for (const o of board) { o.dmgRed += 0.2; if (o.bonds.has('emptyShip')) o.amp *= o.elite ? 1.4 : 1.2; }
  diffAll('协防', _s283);
  const _s284 = snapAll();
  if (act('steadShip')) for (const o of board) o.hpPct += 0.25 + 0.012 * L('steadShip');
  diffAll('坚守', _s284);
  const _s285 = snapAll();
  if (act('deputShip')) for (const o of board) o.defPct += 0.15 + 0.012 * L('deputShip');
  if (act('docShip')) for (const s of members('docShip')) {
    const keys = new Set((s.rec.rangeGrid || [[0, 0]]).map(([dr, dc]) => { const [a, b] = rotateOffset(dr, dc, s.dir); return `${s.r + a},${s.c + b}`; }));
    const inRange = board.filter((o) => keys.has(o.key));
    heal += (0.16 + 0.0012 * L('docShip')) * s.atk * inRange.length;
    if (tier('docShip') >= 2) for (const o of inRange) o.dmgRed += 0.15 + 0.0008 * L('docShip');
  }
  diffAll('助力', _s285);

  // ---------------- damage score
  let dmg = 0;
  const per = [];
  for (const o of board) {
    const mA = (1 + o.atkFlat / Math.max(1, o.atk)) * Math.max(0, 1 + o.atkZ + o.atkPct) * o.atkX;
    const k = o.pen > 0 ? BP.penKey : BP.key;
    const Rp = Math.max(0, BP.res - shred) * (1 - o.pen);
    const Rk = PAIRS.find((p) => p.k === k)?.r ?? BP.res;
    let main = dpsAt(o.tk, k, mA);
    if (shred > 0 && o.rec.dmgType === 'arts') main *= resF(Rp) / resF(Rk);
    if (o.weak && TAB.ops[o.tk]?.weak?.[BP.key]) main = Math.max(main, dpsAt(o.tk, BP.key, mA, 'weak'));
    const op = TAB.ops[o.tk];
    const aspdF = aspdCurve(op, o.aspd, 'dps');
    const apsNow = aspdCurve(op, o.aspd, 'aps') ?? o.aps * aspdF, aps0 = aspdCurve(op, 0, 'aps') ?? o.aps;
    const atkAbs = o.zAtk * mA;
    const riders = (aps0 > 0 ? apsNow / aps0 : aspdF) * atkAbs * (o.rA * resF(Rp) + o.rT) + apsNow * atkAbs * (o.xMagic * resF(Rp) + o.xTrue);
    const counts = !o.healer && !devoured.has(o) && (o.rec.dmgType || main > 0);
    const dps = counts ? (main * aspdF + riders) * o.amp : 0;
    o.dps = dps; o.atkAbs = atkAbs; o.Rp = Rp;
    const base = TAB.ops[o.tk]?.t?.[BP.key]?.[0] || 0;
    const d = baseWeight ? dps / NORM_DPS : (base > 0 ? dps / base : 0);
    dmg += d;
    per.push({ id: o.p.id, name: o.rec.name, tile: o.key, dir: o.dir, elite: o.elite, type: o.rec.dmgType, cyc: +base.toFixed(1), mult: +(base > 0 ? dps / base : 0).toFixed(2), dmg: +d.toFixed(3),
      atkMul: +mA.toFixed(2), aspd: Math.round(o.aspd), amp: +o.amp.toFixed(2), extra: +(o.rA + o.rT + o.xMagic + o.xTrue).toFixed(2), pen: o.pen, hpMul: +(1 + o.hpPct).toFixed(2), items: o.items.length, dps: Math.round(dps), src: o.src || [] });
  }
  // 伊比利亚: one dot on the leader (whoever hits refreshes it): the strongest member's measured dot
  const ib = board.filter((o) => o.rI > 0 && !o.healer && !devoured.has(o) && act('iberiaShip'));
  if (ib.length) {
    const val = (o) => o.rI * o.atkAbs * resF(o.Rp) * o.amp;
    const top = ib.reduce((a, b) => (val(b) > val(a) ? b : a));
    const dotDps = val(top);
    dmg += dotDps / NORM_DPS;
    const row = per.find((x) => x.tile === top.key); if (row) { row.dmg = +(row.dmg + dotDps / NORM_DPS).toFixed(3); row.extra = +(row.extra + top.rI).toFixed(2); }
  }
  for (const o of board) if (o.healScale && o.dps) heal += o.healScale * o.dps;

  // ---------------- survival
  const tank = board.reduce((s, o) => s + o.hp * (1 + o.hpPct) * (1 + 0.5 * o.defPct) * (1 + 0.004 * o.def) / Math.max(0.2, 1 - Math.min(0.6, o.dmgRed)), 0);
  const healers = board.filter((o) => o.healer);
  heal += healers.reduce((s, o) => s + (o.atk / o.bat) * Math.max(0, 1 + o.atkPct), 0);
  const redeploy = act('indomShip') ? Math.min(1, 0.18 + 0.004 * L('indomShip')) * board.filter((o) => o.melee).length : 0;
  const share = act('steadShip') && tier('steadShip') >= 2 ? 1 : 0;
  const revives = egirRevives + itemRevives;
  const sRaw = { tank, heal, redeploy, summons, revives, share };
  const need = 0.6 + 0.12 * round;          // [ASSUMED] the survival a round needs grows with the round
  let surv = S_W * (2.0 * sat(tank / 20000, need) + 1.5 * sat(heal / 300, 1.0) + 0.6 * sat(redeploy, 2) + 0.6 * sat(summons, 10) + 0.4 * sat(revives, 2) + 0.3 * share);
  surv = Math.min(surv, 0.5 * dmg + 1);
  let pen = 0;
  if (round >= 8) {
    if (!healers.length && heal < 100) pen += S_W * (0.4 + 0.1 * (round - 8));   // no healer late
    if (tank / 20000 < 0.35 * need) pen += S_W * (0.3 + 0.05 * (round - 8));      // paper-thin late board
  }
  return { total: dmg + surv - pen, dmg, surv, pen, ursusTemp, sRaw, per, boss: BP };
}
