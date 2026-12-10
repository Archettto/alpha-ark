// Lineup score for battle-free economy training (spec 2026-11-28; v3 2026-11-29).
//
// damage: every fielded operator that deals damage (healers excluded) contributes its buffed DPS against this match's
//   leader, read from the sim-measured table cycle_dps2.json (measure_dps2.mjs: the operator alone vs one immovable dummy
//   with the leader's DEF / RES, at ATK ×1 … ×7 — skills, talents, traits, the 5 % DEF floor all included), in four zones:
//     ATK      (base + flat) × (1 + Σ ATK%) × Π "提升至" multipliers. ATK% from bonds / items / 特质 are 直接乘算 =
//              SUMMED, exactly as the sim does it (constants.js DIRECT_BONUS_STACKING 'add'; v2 multiplied them).
//              The table is looked up at that ATK multiplier.
//     ASPD     × the operator's measured response to + Σ aspd (sim, ASPD +0 / +100 / +250; ≈ (100 + aspd) / 100 for most,
//              far less for 水灯心 whose weapon has to fly back)
//     DAMAGE   × Π 增伤 (dmgDealtMul sources multiply in the sim)
//     EXTRA    + riders per attack (measured attacks / s × ATK × scale: 奥术, 骨刺刀, 乌萨斯 6 magic; 炎 6, 卡西米尔 6
//              true), + 伊比利亚's dot (one per target, full 10 stacks)
//   normalised by NORM_DPS (the median ×1 DPS of damage dealers vs DEF 300 / RES 30 counts as 1.0).
// survival: tankiness (HP × HP%, DEF%, damage reduction), healing, revives / redeploys / summons, each through a
//   saturating curve, capped below the damage score; late rounds with poor survival or no healer are penalised.
// Fixed simplifications: 卡西米尔 ATK at 70 % of its cap; 乌萨斯 temp layers = 70 % of the round's enemies × 2
// (×4 at 6 members); 伊比利亚 dot at full 10 stacks; 莱塔尼亚 summons as survival; 阿戈尔 ideal devour chain a←b←c←d←e
// (b..e by HP descending, a = the strongest damage dealer): a's base ATK becomes the chain's sum, b..e keep their own
// damage only when their HP > 5000; 远见 / 奇迹 / 投资人: no score. 6-member effects as confirmed (2026-11-29):
// 炎 element riders as true damage, 维多利亚 per-item ATK, 谢拉格 ×1.1, 卡西米尔 true damage, 乌萨斯 magic + survival.
// 萨尔贡 (v3): the sim gives every member an independent +12 ASPD stack (≤ 25, lasting 5 + 0.22 L s) per member skill
// activation, so the stacks = activations inside the window, from the members' measured skill rates, averaged over a
// 60 s battle (v2 used 80 % of the cap, which the measured skill rates never come near).
// Every other approximation is marked [ASSUMED].
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { econPath } from './version.mjs';   // ECON_VERSION: another version's tables under econ/versions/<tag>/

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const { placeClass } = await import(pathToFileURL(`${REPO}/server/match/board.js`).href);
const { rotateOffset } = await import(pathToFileURL(`${REPO}/server/sim/dir.js`).href);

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
const BATTLE_S = 60;            // [ASSUMED] battle window for uptime / ramp buffs (叙拉古, 萨尔贡, 炎国短刀, 动能加速器)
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
/** average 萨尔贡 stacks over the battle window: rate r activations / s, each stack lasts T s, cap 25 */
function sargonStacks(r, T) {
  let s = 0; const n = 120;
  for (let i = 0; i < n; i++) { const t = (i + 0.5) * BATTLE_S / n; s += Math.min(25, r * Math.min(t, T)); }
  return s / n;
}

export function scoreLineup(gd, ps, { round = 14, enemies = 0, baseWeight = true, bossId = null } = {}) {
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
      melee: String(rec.position || '').toUpperCase() === 'MELEE', bonds: new Set(rec.bonds || []), items,
      atkPct: 0, atkFlat: 0, atkX: 1, aspd: 0, amp: 1, xMagic: 0, xTrue: 0, pen: 0, weak: false, spBoost: 0,
      hpPct: 0, defPct: 0, dmgRed: 0, extraDps: 0 });
  }
  // 调和: its operators enjoy every active core bond
  if (act('maniShip')) for (const o of board) if (o.bonds.has('maniShip')) for (const b of CORE) if (act(b)) o.bonds.add(b);
  const at = new Map(board.map((o) => [o.key, o]));
  const members = (b) => board.filter((o) => o.bonds.has(b));

  // ---------------- equipment (before the bonds: 炎国短刀 / 浓茶 change skill rates the 萨尔贡 stacks read)
  let heal = 0, itemRevives = 0;
  const sideTiles = (o) => (o.dir === 'LEFT' || o.dir === 'RIGHT' ? [[o.r - 1, o.c], [o.r + 1, o.c]] : [[o.r, o.c - 1], [o.r, o.c + 1]]);
  for (const o of board) for (const it of o.items) {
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
      default: break;
    }
  }
  for (const o of board) if (o.spBoost) o.sps *= 1 + o.spBoost;        // [ASSUMED] SP recovery 1 / s base

  // ---------------- core bonds (ATK% / HP% / DEF% summed: 直接乘算)
  if (act('yanShip')) for (const o of members('yanShip')) { o.atkPct += 0.23 + 0.009 * L('yanShip'); if (tier('yanShip') >= 2) o.xTrue += 0.06; }
  if (act('sargonShip')) {
    const ms = members('sargonShip');
    const rate = ms.reduce((s, o) => s + o.sps, 0), T = 5 + 0.22 * L('sargonShip');
    const stacks = sargonStacks(rate, T);
    for (const o of ms) o.aspd += 12 * stacks;
  }
  if (act('victoriaShip')) for (const o of members('victoriaShip')) {
    if (o.items.length) o.amp *= 1.25 + 0.008 * L('victoriaShip');
    if (tier('victoriaShip') >= 2 && o.items.length) o.atkPct += o.items.reduce((s, it) => s + (it.isGolden ? 0.8 : 0.4), 0);   // +40 % per item, advanced +80 %
  }
  if (act('kjeragShip')) for (const o of members('kjeragShip')) o.amp *= tier('kjeragShip') >= 2 ? 1.25 * 1.1 : 1.25;           // 6: 雪山巨人 ×1.1
  if (act('siracusaShip')) {
    const l = L('siracusaShip'), up = Math.min(1, (32 + 0.4 * l) / BATTLE_S);
    for (const o of members('siracusaShip')) { o.aspd += (25 + 0.8 * l) * up; if (tier('siracusaShip') >= 2) o.amp *= 1.15; }   // [ASSUMED] 6
  }
  if (act('kazimierzShip')) for (const o of members('kazimierzShip')) { o.atkPct += 0.7 * (0.5 + 0.01 * L('kazimierzShip')); if (tier('kazimierzShip') >= 2) o.xTrue += 0.65 * 0.5; }
  let ursusTemp = 0;
  if (act('ursusShip')) {
    ursusTemp = 0.7 * enemies * (tier('ursusShip') >= 2 ? 4 : 2);
    const le = L('ursusShip') + ursusTemp;
    for (const o of members('ursusShip')) {
      o.atkPct += 0.35 + 0.0075 * le; o.hpPct += 0.1 + 0.003 * le;
      if (tier('ursusShip') >= 2) { if (o.melee) o.xMagic += 0.5 + 0.0025 * le; o.dmgRed += Math.min(0.5, 0.15 + 0.0005 * le); }
    }
  }
  let iberia = null;
  if (act('iberiaShip')) iberia = { scale: 10 * (0.11 + 0.0006 * L('iberiaShip')) * (tier('iberiaShip') >= 2 ? 2 : 1), ms: members('iberiaShip') };
  let summons = 0;
  if (act('lethaniaShip')) { for (const o of members('lethaniaShip')) o.atkPct += 0.3 + 0.01 * L('lethaniaShip'); summons += tier('lethaniaShip') >= 2 ? 20 : 10; }
  let egirRevives = 0;
  const devoured = new Set();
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
  // ---------------- add-on bonds
  if (act('preciShip')) {
    const scope = tier('preciShip') >= 2 ? board.filter((o) => o.bonds.has('preciShip') || o.ranged) : members('preciShip');
    for (const o of scope) { o.atkPct += 0.1 + 0.012 * L('preciShip'); if (tier('preciShip') >= 2) o.pen = 0.3; }
  }
  let shred = 0;
  if (act('arcaneShip')) { for (const o of members('arcaneShip')) o.xMagic += 0.2 + 0.004 * L('arcaneShip'); if (tier('arcaneShip') >= 2) shred = Math.min(100, 30 + 0.05 * L('arcaneShip')); }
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
  if (act('swiftShip')) {
    const p = Math.min(1, 0.2 + 0.0035 * L('swiftShip'));
    for (const o of members('swiftShip')) o.amp *= 1 + 0.25 * p;        // [ASSUMED] faster skills
    if (L('swiftShip') >= 40) for (const o of board) o.amp *= 1 + 0.15 * p;
  }
  if (act('raidShip')) {
    for (const o of members('raidShip')) { o.atkPct += 0.6 * (0.25 + 0.01 * L('raidShip')); o.hpPct += 0.6 * (0.25 + 0.01 * L('raidShip')); }  // [ASSUMED] 60 % uptime
    if (L('raidShip') >= 50) for (const o of board) o.aspd += 50;
  }
  if (act('emptyShip')) for (const o of board) { o.dmgRed += 0.2; if (o.bonds.has('emptyShip')) o.amp *= o.elite ? 1.4 : 1.2; }
  if (act('indomShip') && tier('indomShip') >= 2) for (const o of board) o.amp *= 1.05;
  if (act('soloShip')) { const ms = members('soloShip'); if (ms.length === 1) { ms[0].atkPct += 0.6; ms[0].hpPct += 0.6; } }
  if (act('suntShip')) for (const o of board) if (o.elite) { o.atkPct += 0.3; if (tier('suntShip') >= 2) o.amp *= 1.15; }   // [ASSUMED] SP ×0.7
  if (act('steadShip')) for (const o of board) o.hpPct += 0.25 + 0.012 * L('steadShip');
  if (act('deputShip')) for (const o of board) o.defPct += 0.15 + 0.012 * L('deputShip');
  if (act('docShip')) for (const s of members('docShip')) {
    const keys = new Set((s.rec.rangeGrid || [[0, 0]]).map(([dr, dc]) => { const [a, b] = rotateOffset(dr, dc, s.dir); return `${s.r + a},${s.c + b}`; }));
    const inRange = board.filter((o) => keys.has(o.key));
    heal += (0.16 + 0.0012 * L('docShip')) * s.atk * inRange.length;
    if (tier('docShip') >= 2) for (const o of inRange) o.dmgRed += 0.15 + 0.0008 * L('docShip');
  }

  // ---------------- damage score
  let dmg = 0;
  const per = [];
  for (const o of board) {
    const mA = (1 + o.atkFlat / Math.max(1, o.atk)) * Math.max(0, 1 + o.atkPct) * o.atkX;
    const k = o.pen > 0 ? BP.penKey : BP.key;
    const Rp = Math.max(0, BP.res - shred) * (1 - o.pen);
    const Rk = PAIRS.find((p) => p.k === k)?.r ?? BP.res;
    let main = dpsAt(o.tk, k, mA);
    if (shred > 0 && o.rec.dmgType === 'arts') main *= resF(Rp) / resF(Rk);                                     // 奥术 3 shred, arts damage
    if (o.weak && TAB.ops[o.tk]?.weak?.[BP.key]) main = Math.max(main, dpsAt(o.tk, BP.key, mA, 'weak'));    // 弱点伤害: measured with the sim's weaknessRetype
    const op = TAB.ops[o.tk];
    const aspdF = aspdCurve(op, o.aspd, 'dps');                            // measured: 水灯心's returning weapon gains ×1.1 from +100
    const atkAbs = o.atk * mA;
    const hits = aspdCurve(op, o.aspd, 'aps') ?? o.aps * aspdF;
    const riders = hits * atkAbs * (o.xMagic * resF(Rp) + o.xTrue);
    const counts = !o.healer && !devoured.has(o) && (o.rec.dmgType || main > 0);
    const dps = counts ? (main * aspdF + riders) * o.amp : 0;
    o.dps = dps;
    const base = TAB.ops[o.tk]?.t?.[BP.key]?.[0] || 0;                 // ×1 vs the leader, unbuffed
    const d = baseWeight ? dps / NORM_DPS : (base > 0 ? dps / base : 0);
    dmg += d;
    per.push({ id: o.p.id, name: o.rec.name, tile: o.key, dir: o.dir, elite: o.elite, type: o.rec.dmgType, cyc: +base.toFixed(1), mult: +(base > 0 ? dps / base : 0).toFixed(2), dmg: +d.toFixed(3),
      atkMul: +mA.toFixed(2), aspd: Math.round(o.aspd), amp: +o.amp.toFixed(2), extra: +(o.xMagic + o.xTrue).toFixed(2), pen: o.pen, hpMul: +(1 + o.hpPct).toFixed(2), items: o.items.length });
  }
  if (iberia && iberia.ms.length) {                                       // one dot on the leader: full stacks × the attackers' mean ATK
    const ms = iberia.ms.filter((o) => !o.healer && !devoured.has(o));
    if (ms.length) {
      const atkMean = ms.reduce((s, o) => s + o.atk * (1 + o.atkFlat / Math.max(1, o.atk)) * Math.max(0, 1 + o.atkPct) * o.atkX, 0) / ms.length;
      const top = ms.reduce((a, b) => ((b.dps || 0) > (a.dps || 0) ? b : a));
      const dotDps = iberia.scale * atkMean * resF(Math.max(0, BP.res - shred) * (1 - top.pen)) * top.amp;
      dmg += dotDps / NORM_DPS;
      const row = per.find((x) => x.tile === top.key); if (row) { row.dmg = +(row.dmg + dotDps / NORM_DPS).toFixed(3); row.extra = +(row.extra + iberia.scale).toFixed(2); }
    }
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
