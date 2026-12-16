// Full-control prep decisions (2026-11-29: "除了站位，所有都要模型自己选"): every legal action of a prep step is
// a candidate the policy scores — buy / sell / refresh / level / freeze, field a bench operator / bench a fielded one,
// equip an item (consumables included), pick a reward offer (合成奖励 / 寻呼 / 促销券), pick a 机变 card, end. Placement
// stays with the legacy layout (it places whatever set the model fielded).
//
// A candidate = { t: type, A: subject chess vocab id, B: target chess vocab id, I: item vocab id, Y: bounty bucket,
// dyn: Float32Array(DYN) per-candidate features, act: how to apply it }. Static per-chess / per-item features live in
// vocab tables (vocab.json) that Python and the JS forward share.
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { econPath } from '../version.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const ECON = fileURLToPath(new URL('..', import.meta.url));
export const TYPES = ['END', 'BUY', 'SELL', 'REFRESH', 'LEVEL', 'FREEZE', 'FIELD', 'BENCH', 'EQUIP', 'OFFER', 'CARD', 'LINK'];
export const T = Object.fromEntries(TYPES.map((t, i) => [t, i]));
// 选择自编 (ECON_DIY=1, diy.mjs): one type past the vocab's list (the vocab files keep their 12 types; a widened net,
// rl/widen_diy.py, has the 13th embedding row)
T.DIY = TYPES.length;
// 规程 command use (ECON_CMD_CAND=1, 2026-12-16): the next type (a net with 14 type rows, rl/widen_cmd.py). Offered in the econ
// phase when the live command row is usable (commandView), ACTIVE, NO_TARGET and its use plan is one the Rust engine ports
// (engine/src/command.rs PLAN_PORTED: 小贾斯汀 skill_gain_gold_cd_by_gold); applied with ps.useCommand(effectId, {}). Unset: never.
T.CMD = TYPES.length + 1;
const CMD_CAND = process.env.ECON_CMD_CAND === '1';
export const BONDS = ['yanShip', 'sargonShip', 'victoriaShip', 'kjeragShip', 'egirShip', 'siracusaShip', 'kazimierzShip',
  'ursusShip', 'iberiaShip', 'lethaniaShip', 'preciShip', 'swiftShip', 'skillfulShip', 'steadShip', 'deputShip', 'visiShip',
  'miraShip', 'investShip', 'raidShip', 'indomShip', 'maniShip', 'emptyShip', 'soloShip', 'suntShip', 'docShip', 'arcaneShip'];
const BI = new Map(BONDS.map((b, i) => [b, i]));
export const PIECE_DYN = 8;
/** the dyn width the vocab files and every unwidened net have */
export const DYN_BASE = 2 * PIECE_DYN + BONDS.length + 6;     // 48
// 变形同构体 features (ECON_MORPHFEAT=1, 2026-12-02: the model should see the bond a 变形同构体 pairing gives).
// The item (canGiveBond) gives its carrier the bond (giveBondId) of another item the carrier holds (rules.js
// grantedBondsByMorph). MORPH_DYN columns are appended after the 48 (a net widened by rl/widen_morph.py reads them; zero
// weights at the start). Unset: DYN = 48 and every candidate exactly as before.
//   EQUIP (the only candidate that puts an item on a piece; offers, cards and buys go to the hand), the target piece
//   after the equip vs before:
//     0 grant      this equip makes a 变形同构体 on the target grant a bond it did not grant before (a 变形同构体 onto a
//                  piece holding a bond item, or a bond item onto a piece carrying a 变形同构体)
//     1 new        … a bond the piece does not have (not its own; the granted ones are excluded by `grant`)
//     2 dup        … a bond the piece already has (its own): the pairing adds nothing
//     3 live       the granted bond is not greyed this match (m.disabledBonds ∪ m.staticInactiveBonds, as encodeBans)
//     4 counts     a new bond's member count rises (the game's computeBonds before / after: the board, or the hand too
//                  for 远见 / 奇迹 / 投资人; not when another copy of the operator is already counted)
//     5 activates  … its tier goes 0 → ≥ 1
//     6 tierUp     … an active bond reaches a higher tier
//     7 extends    … an active bond gains a member (tier up or not)
//     8 progress   a new bond's count after the equip / its first threshold (≤ 1)
//     9 tierSum    Σ over every bond of the tier change (computeBonds; 调和 / 助力 side effects included)
//     10 dead      after the equip the target carries a 变形同构体 that adds no new bond and has no free slot left
//     11 waits     after the equip the target carries a 变形同构体 that adds no new bond yet, with a slot still free
//     12–37        the granted bond (new or dup), one-hot over BONDS
//   any candidate with a piece that carries items (A: SELL / FIELD / BENCH; B: EQUIP target before the equip, LINK target):
//     38–40 (A) / 41–43 (B)  its 变形同构体: waits (no new bond, a slot free) · dead (no new bond, no slot) · works (grants a
//                            new bond)
// A consumable (consume_on_equip) never stays on the piece: its EQUIP candidates get the B flags only.
export const MORPH = process.env.ECON_MORPHFEAT === '1';
export const MORPH_DYN = 44;
export const MORPH_OFF = DYN_BASE;
const MP_A = MORPH_OFF + 38, MP_B = MORPH_OFF + 41;
export const DYN = DYN_BASE + (MORPH ? MORPH_DYN : 0);           // 48, or 92 with ECON_MORPHFEAT=1
export const Y_BUCKETS = 64;
const LEADER_PAIRS = ['1000/25', '1100/60', '700/50', '500/50', '1030/20', '800/40', '600/30', '800/30', '1000/10', '1200/30'];

const TAB = JSON.parse(fs.readFileSync(econPath('cycle_dps2.json'), 'utf8'));   // ECON_VERSION (../version.mjs): V3_1 = econ/cycle_dps2.json
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const GN = await import(pathToFileURL(`${ECON}gains.mjs`).href);
const { grantedBondsByMorph, ruleOption, morphSlotPolicy } = await import(pathToFileURL(`${REPO}/shared/plugins/rules.js`).href);
const { itemForbidsDiy, chessIsDiy } = await import(pathToFileURL(`${REPO}/shared/itemRules.js`).href);
const BM = MORPH ? await import(pathToFileURL(`${REPO}/server/match/bondsMeta.js`).href) : null;   // computeBonds, thresholdsOf
const BC = CMD_CAND ? await import(pathToFileURL(`${REPO}/server/match/bandCommands.js`).href) : null;   // commandView, commandSkill
// bandCommandEffects.js commandPlan's keys (the first one on the row is the plan); the ones engine/src/command.rs runs
const CMD_PLAN_KEYS = ['skill_mark_char_inst_tag', 'skill_mark_pos_grow_use_cnt', 'skill_add_pos_effect_enemy', 'skill_next_equip_buy_discount',
  'skill_transform_char_same_tier', 'skill_copy_char_with_equip', 'skill_act_bond_grow_garr_cnt', 'skill_upgrade_char', 'skill_gain_gold_cd_by_gold',
  'skill_trigger_garr_event', 'skill_garr_event_extra_exec', 'skill_transform_char_up_tier', 'skill_drop_hp_to_low_gain_coin', 'skill_take_shop_char',
  'skill_gain_all_shop_char', 'skill_sell_char_bond_layer', 'skill_refresh_shop_high_tier', 'skill_refresh_shop_bond_char', 'skill_refresh_shop_board_char',
  'skill_change_shop_equip', 'skill_mark_shop_equip_tag', 'skill_layer_limit_grow_round', 'skill_remove_gain_bond_char', 'skill_gain_bond_char'];
const CMD_PLAN_PORTED = ['skill_gain_gold_cd_by_gold'];
/** the usable NO_TARGET command (ECON_CMD_CAND) → its commandView, else null */
export function commandUsable(ps) {
  if (!BC) return null;
  const v = BC.commandView(ps), s = BC.commandSkill(ps);
  if (!v || !s || !v.usable || v.type !== 'ACTIVE' || v.targetType !== 'NO_TARGET') return null;
  const k = (s.buffs || []).map((b) => b.key).find((x) => CMD_PLAN_KEYS.includes(x));
  return k && CMD_PLAN_PORTED.includes(k) ? v : null;
}
/** a piece's bonds: its own + what its 变形同构体 pair grants */
const pieceBonds = (gd, piece, extraItem = null) => [...new Set([...(gd.chess(piece.id)?.bonds || []), ...grantedBondsByMorph([...(piece.items || []), ...(extraItem ? [extraItem] : [])], (id) => gd.item(id))])];
const ZON = JSON.parse(fs.readFileSync(econPath('zones.json'), 'utf8'));
const lg = (x) => Math.log1p(Math.max(0, x) / 100) / 3;

// ---------------------------------------------------------------- vocab + static tables
/** the vocab of a data set: chess / item ids sorted, per-chess / per-item static features (TAB, ZON: that version's
 *  cycle_dps2.json / zones.json). econ/versions/build_version.mjs calls it for another version. */
export function buildVocab(data, tab = TAB, zon = ZON) {
  const chess = Object.keys(data.chess).sort();
  const items = (Array.isArray(data.items) ? data.items : Object.values(data.items || {})).map((i) => i.id).sort();
  const IR = Object.fromEntries((Array.isArray(data.items) ? data.items : Object.values(data.items)).map((i) => [i.id, i]));
  const cs = chess.map((id) => {
    const r = data.chess[id]; const st = r.stats || {};
    const f = [ (r.tier || 0) / 6, r.isGolden ? 1 : 0, String(r.position).toUpperCase() === 'RANGED' ? 1 : 0, String(r.position).toUpperCase() === 'MELEE' ? 1 : 0,
      r.profession === 'MEDIC' || r.dmgType === 'heal' ? 1 : 0, r.dmgType === 'arts' ? 1 : 0, r.dmgType === 'phys' ? 1 : 0, id.includes('_diy') ? 1 : 0,
      lg(tab.ops[id]?.t?.['300/30']?.[0] || 0), Math.min(2, zon.ops[id]?.base?.selfPct || 0) / 2, (st.maxHp || 0) / 5000, (st.def || 0) / 800, (st.bat || 1.2) / 2 ];
    const bm = new Array(BONDS.length).fill(0); for (const b of r.bonds || []) if (BI.has(b)) bm[BI.get(b)] = 1;
    return [...f, ...bm];
  });
  const is = items.map((id) => {
    const r = IR[id] || {}; const bb = Object.assign({}, ...(r.buffs || []).map((b) => b.bb || {}));
    const n = (k) => (Number.isFinite(+bb[k]) ? +bb[k] : 0);
    return [ (r.tier || 0) / 6, r.isGolden ? 1 : 0, typeof r.kind === 'string' && r.kind.startsWith('consume_on_equip') ? 1 : 0, r.itemType === 'EQUIP' ? 1 : 0,
      n('atk') + n('atk_cell'), n('attack_speed') / 30, n('damage_scale') > 1 ? n('damage_scale') - 1 : 0, n('max_hp') + n('init_max_hp'), n('def'), n('atk_scale'),
      n('sp_recovery_per_sec') * 3, n('layer') / 3, (r.price || 0) / 6, r.giveBondId ? 1 : 0 ];
  });
  return { chess, items, chessStatic: cs, itemStatic: is, CS: cs[0].length, IS: is[0].length, types: TYPES, bonds: BONDS, DYN: DYN_BASE, Y_BUCKETS };
}
let VOCAB = null;
export function vocab(data) {
  if (VOCAB) return VOCAB;
  // V3_1: full/vocab.json, built from the data on first use as always; another version: econ/versions/<tag>/full/vocab.json
  // (build_version.mjs; it also carries `hslot`, the 64-slot board hash of every operator kept from V3_1)
  const path = econPath('full/vocab.json');
  if (fs.existsSync(path)) {
    VOCAB = JSON.parse(fs.readFileSync(path, 'utf8'));
  } else {
    VOCAB = buildVocab(data);
    fs.writeFileSync(path, JSON.stringify(VOCAB));
  }
  VOCAB.chessIdx = new Map(VOCAB.chess.map((id, i) => [id, i + 1]));
  VOCAB.itemIdx = new Map(VOCAB.items.map((id, i) => [id, i + 1]));
  return VOCAB;
}
export const hashY = (s) => { let h = 2166136261; for (const ch of String(s)) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); } return 1 + ((h >>> 0) % (Y_BUCKETS - 1)); };
// 选择自编 (diy.mjs): the STOP candidate's own Y bucket — one no 机变 card used in 19,300 rollout games (V3_1 and V3_1_1), so
// a widened net can set its row alone (rl/widen_diy.py calibrates the initial bring rate with it); a 自选 operator's
// identity bucket (hashY(charId:skill)) steps over it
export const Y_DIY_STOP = 5;
export const diyHashY = (s) => { const y = hashY(s); return y === Y_DIY_STOP ? Y_DIY_STOP + 1 : y; };

// ---------------------------------------------------------------- helpers
/** lg of a TAB row's single-operator DPS against a leader pair (0 when the table has no row) */
export const tabLg = (key, pair = '300/30') => lg(TAB.ops[key]?.t?.[pair]?.[0] || 0);
const tabKey = (ps, gd, id) => { if (!id.includes('_diy')) return id; const rec = gd.chess(id); return `diy:${rec?.tier}:${ps.diyPickOf?.(id)?.charId || rec?.charId}:${gd.isGolden(id) ? 1 : 0}`; };
export function boardChess(ps) { return [...ps.board.entries()].filter(([, p]) => p && p.kind === 'chess'); }
function bondTierAt(gd, b, count) { const th = gd.bond?.(b)?.thresholds || []; let t = 0; for (const x of th) if (count >= x) t++; return t; }
function onBoardBases(ps, gd) { const s = new Map(); for (const [, p] of boardChess(ps)) { const b = gd.baseIdOf(p.id); s.set(b, (s.get(b) || 0) + 1); } return s; }

function pieceDyn(m, ps, gd, piece, loc, ctx, out, o) {
  if (!piece) return;
  const b = gd.baseIdOf(piece.id);
  out[o] = loc === 'board' ? 1 : 0; out[o + 1] = loc === 'hand' ? 1 : 0; out[o + 2] = (piece.items?.length || 0) / 2;
  out[o + 3] = (ctx.normal.get(b) || 0) / 3; out[o + 4] = ctx.elite.has(b) ? 1 : 0;
  out[o + 5] = loc === 'shop' && typeof ps.completesChessMerge === 'function' ? (ps.completesChessMerge(piece.id) ? 1 : 0) : 0;
  out[o + 6] = lg(TAB.ops[tabKey(ps, gd, piece.id)]?.t?.[ctx.pair]?.[0] || 0);
  out[o + 7] = loc === 'shop' ? (ps.priceOf?.(piece.slot) || 0) / 6 : (typeof ps.sellPriceOf === 'function' ? ps.sellPriceOf(piece) || 0 : 0) / 6;
}
/** Δ bond tier when `piece` joins (+1) / leaves (−1) the board; for an acquisition (shop / offer) +0.5 on bonds it would add a new member to */
function bondDelta(ps, gd, piece, sign, ctx, out, o, only = null) {
  if (!piece) return;
  const rec = gd.chess(piece.id); if (!rec) return;
  const b0 = gd.baseIdOf(piece.id);
  for (const bd of only || pieceBonds(gd, piece)) {
    const i = BI.get(bd); if (i == null) continue;
    const cur = ps.bonds?.[bd]?.count || 0;
    if (sign === 0) { out[o + i] = ctx.ownedBases.has(b0) ? 0 : 0.5; continue; }
    const present = (ctx.boardBases.get(b0) || 0);
    if (sign > 0 && present > 0) continue;
    if (sign < 0 && present > 1) continue;
    out[o + i] = bondTierAt(gd, bd, cur + sign) - bondTierAt(gd, bd, cur);
  }
}

// ---------------------------------------------------------------- 变形同构体 (ECON_MORPHFEAT=1; layout at MORPH_DYN above)
const morphMode = (m, ps) => ruleOption((ps.m || m)?.rules, 'morphPairing');
/** the bonds a 变形同构体 pairing grants on `items` (the game's call: the room's pairing mode, only bonds the data has) */
const morphGrants = (gd, items, mode) => grantedBondsByMorph(items, (id) => gd.item(id), { mode, bondOk: (id) => !!gd.bond?.(id) });
/** a piece's 变形同构体 with these items: null without one, else { g: granted bonds, fresh: those not its own, free: a slot left } */
function morphState(gd, piece, items, mode) {
  const isMorph = (it) => !!gd.item(it?.id)?.canGiveBond;
  if (!items.some(isMorph)) return null;
  const own = gd.chess(piece.id)?.bonds || [];
  const g = morphGrants(gd, items, mode);
  const pol = morphSlotPolicy(mode, isMorph);
  const cap = pol.slotCap(typeof gd.equipSlots === 'function' ? gd.equipSlots(piece.id) : 2);
  return { g, fresh: g.filter((b) => !own.includes(b)), free: pol.slotsUsed(items) < cap };
}
/** piece-level flags at o: waits · dead · works (nothing without a 变形同构体) */
function morphPiece(m, ps, gd, piece, out, o) {
  if (!piece?.items?.length) return;
  const s = morphState(gd, piece, piece.items, morphMode(m, ps));
  if (!s) return;
  out[o + (s.fresh.length ? 2 : s.free ? 0 : 1)] = 1;
}
/** the EQUIP block (0–37): what putting item `itemId` on piece `p` does to its 变形同构体 bonds. `mc`: per-enumerate cache
 *  (the bonds now, the greyed set) */
function morphEquip(m, ps, gd, p, itemId, mc, out) {
  const mode = morphMode(m, ps);
  const items0 = p.items || [], items1 = [...items0, { id: itemId }];
  const s1 = morphState(gd, p, items1, mode);
  if (!s1) return;                                                   // no 变形同构体 on the piece after the equip either
  const o = MORPH_OFF;
  if (!s1.fresh.length) out[o + (s1.free ? 11 : 10)] = 1;            // waits / dead
  const g0 = new Set(morphGrants(gd, items0, mode));
  const added = s1.g.filter((b) => !g0.has(b));
  if (!added.length) return;
  const own = new Set(gd.chess(p.id)?.bonds || []);
  mc.off ??= new Set([...(m.disabledBonds || []), ...(m.staticInactiveBonds || [])]);
  out[o] = 1;
  for (const b of added) {
    const i = BI.get(b); if (i != null) out[o + 12 + i] = 1;
    out[o + (own.has(b) ? 2 : 1)] = 1;
    if (!mc.off.has(b)) out[o + 3] = 1;
  }
  const fresh = added.filter((b) => !own.has(b));
  if (!fresh.length) return;
  // exact bond states (the game's computeBonds: counting modes, distinct operators, 调和, 助力, the mode's static list)
  mc.now ??= BM.computeBonds(gd, ps);
  const swap = (q) => (q === p ? { ...p, items: items1 } : q);
  const after = BM.computeBonds(gd, { m: ps.m, board: new Map([...ps.board].map(([k, q]) => [k, swap(q)])), hand: ps.hand.map(swap), layers: ps.layers, bondCountBonus: ps.bondCountBonus });
  for (const b of fresh) {
    const x = mc.now[b], y = after[b]; if (!x || !y) continue;      // a bond the mode never counts
    if (y.count > x.count) { out[o + 4] = 1; if (x.active) out[o + 7] = 1; }
    if (x.tier === 0 && y.tier >= 1) out[o + 5] = 1;
    if (x.tier >= 1 && y.tier > x.tier) out[o + 6] = 1;
    const th = BM.thresholdsOf(gd.bond(b));
    out[o + 8] = Math.max(out[o + 8], Math.min(1, y.count / Math.max(1, th[0])));
  }
  let ts = 0; for (const [b, y] of Object.entries(after)) ts += y.tier - (mc.now[b]?.tier || 0);
  out[o + 9] = ts;
}

export function context(m, ps, extra = {}) {
  const gd = ps.gd || m.gd;
  const normal = new Map(), elite = new Set(), ownedBases = new Set();
  for (const p of ps.allChess()) { const b = gd.baseIdOf(p.id); ownedBases.add(b); if (gd.isGolden(p.id)) elite.add(b); else normal.set(b, (normal.get(b) || 0) + 1); }
  const boss = m.bossId && gd.boss ? gd.boss(m.bossId) : null; const e = boss && gd.enemy ? gd.enemy(boss.enemyKey) : null;
  const pair = e?.stats ? `${e.stats.def}/${e.stats.res}` : '300/30';
  return { gd, normal, elite, ownedBases, boardBases: onBoardBases(ps, gd), pair: TAB.pairs.includes(pair) ? pair : '300/30', ...extra };
}

// ---------------------------------------------------------------- state features (appended to GarrisonFarm's encoding)
export function extraSize(gd) { const V = VOCAB; return 64 + V.items.length + 16 + 12; }
export function encodeExtra(m, ps, ctx, phase, score, out, off) {
  const gd = ctx.gd; const V = VOCAB;
  let o = off;
  // fielded copies per bond-carrying base, folded into 64 hashed slots (cheap and enough for "who is on the board")
  // (V.hslot, another version's vocab: each operator keeps its V3_1 slot so a remapped V3_1 policy reads the same slots)
  for (const [, p] of boardChess(ps)) { const ix = V.chessIdx.get(gd.baseIdOf(p.id)) || 0; const h = V.hslot ? V.hslot[ix] : ix % 64; out[o + h] += 0.5; }
  o += 64;
  for (const p of (typeof ps.itemCards === 'function' ? ps.itemCards() : ps.hand)) if (p && p.kind === 'item') { const i = V.itemIdx.get(p.id); if (i) out[o + i - 1] += 1; }
  o += V.items.length;
  out[o] = ps.deployCount / Math.max(1, ps.deployCap); out[o + 1] = ps.deployCap / 10; out[o + 2] = ps.hand.filter((x) => x == null).length / 10;
  out[o + 3] = (ps.offers?.length || 0) / 2; out[o + 4] = phase === 'econ' ? 1 : 0; out[o + 5] = phase === 'offer' ? 1 : 0; out[o + 6] = phase === 'card' ? 1 : 0;
  out[o + 7] = (score?.total || 0) / 50; out[o + 8] = (score?.dmg || 0) / 50; out[o + 9] = (score?.surv || 0) / 10; out[o + 10] = (score?.pen || 0) / 5;
  let items = 0; for (const [, p] of boardChess(ps)) items += p.items?.length || 0; out[o + 11] = items / 10;
  out[o + 12] = (ps.bounties?.length || 0) / 3; out[o + 13] = ps.funds / 30; out[o + 14] = m.round / 14; out[o + 15] = 1;
  o += 16;
  const li = LEADER_PAIRS.indexOf(ctx.pair); if (li >= 0) out[o + li] = 1; out[o + 10] = li < 0 ? 1 : 0;
}

// ---------------------------------------------------------------- this match's bans (2026-11-29: the model must see
// which bonds are greyed and which operators are banned). Per bond: greyed (drawn add-ons + the unpicked core group + the
// mode's static list), and the share of its visible operators still in the shared pool; per vocab chess: banned (base and
// elite id alike). Fixed for the match once the core group is picked, so cached on the match.
export function banSize() { return 2 * BONDS.length + VOCAB.chess.length; }
export function encodeBans(m, ps, gd, out, off) {
  const key = m.disabledBonds;
  if (!m._econBanFeat || m._econBanKey !== key) {
    const f = new Float32Array(banSize());
    const off2 = new Set([...(m.disabledBonds || []), ...(m.staticInactiveBonds || [])]);
    const tot = new Array(BONDS.length).fill(0), live = new Array(BONDS.length).fill(0);
    for (const id of gd.visibleChess || []) {
      const rec = gd.chess(id); if (!rec || rec.isGolden) continue;
      const inPool = m.pool?.has ? m.pool.has(id) : true;
      for (const b of rec.bonds || []) if (BI.has(b)) { tot[BI.get(b)]++; if (inPool) live[BI.get(b)]++; }
    }
    BONDS.forEach((b, i) => { f[i] = off2.has(b) ? 1 : 0; f[BONDS.length + i] = tot[i] ? live[i] / tot[i] : 0; });
    const banned = new Set(m.bannedChess || []);
    VOCAB.chess.forEach((id, i) => { if (banned.has(gd.baseIdOf ? gd.baseIdOf(id) : id)) f[2 * BONDS.length + i] = 1; });
    m._econBanFeat = f; m._econBanKey = key;
  }
  out.set(m._econBanFeat, off);
}

// ---------------------------------------------------------------- candidates
function cand(t, act) { return { t, A: 0, B: 0, I: 0, Y: 0, dyn: new Float32Array(DYN), act }; }
const MISC = 2 * PIECE_DYN + BONDS.length;

export function enumerate(m, ps, ctx, phase, extra = {}) {
  const gd = ctx.gd; const V = VOCAB; const out = [];
  const handFree = ps.hand.filter((x) => x == null).length;
  const misc = (c, slot = 0, price = 0) => { c.dyn[MISC] = ps.funds / 20; c.dyn[MISC + 1] = price / Math.max(1, ps.funds); c.dyn[MISC + 2] = slot / 5; c.dyn[MISC + 3] = ps.deployCount / Math.max(1, ps.deployCap); c.dyn[MISC + 4] = handFree / 10; };
  if (phase === 'card') {
    for (const i of extra.available) {
      const k = extra.cards[i]; if (!k) continue;
      const c = cand(T.CARD, { kind: 'card', idx: i });
      if (k.kind === 'item') c.I = V.itemIdx.get(k.id) || 0; else c.Y = hashY(k.id || k.key || k.kind);
      c.dyn[MISC + 5] = (k.tier || 1) / 6; c.dyn[MISC] = ps.funds / 20;
      if (k.kind === 'bounty') { c.dyn[MISC + 1] = (k.coin || 0) / 10; c.dyn[MISC + 2] = k.payout === 'perfect' ? 1 : 0; c.dyn[MISC + 3] = (extra.killChance?.(k) ?? 0.5); }
      out.push(c);
    }
    return out;
  }
  if (phase === 'offer') {
    const offer = ps.offers[0];
    offer.slots.forEach((s, i) => {
      if (s.sold) return;
      if (ps.handSlot(s.kind) < 0) return;
      const c = cand(T.OFFER, { kind: 'offer', idx: i });
      if (s.kind === 'chess') { c.A = V.chessIdx.get(s.id) || 0; pieceDyn(m, ps, gd, { id: s.id }, 'offer', ctx, c.dyn, 0); bondDelta(ps, gd, { id: s.id }, 0, ctx, c.dyn, 2 * PIECE_DYN); }
      else c.I = V.itemIdx.get(s.id) || 0;
      misc(c, i); out.push(c);
    });
    if (!out.length) out.push(cand(T.END, { kind: 'skipOffer' }));
    diyY(ps, V, out);
    return out;
  }
  // ---- econ / lineup / equip phase
  out.push((() => { const c = cand(T.END, { kind: 'end' }); misc(c); return c; })());
  if (ps.shop.freeRefreshes > 0 || ps.funds >= (ps.shop.refreshPrice ?? 1)) { const c = cand(T.REFRESH, { kind: 'refresh' }); misc(c, 0, ps.shop.freeRefreshes > 0 ? 0 : (ps.shop.refreshPrice ?? 1)); out.push(c); }
  if (ps.shop.level < gd.maxShopLevel && ps.funds >= Math.max(0, ps.shop.upgradePrice)) { const c = cand(T.LEVEL, { kind: 'level' }); misc(c, 0, Math.max(0, ps.shop.upgradePrice)); out.push(c); }
  if (!ps.shop.frozen && !extra.frozeThisPrep) { const c = cand(T.FREEZE, { kind: 'freeze' }); misc(c); out.push(c); }
  if (CMD_CAND) { const v = commandUsable(ps); if (v) { const c = cand(T.CMD, { kind: 'command', effectId: v.effectId }); misc(c, 0, v.currentCost); out.push(c); } }
  ps.shop.slots.forEach((s, i) => {
    if (!s || s.sold) return;
    const price = ps.priceOf(s);
    if (price > ps.funds) return;
    // The real game refuses a purchase when the hand is full, even if this copy would complete a
    // merge (stronghold-rs player.rs::buy_js returns ERR_HAND_FULL first). Do not emit an illegal Buy.
    if (ps.handSlot(s.kind) < 0) return;
    const c = cand(T.BUY, { kind: 'buy', idx: i });
    if (s.kind === 'chess') { c.A = V.chessIdx.get(s.id) || 0; pieceDyn(m, ps, gd, { id: s.id, slot: s }, 'shop', ctx, c.dyn, 0); bondDelta(ps, gd, { id: s.id }, 0, ctx, c.dyn, 2 * PIECE_DYN); }
    else c.I = V.itemIdx.get(s.id) || 0;
    misc(c, i, price); out.push(c);
  });
  // sell: any bench piece (chess or item) and any fielded operator
  const benchChess = [], benchItems = [];
  ps.hand.forEach((p) => { if (p && p.kind === 'chess') benchChess.push(p); });
  // every unequipped item card: the hand, the 装备区 (规程 keeps items in ps.temp's first slots) and the overflow
  // SH_ITEM_ROW=1 (stronghold-rs game::item_row_only): the overflow queue's items (ps.temp past the 5-slot row) cannot be equipped
  const overflow = new Set((ps.temp || []).slice(5).filter(Boolean).map((p) => p.uid));
  for (const p of (typeof ps.itemCards === 'function' ? ps.itemCards() : ps.hand.filter((x) => x && x.kind === 'item'))) if (process.env.SH_ITEM_ROW !== '1' || !overflow.has(p.uid)) benchItems.push(p);
  // chess gained with a full hand wait in the overflow: they can be sold
  const tempChess = ((typeof ps.tempPieces === 'function' ? ps.tempPieces() : []) || []).filter((p) => p?.kind === 'chess');
  const fielded = boardChess(ps).map(([, p]) => p);
  for (const p of [...benchChess, ...fielded]) {
    const loc = fielded.includes(p) ? 'board' : 'hand';
    const c = cand(T.SELL, { kind: 'sell', uid: p.uid });
    c.A = V.chessIdx.get(p.id) || 0; pieceDyn(m, ps, gd, p, loc, ctx, c.dyn, 0); if (MORPH) morphPiece(m, ps, gd, p, c.dyn, MP_A);
    if (loc === 'board') bondDelta(ps, gd, p, -1, ctx, c.dyn, 2 * PIECE_DYN);
    misc(c); out.push(c);
  }
  for (const p of benchItems) { const c = cand(T.SELL, { kind: 'sell', uid: p.uid }); c.I = V.itemIdx.get(p.id) || 0; misc(c); out.push(c); }
  // ECON_ITEM_DESTROY=1 (stronghold-rs cands::item_destroy): 销毁 an unequipped item of the 整备区 or the equipment row
  // (items.js destroy), encoded as the item-sell candidate
  if (process.env.ECON_ITEM_DESTROY === '1') for (const p of benchItems) if (!overflow.has(p.uid)) { const c = cand(T.SELL, { kind: 'destroy', uid: p.uid }); c.I = V.itemIdx.get(p.id) || 0; misc(c); out.push(c); }
  for (const p of tempChess) { const c = cand(T.SELL, { kind: 'sell', uid: p.uid }); c.A = V.chessIdx.get(p.id) || 0; pieceDyn(m, ps, gd, p, 'temp', ctx, c.dyn, 0); if (MORPH) morphPiece(m, ps, gd, p, c.dyn, MP_A); misc(c); out.push(c); }
  // field / bench
  const fieldedNow = extra.fielded || new Set(), benchedNow = extra.benched || new Set(), linkedNow = extra.linked || new Set();
  if (ps.deployCount < ps.deployCap) for (const p of benchChess) {
    if (benchedNow.has(p.uid)) continue;                                 // no field-after-bench of the same piece within a prep
    const c = cand(T.FIELD, { kind: 'field', uid: p.uid }); c.A = V.chessIdx.get(p.id) || 0; pieceDyn(m, ps, gd, p, 'hand', ctx, c.dyn, 0); bondDelta(ps, gd, p, +1, ctx, c.dyn, 2 * PIECE_DYN); if (MORPH) morphPiece(m, ps, gd, p, c.dyn, MP_A); misc(c); out.push(c);
  }
  if (handFree > 0) for (const p of fielded) {
    if (fieldedNow.has(p.uid)) continue;                                 // no bench-after-field within a prep
    const c = cand(T.BENCH, { kind: 'bench', uid: p.uid }); c.A = V.chessIdx.get(p.id) || 0; pieceDyn(m, ps, gd, p, 'board', ctx, c.dyn, 0); bondDelta(ps, gd, p, -1, ctx, c.dyn, 2 * PIECE_DYN); if (MORPH) morphPiece(m, ps, gd, p, c.dyn, MP_A); misc(c); out.push(c);
  }
  // link: a fielded operator whose trait acts on the operator in front / behind / around picks that operator
  // (placement is not modelled, so the model chooses the target; prep-time traits are then placed next to it)
  ps._econLinks ??= new Map();
  for (const src of fielded) {
    const lk = GN.traitsOf(gd, src.id).link; if (!lk || linkedNow.has(src.uid)) continue;   // one (re)link per source per prep
    for (const tgt of fielded) {
      if (tgt === src || ps._econLinks.get(src.uid) === tgt.uid) continue;
      if (lk.kind === 'cap' && lk.bonds && !(gd.chess(tgt.id)?.bonds || []).some((b) => lk.bonds.includes(b))) continue;
      const c = cand(T.LINK, { kind: 'link', source: src.uid, target: tgt.uid });
      c.A = V.chessIdx.get(src.id) || 0; c.B = V.chessIdx.get(tgt.id) || 0; pieceDyn(m, ps, gd, tgt, 'board', ctx, c.dyn, PIECE_DYN); if (MORPH) morphPiece(m, ps, gd, tgt, c.dyn, MP_B);
      const br = GN.baseRates(gd, tgt.id); let tot = 0; for (const v of Object.values(br)) tot += v[2] || 0;
      misc(c); c.dyn[MISC + 5] = Math.min(3, tot / 20); out.push(c);
    }
  }
  // equip: a bench item onto any operator (board or bench) with a free slot
  const equipTargets = [...fielded.map((p) => [p, 'board']), ...benchChess.map((p) => [p, 'hand'])];
  const mc = {};                                                       // ECON_MORPHFEAT: bonds now / greyed set, computed once when needed
  for (const it of benchItems) {
    const rec = gd.item(it.id); if (!rec || rec.itemType !== 'EQUIP') continue;
    // Same legality as effects.rs Hook::Equip: the two 博士投影 forms reject an already-golden target.
    const rejectsGoldenTarget = Array.isArray(rec.buffs) && rec.buffs.some((b) => b && (b.key === 'equip_round_start_upgrade_char' || b.key === 'use_equip_upgrade_char'));
    for (const [p, loc] of equipTargets) {
      const cap = typeof gd.equipSlots === 'function' ? gd.equipSlots(p.id) : 2;
      const consume = typeof rec.kind === 'string' && rec.kind.startsWith('consume_on_equip');
      if (!consume && (p.items?.length || 0) >= cap) continue;
      if (rejectsGoldenTarget && gd.chess(p.id)?.isGolden) continue;
      if (ps._diyRecords?.size && chessIsDiy(gd.chess(p.id)) && itemForbidsDiy(rec)) continue;   // 信标: not on a 自选 piece (the game refuses it)
      const c = cand(T.EQUIP, { kind: 'equip', item: it.uid, target: p.uid });
      c.I = V.itemIdx.get(it.id) || 0; c.B = V.chessIdx.get(p.id) || 0; pieceDyn(m, ps, gd, p, loc, ctx, c.dyn, PIECE_DYN);
      if (loc === 'board') { const before = new Set(pieceBonds(gd, p)); const gained = pieceBonds(gd, p, { id: it.id }).filter((x) => !before.has(x)); if (gained.length) bondDelta(ps, gd, { id: p.id, items: [] }, +1, { ...ctx, boardBases: new Map() }, c.dyn, 2 * PIECE_DYN, gained); }
      if (MORPH) { morphPiece(m, ps, gd, p, c.dyn, MP_B); if (!consume) morphEquip(m, ps, gd, p, it.id, mc, c.dyn); }
      misc(c); out.push(c);
    }
  }
  diyY(ps, V, out);
  return out;
}
/** a 自选 piece (ECON_DIY: a slot the seat brought) is its slot's vocab id; Y = diyHashY(charId:skill) tells the operator */
function diyY(ps, V, out) {
  if (!ps._diyRecords?.size) return;
  for (const c of out) {
    if (!c.A || c.Y) continue;
    const id = V.chess[c.A - 1]; if (!id.includes('_diy')) continue;
    const pk = ps.diyPickOf?.(id); if (pk) c.Y = diyHashY(`${pk.charId}:${pk.skillIndex}`);
  }
}

// ---------------------------------------------------------------- apply
// the remake's failures are { error } (fail()) or { ok: false }; success is OK / undefined / true
export const okR = (r) => r !== false && !(r && (r.ok === false || r.error));
const tryDo = (f) => { try { return okR(f()); } catch { return false; } };
export function freeHandIdx(ps) { return ps.hand.findIndex((x) => x == null); }
export function apply(m, ps, c) {
  const a = c.act;
  switch (a.kind) {
    case 'end': case 'skipOffer': return true;
    case 'refresh': return tryDo(() => ps.refresh());
    case 'level': return tryDo(() => ps.levelUp());
    case 'freeze': return tryDo(() => ps.freeze());
    case 'command': return tryDo(() => ps.useCommand(a.effectId, {}));
    case 'buy': return tryDo(() => ps.buy(a.idx));
    case 'sell': return tryDo(() => ps.sell(a.uid));
    case 'destroy': return tryDo(() => ps.destroy(a.uid));
    case 'offer': return tryDo(() => ps.pickReward(a.idx));
    case 'equip': return tryDo(() => ps.equip(a.item, a.target));
    case 'link': { (ps._econLinks ??= new Map()).set(a.source, a.target); return true; }
    case 'bench': { const i = freeHandIdx(ps); return i >= 0 && tryDo(() => ps.move(a.uid, { area: 'hand', idx: i })); }
    case 'field': {
      // any legal free tile: the legacy layout re-places the whole fielded set at the end of the prep
      const loc = ps.find(a.uid); if (!loc) return false;
      for (let r = 9; r <= 12; r++) for (let col = 2; col <= 10; col++) {
        if (ps.board.has(`${r},${col}`)) continue;
        if (tryDo(() => ps.move(a.uid, { area: 'board', row: r, col }, 'RIGHT'))) return true;
      }
      return false;
    }
    default: return false;
  }
}

/** match a legacy PlayerState call to one of the candidates (teacher recording); -1 when none matches */
export function matchCall(cands, call) {
  return cands.findIndex((c) => {
    const a = c.act;
    if (a.kind !== call.kind) return false;
    if (call.kind === 'buy' || call.kind === 'offer' || call.kind === 'card') return a.idx === call.idx;
    if (call.kind === 'sell' || call.kind === 'field' || call.kind === 'bench') return a.uid === call.uid;
    if (call.kind === 'equip') return a.item === call.item && a.target === call.target;
    return true;
  });
}

// ---------------------------------------------------------------- links: defaults and placement
/** give every linking source without a valid target a default one (the model may re-link it any time) */
export function autoLinks(m, ps) {
  const gd = ps.gd || m.gd; ps._econLinks ??= new Map();
  const fielded = boardChess(ps).map(([, p]) => p);
  const uids = new Set(fielded.map((p) => p.uid));
  const activeBonds = (p) => (gd.chess(p.id)?.bonds || []).filter((b) => ps.bonds?.[b]?.active).length;
  const late = (p) => { let t = 0; for (const v of Object.values(GN.baseRates(gd, p.id))) t += v[2] || 0; return t; };
  for (const src of fielded) {
    const lk = GN.traitsOf(gd, src.id).link; if (!lk) continue;
    const cur = ps._econLinks.get(src.uid); if (cur != null && uids.has(cur) && cur !== src.uid) continue;
    let pool = fielded.filter((p) => p !== src);
    if (lk.kind === 'cap' && lk.bonds) pool = pool.filter((p) => (gd.chess(p.id)?.bonds || []).some((b) => lk.bonds.includes(b)));
    if (!pool.length) continue;
    const score = (p) => (lk.kind === 'grant' ? GN.skillActs(p.id) * activeBonds(p) : lk.kind === 'amiya' || lk.kind === 'cap' ? late(p) : activeBonds(p) * 10 + (gd.tierOf?.(p.id) || 0));
    pool.sort((a, b) => score(b) - score(a));
    ps._econLinks.set(src.uid, pool[0].uid);
  }
}
const OPP = { UP: 'DOWN', DOWN: 'UP', LEFT: 'RIGHT', RIGHT: 'LEFT' };
const DIRS4 = ['RIGHT', 'UP', 'DOWN', 'LEFT'];
/** prep-time front / behind traits: move each target next to its source (turning the source if needed) */
export function placeLinks(m, ps, frontOf) {
  const gd = ps.gd || m.gd;
  for (const [srcUid, tgtUid] of ps._econLinks || []) {
    const s = ps.find(srcUid), t = ps.find(tgtUid);
    if (!s || !t || s.area !== 'board' || t.area !== 'board') continue;
    const lk = GN.traitsOf(gd, s.piece.id).link; if (!lk || lk.kind !== 'prep') continue;
    const [r, c] = s.key.split(',').map(Number);
    const order = [s.piece.dir || 'RIGHT', ...DIRS4.filter((d) => d !== (s.piece.dir || 'RIGHT'))];
    for (const d of order) {
      const [fr, fc] = frontOf(r, c, lk.side === 'behind' ? OPP[d] : d);
      if (fr < 9 || fr > 12 || fc < 2 || fc > 10) continue;
      const k = `${fr},${fc}`;
      const t2 = ps.find(tgtUid);
      if (t2.key !== k && !tryDo(() => ps.move(tgtUid, { area: 'board', row: fr, col: fc }, t2.piece.dir || 'RIGHT'))) continue;
      if ((ps.find(srcUid)?.piece.dir || 'RIGHT') !== d) tryDo(() => ps.move(srcUid, { area: 'board', row: r, col: c }, d));
      break;
    }
  }
}

// ---------------------------------------------------------------- readable description of a candidate (replay traces)
/** ECON_MORPHFEAT: an EQUIP candidate's 变形同构体 block in words (traces) */
function morphNote(gd, d) {
  const o = MORPH_OFF;
  if (d[o]) {
    const bs = BONDS.filter((_, i) => d[o + 12 + i]).map((b) => gd.bond?.(b)?.name || b).join('、');
    const how = [d[o + 2] ? '重复' : '新', d[o + 3] ? '' : '置灰', d[o + 5] ? '激活' : d[o + 6] ? '升阶' : d[o + 7] ? '加人' : '', d[o + 10] ? '同构体作废' : ''].filter(Boolean).join('，');
    return `（变形同构体 → ${bs}：${how}）`;
  }
  return d[o + 10] ? '（变形同构体作废）' : d[o + 11] ? '（变形同构体待配对）' : '';
}
export function describe(m, ps, c, extra = {}) {
  const gd = ps.gd || m.gd, a = c.act;
  const cn = (id) => (gd.chess(id)?.name || id) + (gd.isGolden(id) ? '★' : '');
  const inm = (id) => (gd.item(id)?.name || id) + (gd.item(id)?.isGolden ? '（进阶）' : '');
  const pc = (uid) => { const l = ps.find(uid); if (!l) return '?'; return l.piece.kind === 'item' ? inm(l.piece.id) : cn(l.piece.id); };
  switch (a.kind) {
    case 'end': return '结束休整';
    case 'skipOffer': return '放弃报价';
    case 'refresh': return ps.shop.freeRefreshes > 0 ? '刷新（免费）' : '刷新';
    case 'level': return `升级商店 → ${ps.shop.level + 1} 级（${Math.max(0, ps.shop.upgradePrice)} 资金）`;
    case 'freeze': return '锁店';
    case 'command': return `使用指令 ${a.effectId}`;
    case 'buy': { const s2 = ps.shop.slots[a.idx]; if (!s2) return '买 ?'; return s2.kind === 'chess' ? `买 ${cn(s2.id)}（${gd.tierOf?.(s2.id) ?? ''}阶，${ps.priceOf(s2)} 资金）` : `买装备 ${inm(s2.id)}（${ps.priceOf(s2)} 资金）`; }
    case 'sell': { const l = ps.find(a.uid); return `卖${l?.area === 'board' ? '场上的' : ''} ${pc(a.uid)}`; }
    case 'destroy': return `销毁 ${pc(a.uid)}`;
    case 'field': return `上场 ${pc(a.uid)}`;
    case 'bench': return `下场 ${pc(a.uid)}`;
    case 'equip': return `装备 ${pc(a.item)} → ${pc(a.target)}${MORPH ? morphNote(gd, c.dyn) : ''}`;
    case 'offer': { const s2 = ps.offers?.[0]?.slots?.[a.idx]; const src = ps.offers?.[0]?.source || ps.offers?.[0]?.label || ''; return `选报价 ${s2 ? (s2.kind === 'chess' ? cn(s2.id) : inm(s2.id)) : '?'}${src ? `（${src}）` : ''}`; }
    case 'card': { const k = extra.cards?.[a.idx]; return `选机变卡 ${k ? (k.kind === 'item' ? '装备 ' + inm(k.id) : (k.kind === 'bounty' ? '悬赏 ' : '') + (k.name || k.id || k.kind)) : '?'}`; }
    case 'link': return `目标 ${pc(a.source)} → ${pc(a.target)}`;
    case 'diy': return `选择自编 ${a.tier} 阶：${a.c.name}（${a.c.proto ? '原型，' : ''}${a.c.skillIndex + 1} 技能${a.c.uniEquipId ? '，模组 ' + a.c.uniEquipId : ''}）`;
    case 'diyStop': return `选择自编 ${a.tier} 阶：不再携带`;
    default: return a.kind;
  }
}
