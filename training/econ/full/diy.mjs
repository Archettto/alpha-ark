// 选择自编 for the AI seat (ECON_DIY=1, 2026-12-02: a 自选 operator reaches the shop only when it is brought at
// 选择自编, and once brought it dilutes its tier's shop rolls, can come from the promotion reward one level earlier and
// from random grants — so bringing is a real trade-off the policy should learn). Without ECON_DIY the training seat brings
// nothing (rules.mjs noBotDiy), as before.
//
// The pool config (ECON_DIY_POOL, 2026-12-02: for now the 自选编队 offers two choices only — 莫菲丝 S3 and 赤刃明霄陈
// S3, each with her one module; the model decides each match whether to bring each and in which tier slot):
//   * unset → econ/full/diy_pool.json (DEFAULT_POOL_FILE): the documented choice for training, so every
//     ECON_DIY=1 launcher and the Rust table export below get it without a new variable;
//   * ECON_DIY_POOL=all → the whole pool the game offers (below; the behaviour of 7e41bc2);
//   * ECON_DIY_POOL=<file.json> → that file (a path relative to the working directory, else to this directory).
//   File: { "pool": [ { "charId": "char_4152_morphs", "skill": 3, "module": "uniequip_002_morphs" }, … ] } — `skill` 1-based
//   as the game shows it (S1–S3; `skillIndex` 0-based instead is accepted too), `module` a uniEquipId of the operator's elite
//   form at the slot's stage, "default" (the roster UI's default below) or null (none); optional `tiers` ([5, 6] by default).
//   A prototype entry takes its locked skill / module (`skill` / `module` ignored). An entry is a candidate of a tier only when
//   the game offers that operator there (diyPool with the kit registry); an entry the game offers in none of its tiers, an
//   unknown skill or a module the form does not have is an error (no silent drop). The rest of the rules are unchanged: the
//   tier's cap (2), an owned operator fills one slot in all, greyed bonds (bondsExclude) are not offered, STOP is always there.
//
// The whole pool (what the game offers a player at 规程's CUSTOM_CHECK; shared/diy.js diyPool with the kit registry):
//   * per tier (5, 6): the prototypes of that tier (shared/diy.js lockedSelection: skill and module as the game locks them)
//     and the owned 6★ (diy.ownedPool: the excluded operators are not in it) that have a kit (莫菲丝 has one since Stronghold-Protocol §37.415);
//   * an owned operator comes with each of its skills (0–2); its module is the first one the game's roster UI offers
//     (public/js/ui/diyModel.js defaultPick: the elite form's modules minus the other-mode ones, shared/diy.js
//     isDiyModule) [ASSUMED: a human would usually keep the UI's default module];
//   * a pick whose record the match excludes (GameData.bondsExclude: every core bond — else every bond — greyed) is not
//     offered, like the greyed cards of the game's 选择自编 screen.
// The decision (Match._diyChoice of the AI seat, so phases.js enterCustomCheck → _applyDiyBring runs the game's own path):
// tier 5 first, then tier 6; each step the policy picks one (operator, skill) for the tier's next slot or stops that tier
// (STOP), up to the tier's cap (config diyBringLimits: 2). The two picks of a tier differ; an owned operator fills one
// slot in all; a prototype may fill a tier-5 and a tier-6 slot. The picks go through PlayerState.setDiy (allowBot, the
// same call synthesizeBotRoster makes) onto the tier's first slot ids, and the slot list is the bring — the stock, the
// shop rolls, the promotion reward and the random grants then treat them as for a human who brought them.
// The step comes after the core group (INFO_CHECK), the strategy draft (BAND_DRAFT) and the match's greyed bonds, which
// the observation carries (cands.encodeBans) together with this module's block (encodeDiy).
//
// Candidates (cands.mjs layout): t = T.DIY (12, one past the vocab's types), A = the vocab id of the slot the pick would
// take (STOP: 0), Y = cands.diyHashY(charId:skill) (a weak identity; STOP: its own bucket cands.Y_DIY_STOP = 5, which no
// 机变 card uses — rl/widen_diy.py sets that row to start the policy at a chosen bring rate), dyn (48):
//   0 tier 5 · 1 tier 6 · 2 ranged · 3 melee · 4 medic / heal · 5 arts · 6 phys · 7 prototype
//   8 skill index / 2 · 9 SP cost / 60 · 10 initial SP / 60 · 11 duration / 30 (≤ 1) · 12 atk_scale / 5 · 13 TAB dps (lg,
//     diy:<tier>:<charId>:0 at 300/30) · 14 elite max HP / 5000 · 15 elite ATK / 1000
//   16 + i  bond i of cands.BONDS: 1 live this match, −1 greyed
//   42 STOP · 43 picks of this tier so far / cap · 44 picks so far / 4 · 45 has a module · 46 SP recovers over time ·
//   47 greyed bonds / 2   (ECON_MORPHFEAT=1: cands.MORPH_DYN more columns, always 0 here; the Rust table export keeps the 48)
// Observation block (encodeDiy, DIY_OBS = 62 columns after the ban block; a widened net has them, rl/widen_diy.py):
//   0 bring step · 1 deciding tier 5 · 2 deciding tier 6 · 3 brought tier 5 / 2 · 4 brought tier 6 / 2 · 5 tier-5 stock
//   left / cap · 6 tier-6 stock left / cap · 7 brought prototypes / 4 · 8 a tier-5 piece in the shop's draws now (调度中心
//   ≥ 5, copies left) · 9 tier 6 likewise · 10–35 bonds of the brought tier-5 operators (count / 2) · 36–61 tier 6
import { pathToFileURL, fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';
import { T, BONDS, DYN, DYN_BASE, diyHashY, Y_DIY_STOP, tabLg } from './cands.mjs';

export const DIY_OBS = 62;
/** The default pool (unset ECON_DIY_POOL; first version): 莫菲丝 S3 + 赤刃明霄陈 S3, each with her one module. */
export const DEFAULT_POOL_FILE = fileURLToPath(new URL('./diy_pool.json', import.meta.url));

/**
 * The pool config named by `spec` (ECON_DIY_POOL): null = the whole pool ('all'); unset / '' = DEFAULT_POOL_FILE; else a
 * file. Returns { file, entries: [{ charId, skillIndex|null, module: string|null|'default', tiers }] } or null.
 */
export function loadPoolConfig(spec = process.env.ECON_DIY_POOL) {
  if (spec != null && String(spec).trim().toLowerCase() === 'all') return null;
  let file = spec != null && String(spec).trim() !== '' ? String(spec).trim() : DEFAULT_POOL_FILE;
  if (!path.isAbsolute(file) && !fs.existsSync(file)) file = fileURLToPath(new URL(`./${file}`, import.meta.url));
  const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  const list = Array.isArray(raw) ? raw : raw.pool;
  if (!Array.isArray(list) || !list.length) throw new Error(`ECON_DIY_POOL ${file}: no "pool" entries`);
  const entries = list.map((e, i) => {
    if (!e || typeof e.charId !== 'string') throw new Error(`ECON_DIY_POOL ${file}: entry ${i} has no charId`);
    const skillIndex = Number.isInteger(e.skillIndex) ? e.skillIndex : Number.isInteger(e.skill) ? e.skill - 1 : null;
    if (skillIndex != null && !(skillIndex >= 0 && skillIndex <= 2)) throw new Error(`ECON_DIY_POOL ${file}: ${e.charId} skill ${e.skill ?? e.skillIndex} (S1–S3)`);
    const module = e.module === undefined || e.module === 'default' ? 'default' : (e.module === 'none' ? null : e.module);
    const tiers = Array.isArray(e.tiers) && e.tiers.length ? e.tiers.map(Number) : [...DIY_TIERS];
    return { charId: e.charId, skillIndex, module, tiers };
  });
  return { file, entries };
}
export const DIY_TIERS = [5, 6];
/**
 * ECON_DIY_TIERS=<comma list> (stronghold-rs 9f87549): bring() offers only
 * these tiers; unset = every tier. A left-out tier gets no decision, as a full one.
 */
const TIERS_ON = (() => {
  const v = (process.env.ECON_DIY_TIERS || '').trim();
  if (!v) return null;
  const l = v.split(',').map((x) => Number(x.trim()));
  if (l.some((x) => !Number.isInteger(x))) throw new Error(`ECON_DIY_TIERS=${v}: comma list of tiers`);
  return l;
})();
export const tierOn = (tier) => !TIERS_ON || TIERS_ON.includes(tier);
const BI = new Map(BONDS.map((b, i) => [b, i]));
const MISC = 2 * 8 + BONDS.length;   // 42

/**
 * Per-worker DIY tables of one data version (raw game data: getData()).
 * @param {{ REPO: string, data: any }} deps
 */
export async function makeDiy({ REPO, data, pool = loadPoolConfig() }) {
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  const SD = await import(R('shared/diy.js'));
  const { unitForm } = await import(R('shared/standIn.js'));
  const { KITTED_CHARS } = await import(R('server/sim/content/kits/index.js'));
  const { checkDiyBring } = await import(R('shared/diyBring.js'));
  const slotIds = SD.diySlotIds(data);
  const tiers = {};
  for (const tier of DIY_TIERS) {
    const slots = slotIds.filter((id) => SD.diySlot(id, data)?.tier === tier);
    const s0 = slots[0]; const slot = SD.diySlot(s0, data);
    const list = [];
    const offered = slot ? SD.diyPool(tier, { data, kitted: KITTED_CHARS }) : [];
    // the configured entries of this tier (the game must offer the operator here), else every operator the game offers
    const wanted = pool ? pool.entries.filter((x) => x.tiers.includes(tier) && offered.includes(x.charId)) : offered.map((charId) => ({ charId, skillIndex: null, module: 'default' }));
    for (const want of wanted) {
      const charId = want.charId;
      const proto = SD.isPrototypePick(data, tier, charId);
      const el = !proto && slot.golden ? unitForm(data.backups, charId, slot.golden.status) : null;
      const uiMod = (el?.modules || []).filter(SD.isDiyModule)[0]?.uniEquipId ?? null;   // [ASSUMED] the roster UI's default module
      let picks;
      if (proto) picks = [{ charId }];                                   // its locked skill / module (lockedSelection)
      else {
        const mod = want.module === 'default' ? uiMod : want.module;
        if (pool && mod && !(el?.modules || []).some((m) => m.uniEquipId === mod && SD.isDiyModule(m))) throw new Error(`ECON_DIY_POOL ${pool.file}: ${charId} has no module ${mod} at tier ${tier}`);
        picks = (want.skillIndex != null ? [want.skillIndex] : [0, 1, 2]).map((k) => ({ charId, skillIndex: k, uniEquipId: mod }));
      }
      for (let pick of picks) {
        let n = null, e = null;
        const compose = (p) => { try { n = SD.diyRecord(s0, p, { data }); e = SD.diyRecord(s0, p, { data, elite: true }); } catch { n = e = null; } return n && e; };
        const ok = compose(pick);
        if (pool && !ok) throw new Error(`ECON_DIY_POOL ${pool.file}: ${charId} S${(pick.skillIndex ?? 0) + 1} ${pick.uniEquipId ?? 'no module'} is no legal pick of ${s0}`);
        if (!ok && !proto && pick.uniEquipId) { pick = { ...pick, uniEquipId: null }; if (!compose(pick)) continue; } else if (!ok) continue;
        const sk = e.skill || n.skill || {};
        const st = e.stats || {};
        const f = new Float32Array(DYN);
        f[tier === 5 ? 0 : 1] = 1;
        const pos = String(n.position || '').toUpperCase(); f[2] = pos === 'RANGED' ? 1 : 0; f[3] = pos === 'MELEE' ? 1 : 0;
        f[4] = n.profession === 'MEDIC' || n.dmgType === 'heal' ? 1 : 0; f[5] = n.dmgType === 'arts' ? 1 : 0; f[6] = n.dmgType === 'phys' ? 1 : 0; f[7] = proto ? 1 : 0;
        f[8] = (sk.index ?? 0) / 2; f[9] = (Number(sk.spCost) || 0) / 60; f[10] = (Number(sk.initSp) || 0) / 60; f[11] = Math.min(1, Math.max(0, Number(sk.duration) || 0) / 30);
        f[12] = (Number(sk.bb?.atk_scale) || 0) / 5; f[13] = tabLg(`diy:${tier}:${charId}:0`); f[14] = (st.maxHp || 0) / 5000; f[15] = (st.atk || 0) / 1000;
        f[MISC + 3] = e.module?.id ? 1 : 0; f[MISC + 4] = sk.spType === 'INCREASE_WITH_TIME' ? 1 : 0;
        const skillIndex = sk.index ?? pick.skillIndex ?? 0;
        list.push({ tier, charId, proto, pick, skillIndex, uniEquipId: e.module?.id ?? null, name: n.name, bonds: [...(n.bonds || [])], rec: n, f, Y: diyHashY(`${charId}:${skillIndex}`) });
      }
    }
    tiers[tier] = { slots, cands: list };
  }
  if (pool) {
    // every entry must be offered in at least one of its tiers (else it is a typo, a kit-less or excluded operator)
    for (const x of pool.entries) if (!x.tiers.some((t) => tiers[t]?.cands.some((c) => c.charId === x.charId))) throw new Error(`ECON_DIY_POOL ${pool.file}: ${x.charId} is offered in none of the tiers ${x.tiers.join('/')} of ${data.config?.version?.id ?? 'this data'}`);
  }

  /** the brought picks' summary for the observation (decision state or the seat's roster) */
  function summary(picks) {
    const s = { n: { 5: 0, 6: 0 }, protos: 0, bonds: { 5: new Float32Array(BONDS.length), 6: new Float32Array(BONDS.length) } };
    for (const p of picks) { s.n[p.tier]++; if (p.proto) s.protos++; for (const b of p.bonds) if (BI.has(b)) s.bonds[p.tier][BI.get(b)] += 0.5; }
    return s;
  }

  /**
   * The observation block (DIY_OBS columns at `off`). `st`: the bring step in progress (null after it).
   */
  function encode(m, ps, st, out, off) {
    let sm;
    if (st) sm = summary(st.picks);
    else {
      // the policy's bring, else (teacher mode) the roster the game's bot brought
      ps._econDiySum ??= summary(ps._econDiyPicks || (ps.diyBring || []).filter((id) => ps.diy?.[id]).map((id) => { const r = ps._diyRecords.get(id); return { tier: r?.tier, proto: !!r?.diyProto, bonds: r?.bonds || [] }; }));
      sm = ps._econDiySum;
    }
    if (st) { out[off] = 1; out[off + (st.tier === 5 ? 1 : 2)] = 1; }
    out[off + 3] = sm.n[5] / 2; out[off + 4] = sm.n[6] / 2;
    const ent = ps.diyStock?.entries;
    if (ent && ent.size) {
      const cap = { 5: 0, 6: 0 }, left = { 5: 0, 6: 0 }, open = { 5: 0, 6: 0 };
      for (const [, e] of ent) { if (!(e.tier in cap)) continue; cap[e.tier] += e.cap; left[e.tier] += Math.max(0, e.left); if (e.left > 0 && ps.shop.level >= e.shopLevel) open[e.tier] = 1; }
      out[off + 5] = cap[5] ? left[5] / cap[5] : 0; out[off + 6] = cap[6] ? left[6] / cap[6] : 0;
      out[off + 8] = open[5]; out[off + 9] = open[6];
    }
    out[off + 7] = sm.protos / 4;
    out.set(sm.bonds[5], off + 10); out.set(sm.bonds[6], off + 10 + BONDS.length);
  }

  /** the candidates of one bring step: every legal (operator, skill) for the tier's next slot, then STOP (alone when the
   *  tier is full or has nothing left to bring) */
  function candidates(m, ps, V, st) {
    const gd = m.gd; const t = tiers[st.tier];
    const inTier = st.picks.filter((p) => p.tier === st.tier);
    const cap = st.limits[st.tier] ?? 0;
    const out = [];
    const stop = { t: T.DIY, A: 0, B: 0, I: 0, Y: Y_DIY_STOP, dyn: new Float32Array(DYN), act: { kind: 'diyStop', tier: st.tier } };
    stop.dyn[st.tier === 5 ? 0 : 1] = 1; stop.dyn[MISC] = 1; stop.dyn[MISC + 1] = inTier.length / Math.max(1, cap); stop.dyn[MISC + 2] = st.picks.length / 4;
    const slotId = t?.slots[inTier.length];
    if (slotId && inTier.length < cap) {
      const A = V.chessIdx.get(slotId) || 0;
      const sameTier = new Set(inTier.map((p) => p.charId));
      for (const c of t.cands) {
        if (sameTier.has(c.charId) || (!c.proto && st.usedOwned.has(c.charId))) continue;
        if (gd.bondsExclude(c.rec, st.off)) continue;
        const d = new Float32Array(c.f);
        let grey = 0;
        for (const b of c.bonds) { const i = BI.get(b); if (i == null) continue; if (st.off.has(b)) { d[16 + i] = -1; grey++; } else d[16 + i] = 1; }
        d[MISC + 1] = stop.dyn[MISC + 1]; d[MISC + 2] = stop.dyn[MISC + 2]; d[MISC + 5] = grey / 2;
        out.push({ t: T.DIY, A, B: 0, I: 0, Y: c.Y, dyn: d, act: { kind: 'diy', tier: st.tier, slotId, c } });
      }
    }
    out.push(stop);
    return out;
  }

  /**
   * The AI seat's bring (Match._diyChoice): `choose(st, cands)` returns the index of the chosen candidate. The picks are
   * written with setDiy (allowBot) and the slot ids returned for phases.js _applyDiyBring.
   * @returns {{ slots: string[], rec: any }}
   */
  function bring(m, ps, V, choose) {
    const limits = m.gd.diyBringLimits || {};
    const off = new Set([...(m.disabledBonds || []), ...(m.staticInactiveBonds || [])]);
    const st = { tier: 5, picks: [], usedOwned: new Set(), off, limits };
    const steps = [];
    for (const tier of DIY_TIERS) {
      if (!tierOn(tier)) continue;                                       // ECON_DIY_TIERS
      st.tier = tier;
      for (;;) {
        const cands = candidates(m, ps, V, st);
        if (cands.length === 1) break;                                   // the tier is full or has nothing to bring: no decision
        const k = choose(st, cands);
        const a = cands[k].act;
        steps.push(cands.length);
        if (a.kind !== 'diy') break;
        st.picks.push({ tier, slotId: a.slotId, charId: a.c.charId, proto: a.c.proto, pick: a.c.pick, skillIndex: a.c.skillIndex, uniEquipId: a.c.uniEquipId, bonds: a.c.bonds });
        if (!a.c.proto) st.usedOwned.add(a.c.charId);
      }
    }
    const picks = Object.fromEntries(st.picks.map((p) => [p.slotId, p.pick]));
    const slots = slotIds.filter((id) => id in picks);
    if (slots.length) {
      if (!ps.setDiy(picks, { allowBot: true })) throw new Error(`setDiy refused the AI seat's 自选 picks ${JSON.stringify(picks)}`);
      const chk = checkDiyBring(slots, { roster: ps.diy || {}, banned: m._diyBannedSlots(ps), limits, tierOf: (id) => SD.diySlot(id, data)?.tier ?? null });
      if (!chk.ok) throw new Error(`选择自编 refused the AI seat's bring ${JSON.stringify(slots)}: ${chk.detail}`);
    }
    ps._econDiyPicks = st.picks; ps._econDiySum = null;
    const rec = { picks: st.picks.map((p) => [p.tier, p.charId, p.skillIndex, p.uniEquipId, p.slotId]), steps };
    return { slots, rec };
  }

  return { tiers, encode, candidates, bring, size: DIY_OBS, SD, pool: pool ? pool.file : 'all' };
}

// node diy.mjs --version <data version> <out.json>  (ECON_VERSION the same; ECON_DIY_POOL as the env: unset = the default
// pool file, all = the whole pool): the pool table of that version — per tier the
// slot ids and every (operator, skill) candidate with its pick, module, bonds, the static part of its 48 dyn features and
// its Y — so the Rust port (stronghold-rs) can read the bring candidates instead of composing 自选 records itself.
if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
  const out = process.argv.slice(2).find((a, i, all) => !a.startsWith('--') && all[i - 1] !== '--version');
  await import(pathToFileURL(`${REPO}/tools/versions/runtime.mjs`).href);
  const { getData } = await import(pathToFileURL(`${REPO}/server/data.js`).href);
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const D = await makeDiy({ REPO, data });
  const tiers = Object.fromEntries(Object.entries(D.tiers).map(([t, v]) => [t, { slots: v.slots, cands: v.cands.map((c) => ({ charId: c.charId, name: c.name, proto: c.proto, pick: c.pick, skillIndex: c.skillIndex, uniEquipId: c.uniEquipId, bonds: c.bonds, Y: c.Y, f: [...c.f].slice(0, DYN_BASE) })) }]));
  const json = JSON.stringify({ version: data.config?.version?.id, pool: D.pool === 'all' ? 'all' : path.basename(D.pool), T_DIY: T.DIY, Y_DIY_STOP, DIY_OBS, limits: data.config?.diyBringLimits ?? null, tiers });
  if (out) (await import('node:fs')).writeFileSync(out, json); else process.stdout.write(json + '\n');
  if (out) console.error(`${out}: tier 5 ${tiers[5]?.cands.length} candidates, tier 6 ${tiers[6]?.cands.length}`);
}
