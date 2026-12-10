// Battle-free 规程 rules shared by the training env (full/env_full.mjs) and the manual-play server (manual/preload.mjs),
// so both run exactly the same out-of-battle process (2026-11-29):
//   * normal battles are empty (no enemies, no LP lost) and end after 2 s; their own in-battle layer gains are off —
//     the estimate below replaces them (rates.json was measured from real battles, battle-start gains included)
//   * at the start of the next prep every operator that fought adds its estimated in-battle layers (gains.mjs: corpus +
//     the manual edits, deploy traits by 不屈's redeploys, skill traits by the chosen skill's rate, caps, cap raisers and
//     gifts to a target; only into bonds active in that battle; fractions carry over) and 乌萨斯 temp layers are
//     converted by 乌啾 / 折桠 (0.7 × the round's enemies × layers per kill, 烈夏's battle-start temp). Targets of
//     front / behind / around traits: ps._econLinks (the training model's pick) or the board geometry (manual play)
//   * 悬赏 (2026-11-29: battles are skipped): a picked enemy bounty stays registered for its battles as in the
//     game (its enemies never spawn and it never pays the game's own way); after every battle it is in effect it pays
//     coins at the next prep start (a round-3 bounty pays at the starts of rounds 4 and 5): picked in round ≤ 3 →
//     1 / 2 / 3 / 0 coins with 60 / 20 / 5 / 15 %; later → 1 / 3 / 0 coins with 60 / 20 / 10 % renormalised
//   * opts.forceBondGroup (training): every bot activates that core-bond group (0 = 第一组, i.e. 5 core bonds banned at
//     random); add-on bonds are banned at random by the game itself
//   * opts.noBotDiy (training): bots bring no 自选 roster, like the player seat (no DIY pieces in the shop or in rewards)
//   * opts.realBattles (ECON_REAL=1, 2026-12-01: train the economy with real battles now that the placement model
//     is good): the three battle-skip rules above (empty battles, estimated layers, bounty coins) are left out — normal
//     battles are the game's own (LP loss, in-battle layers, kill / perfect bounty coins, elimination); only forceBondGroup
//     and noBotDiy apply
// Only matches on 规程 data (config.version.id act3autochess@V3_1, or ECON_VERSION's, e.g. V3_1_1) are touched. Every change is logged per player in
// ps._econLog (shown by the manual panel).
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { BASE_VERSION, VERSION } from './version.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const { frontOf } = await import(pathToFileURL(`${REPO}/server/sim/dir.js`).href);
const { grantedBondsByMorph } = await import(pathToFileURL(`${REPO}/shared/plugins/rules.js`).href);
const G = await import(pathToFileURL(`${HERE}gains.mjs`).href);
export const BOUNTY_R3 = [[1, 0.60], [2, 0.20], [3, 0.05], [0, 0.15]];
export const BOUNTY_LATER = [[1, 0.60], [3, 0.20], [0, 0.10]];
const REGULATION = new Set([BASE_VERSION, VERSION]);
const bucket = (r) => (r <= 5 ? 0 : r <= 9 ? 1 : 2);
const enemiesOf = (wave) => (wave?.spawns || []).reduce((s, sp) => s + (sp.count || 1), 0);
export const isRegulation = (m) => REGULATION.has(m?.gd?.config?.version?.id || m?.gd?.raw?.config?.version?.id);

function draw(dist, u) {
  const z = dist.reduce((s, [, p]) => s + p, 0);
  let x = u * z;
  for (const [v, p] of dist) { x -= p; if (x <= 0) return v; }
  return dist[dist.length - 1][0];
}
function log(ps, msg) { (ps._econLog ??= []).push(msg); if (ps._econLog.length > 300) ps._econLog.splice(0, ps._econLog.length - 300); }

/** snapshot of what fought this battle: fielded chess, active bonds, 乌萨斯 temp-layer estimate and its converters */
function snapshot(m, ps, GAR) {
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
  const bounties = (ps.bounties || []).map((b) => ({ pick: b._econPick ?? m.round, name: b.card?.name || b.card?.effectId || '悬赏' }));
  const ops = [];
  for (const [key, p] of ps.board.entries()) {
    if (!p || p.kind !== 'chess') continue;
    const [r, c] = key.split(',').map(Number);
    ops.push({ uid: p.uid, id: p.id, tile: key, r, c, dir: p.dir || 'RIGHT', elite: !!gd.isGolden(p.id), bonds: [...new Set([...(gd.chess(p.id)?.bonds || []), ...grantedBondsByMorph(p.items || [], (id) => gd.item(id))])] });
  }
  const at = new Map(ops.map((o) => [o.tile, o]));
  const OPP = { UP: 'DOWN', DOWN: 'UP', LEFT: 'RIGHT', RIGHT: 'LEFT' };
  const links = new Map();
  for (const o of ops) {
    const lk = G.traitsOf(gd, o.id).link; if (!lk || lk.kind === 'prep') continue;
    let targets = [];
    if (ps._econLinks instanceof Map) { const t = ps._econLinks.get(o.uid); if (t != null && ops.some((x) => x.uid === t)) targets = [t]; }
    else if (lk.side === 'around') { for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) { if (!dr && !dc) continue; const x = at.get(`${o.r + dr},${o.c + dc}`); if (x) targets.push(x.uid); } }
    else { const [fr, fc] = frontOf(o.r, o.c, lk.side === 'behind' ? OPP[o.dir] : o.dir); const x = at.get(`${fr},${fc}`); if (x) targets.push(x.uid); }
    if (targets.length) links.set(o.uid, targets);
  }
  const indom = { active: !!ps.bonds?.indomShip?.active, layers: ps.bonds?.indomShip?.layers || 0 };
  return { round: m.round, board, active, ursusTemp, convertCap: cap, bounties, ops, links, indom };
}

/** the estimated in-battle layers of the last battle, added at this prep start */
function inject(ps, rng) {
  const snap = ps._econSnap; if (!snap) return;
  ps._econSnap = null;
  const acc = (ps._econAcc ??= {});
  const gains = {};
  const est = G.battleGains(ps.gd || ps.m?.gd, snap);
  for (const [b, v] of Object.entries(est.total)) {
    acc[b] = (acc[b] || 0) + v;
    const n = Math.floor(acc[b]);
    if (n > 0) { acc[b] -= n; const got = ps.addLayers(b, n, { requireActive: true, reason: 'est-battle' }); if (got) gains[b] = (gains[b] || 0) + got; }
  }
  const gdx = ps.gd || ps.m?.gd;
  const perOp = [...est.perOp.entries()].map(([uid, g]) => { const o = snap.ops.find((x) => x.uid === uid); return { name: (gdx?.chess(o?.id)?.name || o?.id) + (o?.elite ? '★' : ''), gains: Object.fromEntries(Object.entries(g).filter(([, v]) => v > 0).map(([b, v]) => [b, +v.toFixed(2)])) }; }).filter((x) => Object.keys(x.gains).length);
  let ursus = 0;
  if (snap.ursusTemp > 0 && snap.convertCap > 0) ursus = ps.addLayers('ursusShip', Math.floor(Math.min(snap.ursusTemp, snap.convertCap)), { requireActive: false, reason: 'est-ursus' }) || 0;
  let coins = 0;
  for (const b of snap.bounties || []) {
    const c = draw(b.pick <= 3 ? BOUNTY_R3 : BOUNTY_LATER, rng());
    if (c > 0) ps.addFunds(c, { reason: 'econ-bounty' });
    coins += c; ps._econBounty = (ps._econBounty || 0) + c;
    log(ps, `R${snap.round} 战斗中生效的悬赏「${b.name}」（第 ${b.pick} 回合选的）发放 ${c} 资金`);
  }
  ps._econLastGain = { round: snap.round, gains, perOp, deploys: +est.deploys.toFixed(2), links: [...snap.links.entries()].map(([s2, t]) => [snap.ops.find((x) => x.uid === s2)?.id, t.map((u) => snap.ops.find((x) => x.uid === u)?.id)]), ursus, ursusTemp: +snap.ursusTemp.toFixed(1), convertCap: snap.convertCap, bounty: coins };
  log(ps, `R${snap.round} 战斗后估计叠层：${Object.entries(gains).map(([b, n]) => `${b}+${n}`).join('，') || '无'}${ursus ? `；乌萨斯临时层转化 +${ursus}` : ''}`);
}

/**
 * Install the battle-free rules on the remake's classes.
 * @param {{ Match: any, PlayerState: any, garrisons: any[], rng?: () => number }} deps
 */
export function install({ Match, PlayerState, garrisons = null, rng = Math.random, forceBondGroup = null, noBotDiy = false, realBattles = false }) {
  if (Match.prototype._econRules) return;
  Match.prototype._econRules = true;
  // garrisons (特质) of the match's data, read lazily: a match host loads its version's data after this runs
  const garCache = new WeakMap();
  const GARof = (m) => {
    if (garrisons) return (garCache.get(garrisons) || (garCache.set(garrisons, new Map(garrisons.map((g) => [g.garrisonId, g]))), garCache.get(garrisons)));
    const raw = m.gd?.raw || {}; const list = Array.isArray(raw.garrisons) ? raw.garrisons : Object.values(raw.garrisons || {});
    if (!garCache.has(raw)) garCache.set(raw, new Map(list.map((g) => [g.garrisonId, g])));
    return garCache.get(raw);
  };
  if (!realBattles) installBattleSkip({ Match, PlayerState, GARof, rng });
  if (noBotDiy) {
    // the player brings no 自选 (DIY) roster: a bot gets none either (the game would synthesize one, whose pieces then show
    // up in the shop and in merge / command rewards — 凯尔希, 煌 …)
    const synth = PlayerState.prototype.synthesizeBotRoster;
    PlayerState.prototype.synthesizeBotRoster = function (...a) { return isRegulation(this.m) ? false : synth.apply(this, a); };
  }
  if (forceBondGroup != null) {
    const pick = Match.prototype.pickBondGroup;
    Match.prototype.pickBondGroup = function (ps, idx, revision) { return pick.call(this, ps, isRegulation(this) && ps?.isBot ? forceBondGroup : idx, revision); };
  }
}

/** the battle-skip part of install(): empty normal battles, estimated layers at the next prep start, bounty coins */
function installBattleSkip({ Match, PlayerState, GARof, rng }) {
  const normal = Match.prototype._normalOpts;
  Match.prototype._normalOpts = function (ps, o = {}) {
    const r = normal.call(this, ps, o);
    if (!isRegulation(this) || o.preview) return r;
    ps._econSnap = snapshot(this, ps, GARof(this));
    return { ...r, spawns: [], timeLimit: 2, flags: { ...r.flags, layerGainsEnabled: false } };
  };
  const start = PlayerState.prototype.startRound;
  PlayerState.prototype.startRound = function (...a) {
    const out = start.apply(this, a);
    if (isRegulation(this.m)) { try { inject(this, rng); } catch (e) { log(this, `注入叠层出错：${e?.message || e}`); } }
    return out;
  };
  const addBounty = Match.prototype.addBounty;
  Match.prototype.addBounty = function (ps, card) {
    const id = addBounty.call(this, ps, card);
    if (!isRegulation(this) || !id) return id;
    const b = (ps.bounties || []).find((x) => x.id === id);
    if (b) { b._econPick = this.round; b.card = { ...b.card, payout: 'kill' }; }      // no 'perfect' payout from the empty battle
    log(ps, `R${this.round} 选了悬赏「${card?.name || card?.effectId || card?.id || '?'}」，生效 ${b?.roundsLeft ?? '?'} 场战斗，每场战斗后下回合开始时发放`);
    return id;
  };
}
