// Cycle DPS table v2 (2026-11-29): every 规程 operator measured in the remake's battle sim against ONE immovable dummy
// with a leader's DEF / RES, at several ATK multipliers, so the score reads buffed damage straight from the sim instead of
// extrapolating with a formula (v1 backed an "effective per-hit ATK" out of two measurements; near the 5 % DEF floor that
// ratio exploded, e.g. 煌 ×144).
//   * dummy: hp 1e9, speed 0, 失衡免疫 (noDisplace — leaders cannot be displaced either; v1's dummies were knocked out of
//     range by 野鬃 / 山 and every other push skill, which then measured 0)
//   * the operator alone at (10,5) facing right; the dummy on the tile (own / front / two ahead) where the operator deals
//     the most damage at ×1 vs DEF 300 / RES 30
//   * ATK multiplier m applied as a persistent atkMul buff (the sim's final ×, after the additive percentages)
//   * dps = damage dealt from 30 s to 90 s / 60; aps = attacks / s and sps = skill activations / s from 30 s to 150 s (aps feeds the per-attack riders, sps the 萨尔贡 attack-speed stacks)
// Pairs: DEF 300 / RES 30 (the normaliser) and every leader's DEF / RES, plus each leader at 0.7 × DEF / 0.7 × RES
// (精准 at 3 members ignores 30 % of both). Also per operator: `weak` = the same at every leader with 弱点伤害 (the sim's
// weaknessRetype on each hit, without the item's ATK), and `aspd` = dps / attacks per s at ATK ×2 vs 300/30 with ASPD +0 /
// +100 / +250 (水灯心's returning weapon and skill-bound damage gain less than linear).
// usage: node measure_dps2.mjs <out.json> [shards=8]   (spawns `shards` child processes; child mode: --shard i/n)
// ECON_VERSION=act3autochess@V3_1_1: that version's data and loadout (version.mjs); out e.g. versions/v3_1_1/cycle_dps2.json
import fs from 'node:fs';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { VERSION, econPath } from './version.mjs';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const SELF = fileURLToPath(import.meta.url);
const MULTS = [1, 1.4, 2, 3, 4.5, 7];
const LEADERS = ['1000/25', '1100/60', '700/50', '500/50', '1030/20', '800/40', '600/30', '800/30', '1000/10', '1200/30'];
const PAIRS = ['300/30', ...LEADERS, ...LEADERS.map((k) => { const [d, r] = k.split('/').map(Number); return `${Math.round(0.7 * d)}/${Math.round(0.7 * r)}`; })];
const SPOTS = [[10, 5], [10, 6], [10, 7]];

const shardArg = process.argv.indexOf('--shard');
if (shardArg < 0) {
  // parent: spawn shards, merge
  const [OUT = 'cycle_dps2.json', N = String(Math.max(1, Math.min(8, os.cpus().length - 6)))] = process.argv.slice(2);
  const n = +N; const t0 = Date.now(); const parts = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const tmp = `${OUT}.part${i}`; parts.push(tmp);
    const p = spawn(process.execPath, [SELF, '--shard', `${i}/${n}`, tmp], { stdio: ['ignore', 'inherit', 'inherit'] });
    p.on('exit', (c) => (c === 0 ? res() : rej(new Error(`shard ${i} exit ${c}`))));
  })));
  const all = { mults: MULTS, pairs: PAIRS, leaders: LEADERS, aspds: [0, 100, 250], ops: {} };
  for (const f of parts) { Object.assign(all.ops, JSON.parse(fs.readFileSync(f, 'utf8'))); fs.unlinkSync(f); }
  fs.writeFileSync(OUT, JSON.stringify(all));
  const ops = Object.values(all.ops);
  const base = ops.filter((o) => !o.err).map((o) => o.t['300/30'][0]).sort((a, b) => a - b);
  console.log(`${ops.length} operators (${ops.filter((o) => o.err).length} failed) in ${((Date.now() - t0) / 1000) | 0} s → ${OUT}; median dps ×1 @300/30 ${base[base.length >> 1]}`);
  console.log('zero at ×1 @300/30:', ops.filter((o) => !o.err && !(o.t['300/30'][0] > 0)).map((o) => o.name + (o.golden ? '★' : '')).join(' '));
  process.exit(0);
}

const [si, sn] = process.argv[shardArg + 1].split('/').map(Number);
const OUT = process.argv[shardArg + 2];
process.argv.push('--version', VERSION);
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
const { getData } = await import(R('server/data.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const chess = data.chess;
// 自选 (DIY) slots: every tier-5 / tier-6 candidate as a bot fields it (PlayerDiy.synthesizeBotRoster: a prototype with
// its locked kit, an owned operator with skill 1 and no module), normal and elite → key diy:<tier>:<charId>:<0|1>
const { diyPool, isPrototypePick } = await import(R('shared/diy.js'));
const { KITTED_CHARS } = await import(R('server/sim/content/kits/index.js'));
const diyKeys = [];
for (const tier of [5, 6]) for (const charId of diyPool(tier, { data, kitted: KITTED_CHARS })) for (const e of [0, 1]) diyKeys.push(`diy:${tier}:${charId}:${e}`);
// the chosen skill / module per operator (manual panel → loadout.json): normal chess fight with them, elites also with the module
const LOADOUT = (() => { try { return JSON.parse(fs.readFileSync(econPath('loadout.json'), 'utf8')); } catch { return {}; } })();
const withLoadout = (id, u) => {
  const rec = data.chess[id]; if (!rec) return u;
  const lo = LOADOUT[rec.baseId || id]; if (!lo) return u;
  return { ...u, skillIndex: lo.skill, ...(rec.isGolden && lo.module ? { moduleId: lo.module } : {}) };
};
const unitOf = (key) => {
  if (!key.startsWith('diy:')) return withLoadout(key, { chessId: key, row: 10, col: 5 });
  const [, tier, charId, e] = key.split(':');
  return { diy: { slot: +tier, charId, ...(isPrototypePick(data, +tier, charId) ? {} : { skillIndex: 0, uniEquipId: null }) }, elite: e === '1', row: 10, col: 5 };
};
const ids = [...Object.keys(chess).filter((id) => chess[id].visible !== false && !chess[id].isHidden).sort(), ...diyKeys].filter((_, i) => i % sn === si);

const { weaknessRetype } = await import(R('server/sim/content/items/battle.js'));
const ASPDS = [0, 100, 250];

function measure(id, pair, m, spot, withCounts, { weak = false, aspd = 0 } = {}) {
  const [def, res] = pair.split('/').map(Number);
  const dummy = enemyRec({ key: 'enemy_dps_dummy', hp: 1e9, speed: 0, def, res, blockCnt: 1, mass: 99 });
  const h = makeBattle({ defs: { enemies: { enemy_dps_dummy: dummy } }, content: 'full', timeLimit: 300, autoFinish: false, seed: 7,
    units: [unitOf(id)], enemies: [{ key: 'enemy_dps_dummy', pos: spot }] });
  h.step(1);
  for (const e of h.b.enemies) h.b.addBuff(e, { key: 'meas:pin', flags: { noDisplace: true }, persist: true });
  const u = h.unit(1);
  if (u && m !== 1) h.b.addBuff(u, { key: 'meas:atk', mods: { atkMul: m }, persist: true, allowDead: true });
  if (u && aspd) h.b.addBuff(u, { key: 'meas:aspd', mods: { aspd }, persist: true, allowDead: true });
  // 弱点伤害 (双模机械臂 / 以己之长): each hit takes the damage type the target resists less — the sim's own weaknessRetype
  if (u && weak) h.b.on('hit', (c) => { if (c.source === u && c.target && c.target.side === 'enemy') weaknessRetype(c.dmg, u, c.target); }, { priority: 5 });
  const dealt = () => { const r = h.result(); const pp = r?.perPlayer?.p1 || Object.values(r?.perPlayer || {})[0]; return Number(pp?.damageDealt) || 0; };
  h.run(30); const d30 = dealt(); const a30 = h.hooksOf('attack').length; const s30 = h.hooksOf('skillStart').length;
  h.run(60); const d90 = dealt();
  const out = { dps: +((d90 - d30) / 60).toFixed(1) };
  if (withCounts) { h.run(60); out.aps = +((h.hooksOf('attack').length - a30) / 120).toFixed(3); out.sps = +((h.hooksOf('skillStart').length - s30) / 120).toFixed(4); }
  return out;
}

const res = {};
for (const id of ids) {
  const rec = chess[id] || { name: id, isGolden: id.endsWith(':1'), tier: +id.split(':')[1], profession: null, dmgType: null };
  try {
    // pick the dummy tile once (×1 vs 300/30)
    let best = null;
    for (const spot of SPOTS) { const r = measure(id, '300/30', 1, spot, true); if (!best || r.dps > best.r.dps) best = { spot, r }; if (r.dps > 0 && spot === SPOTS[0]) { /* still compare */ } }
    const t = {};
    for (const pair of PAIRS) t[pair] = MULTS.map((m) => (pair === '300/30' && m === 1 ? best.r.dps : measure(id, pair, m, best.spot, false).dps));
    // weak-point damage at every leader's DEF / RES
    const weak = {};
    for (const pair of LEADERS) weak[pair] = MULTS.map((m) => measure(id, pair, m, best.spot, false, { weak: true }).dps);
    // attack-speed response at ATK ×2 vs DEF 300 / RES 30: dps and attacks / s at ASPD +0 / +100 / +250 (a weapon that must fly
    // back, skill-bound damage etc. gain less than (100 + aspd) / 100)
    const asp = ASPDS.map((a) => measure(id, '300/30', 2, best.spot, true, { aspd: a }));
    res[id] = { name: rec.name, golden: !!rec.isGolden, tier: rec.tier, prof: rec.profession, dmgType: rec.dmgType, spot: best.spot, aps: best.r.aps, sps: best.r.sps, t, weak,
      aspd: { levels: ASPDS, dps: asp.map((x) => x.dps), aps: asp.map((x) => x.aps) } };
  } catch (e) { res[id] = { name: rec.name, golden: !!rec.isGolden, err: String(e?.message || e).slice(0, 160) }; }
}
fs.writeFileSync(OUT, JSON.stringify(res));
