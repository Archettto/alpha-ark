// Per-operator bond-zone measurement (2026-11-29): for every operator, every bond that can buff it
// (its own bonds; 3 精准 for RANGED operators; 绝技 for elites; the all-operator parts of 突袭 / 迅捷 / 不屈) at tier 1 and
// tier 2 and layers L ∈ LAYERS, one solo battle in the remake's sim against one immovable dummy (DEF 300 / RES 30), and read
// the zones straight from the unit, averaged over 0–90 s (sampled every second):
//   atk   = mean final ATK / the same without the bond     (ATK zone, 直接乘算 — summed with the operator's own ATK%)
//   aspd  = mean ASPD − the same without the bond          (ASPD zone)
//   main  = damage without bond riders / the same without the bond → the DAMAGE zone is what is left after ATK and ASPD
//   rider = bond-tagged damage (附带 / 持续 / 真伤) per second ÷ mean ATK, split by damage type (EXTRA zone)
//   pen   = DEF / RES ignored (3 精准)
// The baseline run (no bonds) also records how much of the time the dummy is cold / frozen (谢拉格's bonus needs it) and
// the damage split. score.mjs turns these into each operator's formula: ATK% summed across bonds, ASPD summed, DAMAGE
// multiplied, riders added.
// usage: node measure_zones.mjs <out.json> [shards]      (child: --shard i/n <part.json>)
// ECON_VERSION=act3autochess@V3_1_1: that version's data, cycle_dps2.json and loadout (version.mjs); out e.g. versions/v3_1_1/zones.json
import fs from 'node:fs';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { VERSION, econPath } from './version.mjs';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const SELF = fileURLToPath(import.meta.url);
const LAYERS = [0, 30, 60, 100, 150, 200, 300];
const GLOBAL = ['raidShip', 'swiftShip', 'indomShip'];          // all-operator parts at high layers / tier 2
const SKIP = new Set(['steadShip', 'deputShip', 'emptyShip', 'visionShip', 'miracleShip', 'investShip', 'maniShip']);   // no damage zone (survival / economy) or multi-only

const shardArg = process.argv.indexOf('--shard');
if (shardArg < 0) {
  const [OUT = 'zones.json', N = '6'] = process.argv.slice(2);
  const n = +N; const t0 = Date.now(); const parts = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const tmp = `${OUT}.part${i}`; parts.push(tmp);
    const p = spawn(process.execPath, [SELF, '--shard', `${i}/${n}`, tmp], { stdio: ['ignore', 'inherit', 'inherit'] });
    p.on('exit', (c) => (c === 0 ? res() : rej(new Error(`shard ${i} exit ${c}`))));
  })));
  const all = { layers: LAYERS, ops: {} };
  for (const f of parts) { Object.assign(all.ops, JSON.parse(fs.readFileSync(f, 'utf8'))); fs.unlinkSync(f); }
  fs.writeFileSync(OUT, JSON.stringify(all));
  const ops = Object.values(all.ops);
  console.log(`${ops.length} operators, ${ops.filter((o) => o.err).length} failed, ${ops.reduce((s, o) => s + Object.keys(o.bonds || {}).length, 0)} operator-bond pairs in ${((Date.now() - t0) / 1000) | 0} s → ${OUT}`);
  process.exit(0);
}

const [si, sn] = process.argv[shardArg + 1].split('/').map(Number);
const OUT = process.argv[shardArg + 2];
process.argv.push('--version', VERSION);
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
const { getData } = await import(R('server/data.js'));
const { diyPool, isPrototypePick } = await import(R('shared/diy.js'));
const { KITTED_CHARS } = await import(R('server/sim/content/kits/index.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const chess = data.chess;
const BONDS = Object.fromEntries((Array.isArray(data.bonds) ? data.bonds : Object.values(data.bonds || {})).map((b) => [b.bondId, b]));
const TAB = JSON.parse(fs.readFileSync(econPath('cycle_dps2.json'), 'utf8'));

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
const dummy = enemyRec({ key: 'zd', hp: 1e9, speed: 0, def: 300, res: 30, blockCnt: 1, mass: 99 });

function run(id, spot, bonds) {
  const h = makeBattle({ defs: { enemies: { zd: dummy } }, content: 'full', timeLimit: 300, autoFinish: false, seed: 7, bonds,
    units: [unitOf(id)], enemies: [{ key: 'zd', pos: spot }], flags: { layerGainsEnabled: false } });
  h.step(1);
  for (const e of h.b.enemies) h.b.addBuff(e, { key: 'z:pin', flags: { noDisplace: true }, persist: true });
  const u = h.unit(1); const e = h.b.enemies[0];
  const acc = { main: 0, rider: {} };
  h.b.on('damaged', (c) => {
    const cr = c.credit || c.source; if (!cr || cr.side !== 'ally') return;
    const tags = c.dmg?.tags || [];
    const bond = tags.find((t) => t.startsWith('bond:'));
    if (bond) { const k = `${c.type}|${bond}`; acc.rider[k] = (acc.rider[k] || 0) + (c.amount || 0); } else acc.main += c.amount || 0;
  }, { priority: -2000 });
  let atk = 0, aspd = 0, amp = 0, pen = 0, cold = 0, n = 0;
  for (let t = 0; t < 90; t++) {
    h.run(1);
    if (u && u.s) { atk += u.s.atk; aspd += u.s.aspd; amp += (u.s.dmgDealtMul || 1); pen += (u.s.defIgnorePct || 0); n++; }
    if (e && e.s && (e.s.flags?.cold || e.s.flags?.freeze)) cold++;
  }
  return { atk: atk / Math.max(1, n), aspd: aspd / Math.max(1, n), amp: amp / Math.max(1, n), pen: pen / Math.max(1, n), cold: cold / 90,
    main: acc.main / 90, rider: Object.fromEntries(Object.entries(acc.rider).map(([k, v]) => [k, v / 90])), def: u?.def };
}

const res = {};
for (const id of ids) {
  const rec = chess[id];
  try {
    const spot = TAB.ops[id]?.spot || [10, 5];
    const base = run(id, spot, {});
    const def = base.def || rec || {};
    const own = (def.bonds || rec?.bonds || []).filter((b) => BONDS[b] && !SKIP.has(b));
    const ranged = String(def.position || rec?.position || '').toUpperCase() === 'RANGED';
    const elite = id.endsWith(':1') || !!rec?.isGolden;
    const list = [...new Set([...own, ...(ranged ? ['preciShip'] : []), ...(elite ? ['suntShip'] : []), ...GLOBAL])];
    const out = { name: rec?.name || def.name || id, golden: elite, ranged, own, base: { atk: +base.atk.toFixed(1), aspd: +base.aspd.toFixed(1), amp: +base.amp.toFixed(3), main: +base.main.toFixed(1), cold: +base.cold.toFixed(3) }, bonds: {} };
    for (const b of list) {
      const th = BONDS[b].thresholds || [BONDS[b].activeCount || 1];
      const tiers = {};
      for (let ti = 0; ti < Math.min(2, th.length); ti++) {
        const rows = [];
        for (const L of LAYERS) {
          const r = run(id, spot, { [b]: { count: th[ti], active: true, tier: ti + 1, layers: L } });
          rows.push({ L, atk: +(base.atk > 0 ? r.atk / base.atk : 1).toFixed(4), aspd: +(r.aspd - base.aspd).toFixed(2), ampStat: +(r.amp / Math.max(1e-9, base.amp)).toFixed(4), pen: +r.pen.toFixed(3),
            main: +(base.main > 0 ? r.main / base.main : 0).toFixed(4), mainAbs: +r.main.toFixed(1), rider: Object.fromEntries(Object.entries(r.rider).map(([k, v]) => [k, +(r.atk > 0 ? v / r.atk : 0).toFixed(4)])) });
        }
        tiers[ti + 1] = rows;
      }
      out.bonds[b] = tiers;
    }
    res[id] = out;
  } catch (e) { res[id] = { name: rec?.name || id, err: String(e?.stack || e).slice(0, 300) }; }
}
fs.writeFileSync(OUT, JSON.stringify(res));
