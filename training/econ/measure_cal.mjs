// ATK dilution calibration (2026-11-29). The rule for Arknights: final ATK = base × (1 + 局外 ATK%: bonds +
// equipment, summed) × (1 + 局内 ATK%: skills, summed) — the 局外 part is NOT diluted by a skill's ATK%. The remake's sim
// sums both into one atkPct (constants.js DIRECT_BONUS_STACKING 'add'), so zones.json's measured bond ATK ratio is
// (1 + X + b) / (1 + X), X = the operator's own (skill / talent) ATK% averaged over the fight. One extra solo run per
// operator with a known +100 % atkPct gives X: ratio r = (1 + X + 1) / (1 + X) → 1 + X = 1 / (r − 1). score6.mjs undoes the
// dilution: b = (ratio − 1) × (1 + X). Writes base.selfPct (= X) into zones.json.
// usage: node measure_cal.mjs [zones.json] [shards]      (child: --shard i/n <part.json>)
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const SELF = fileURLToPath(import.meta.url);
const shardArg = process.argv.indexOf('--shard');
if (shardArg < 0) {
  const [ZP = 'zones.json', N = '6'] = process.argv.slice(2);
  const n = +N; const parts = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const tmp = `${ZP}.cal${i}`; parts.push(tmp);
    const p = spawn(process.execPath, [SELF, '--shard', `${i}/${n}`, tmp], { stdio: ['ignore', 'inherit', 'inherit'] });
    p.on('exit', (c) => (c === 0 ? res() : rej(new Error(`shard ${i} exit ${c}`))));
  })));
  const Z = JSON.parse(fs.readFileSync(ZP, 'utf8')); let k = 0; const xs = [];
  for (const f of parts) { for (const [id, x] of Object.entries(JSON.parse(fs.readFileSync(f, 'utf8')))) if (Z.ops[id]?.base && x != null) { Z.ops[id].base.selfPct = x; k++; xs.push(x); } fs.unlinkSync(f); }
  fs.writeFileSync(ZP, JSON.stringify(Z));
  xs.sort((a, b) => a - b);
  console.log(`calibrated ${k} operators; own ATK% over the fight: median ${(100 * xs[xs.length >> 1]).toFixed(0)} %, p75 ${(100 * xs[(3 * xs.length) >> 2]).toFixed(0)} %, p90 ${(100 * xs[Math.floor(0.9 * xs.length)]).toFixed(0)} %, max ${(100 * xs[xs.length - 1]).toFixed(0)} %`);
  process.exit(0);
}
const [si, sn] = process.argv[shardArg + 1].split('/').map(Number);
const OUT = process.argv[shardArg + 2];
process.argv.push('--version', 'act3autochess@V3_1');
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
const { getData } = await import(R('server/data.js'));
const { isPrototypePick } = await import(R('shared/diy.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const Z = JSON.parse(fs.readFileSync(new URL('./zones.json', import.meta.url), 'utf8'));
const TAB = JSON.parse(fs.readFileSync(new URL('./cycle_dps2.json', import.meta.url), 'utf8'));
// the chosen skill / module per operator (manual panel → loadout.json): normal chess fight with them, elites also with the module
const LOADOUT = (() => { try { return JSON.parse(fs.readFileSync(new URL('./loadout.json', import.meta.url), 'utf8')); } catch { return {}; } })();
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
const dummy = enemyRec({ key: 'cd', hp: 1e9, speed: 0, def: 300, res: 30, blockCnt: 1, mass: 99 });
function meanAtk(id, extra) {
  const h = makeBattle({ defs: { enemies: { cd: dummy } }, content: 'full', timeLimit: 300, autoFinish: false, seed: 7,
    units: [unitOf(id)], enemies: [{ key: 'cd', pos: TAB.ops[id]?.spot || [10, 5] }], flags: { layerGainsEnabled: false } });
  h.step(1);
  for (const e of h.b.enemies) h.b.addBuff(e, { key: 'c:pin', flags: { noDisplace: true }, persist: true });
  const u = h.unit(1);
  if (u && extra) h.b.addBuff(u, { key: 'c:atk', mods: { atkPct: extra }, persist: true, allowDead: true });
  let s = 0, n = 0;
  for (let t = 0; t < 90; t++) { h.run(1); if (u?.s) { s += u.s.atk; n++; } }
  return n ? s / n : 0;
}
const out = {};
Object.keys(Z.ops).sort().filter((_, i) => i % sn === si).forEach((id) => {
  try {
    const a0 = meanAtk(id, 0), a1 = meanAtk(id, 1);
    const r = a0 > 0 ? a1 / a0 : 0;
    out[id] = r > 1.0001 ? Math.max(0, 1 / (r - 1) - 1) : null;
  } catch { out[id] = null; }
});
fs.writeFileSync(OUT, JSON.stringify(out));
