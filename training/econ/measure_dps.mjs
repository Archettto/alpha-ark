// Cycle DPS of every 规程 operator (normal and elite), measured in the remake's battle sim
// (2026-11-28): one operator alone at (10,5) facing right, four immobile dummies with L20-like defences (one on its own tile — blocked — and three in front)
// (two on the lane, one diagonal), 90 s of battle; damage dealt from 30 s to 90 s / 60 s = steady cycle DPS (skills, SP
// cycles, talents, traits, AoE all included; no bonds, no equipment). Healers get their healing measured on a damaged ally
// instead (reported separately, not used as damage).
// usage: node measure_dps.mjs [out=cycle_dps.json] [def=300] [res=30]
process.argv.push('--version', 'act3autochess@V3_1');
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
const { getData } = await import(R('server/data.js'));
const [, , OUT = 'cycle_dps.json', DEF = '300', RES = '30'] = process.argv.filter((a) => a !== '--version' && a !== 'act3autochess@V3_1');
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const chess = data.chess;
const ids = Object.keys(chess).filter((id) => chess[id].visible !== false && !chess[id].isHidden);
const PAIRS = (process.env.PAIRS || `${DEF}/${RES}`).split(',');
const all = {}; let fail = 0; const t0 = Date.now();
for (const pair of PAIRS) {
const [pd, pr] = pair.split('/').map(Number);
const dummy = enemyRec({ key: 'enemy_dps_dummy', hp: 1e9, speed: 0, def: pd, res: pr, blockCnt: 1 });
const out = all[pair] = {};
const dealtBy = (h) => {
  const r = h.result(); const pp = r?.perPlayer?.p1 || Object.values(r?.perPlayer || {})[0];
  return Number(pp?.damageDealt) || 0;
};
for (const id of ids) {
  const rec = chess[id];
  try {
    const h = makeBattle({
      defs: { enemies: { enemy_dps_dummy: dummy } }, content: 'full', timeLimit: 200, autoFinish: false, seed: 7,
      units: [{ chessId: id, row: 10, col: 5 }],
      enemies: [{ key: 'enemy_dps_dummy', pos: [10, 5] }, { key: 'enemy_dps_dummy', pos: [10, 6] }, { key: 'enemy_dps_dummy', pos: [10, 7] }, { key: 'enemy_dps_dummy', pos: [11, 6] }],
    });
    h.run(30); const d30 = dealtBy(h); h.run(60); const d90 = dealtBy(h);
    out[id] = { name: rec.name, golden: !!rec.isGolden, tier: rec.tier, prof: rec.profession, dmgType: rec.dmgType, dps: +((d90 - d30) / 60).toFixed(1) };
  } catch (e) { fail++; out[id] = { name: rec.name, golden: !!rec.isGolden, err: String(e?.message || e).slice(0, 120) }; }
}
}
fs.writeFileSync(OUT, JSON.stringify(PAIRS.length > 1 ? all : all[PAIRS[0]], null, 0));
const out = all[PAIRS[0]];
const vals = Object.values(out).filter((x) => x.dps != null);
console.log(`measured ${vals.length}/${ids.length} operators (${fail} failed) in ${((Date.now() - t0) / 1000).toFixed(0)} s → ${OUT}`);
for (const x of vals.sort((a, b) => b.dps - a.dps).slice(0, 12)) console.log(`  ${x.name}${x.golden ? '★' : ''} ${x.tier}阶 ${x.prof} ${x.dps}`);
console.log('  zero-damage:', vals.filter((x) => x.dps === 0).map((x) => x.name + (x.golden ? '★' : '')).slice(0, 20).join(' '));
