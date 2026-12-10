// Reference for the layer-gain review page: every operator with a skill-triggered in-battle layer trait, its skill
// activations in the first 60 s of a battle (deploy at t = 0, initial SP included) with the chosen skill
// (../loadout.json), alone vs an immovable DEF 300 / RES 30 dummy. Writes ../rates_skillref.json only.
process.argv.push('--version', 'act3autochess@V3_1');
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../../third_party/Stronghold-Protocol', import.meta.url));
const ECON = fileURLToPath(new URL('..', import.meta.url));
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { makeBattle, enemyRec } = await import(R('test/helpers/battleHarness.js'));
const { getData } = await import(R('server/data.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const LO = (() => { try { return JSON.parse(fs.readFileSync(`${ECON}loadout.json`, 'utf8')); } catch { return {}; } })();
const TAB = JSON.parse(fs.readFileSync(`${ECON}cycle_dps2.json`, 'utf8')).ops;
const G = Array.isArray(data.garrisons) ? Object.fromEntries(data.garrisons.map((g) => [g.garrisonId, g])) : data.garrisons;
const dummy = enemyRec({ key: 'sd', hp: 1e9, speed: 0, def: 300, res: 30, blockCnt: 1, mass: 99 });
const out = {};
for (const [id, c] of Object.entries(data.chess)) {
  if (c.visible === false || c.isHidden || id.includes('_diy')) continue;
  if (!(c.garrisonIds || []).some((g) => /useskill/.test(G[g]?.effectKey || ''))) continue;
  const lo = LO[c.baseId || id];
  const unit = { chessId: id, row: 10, col: 5, ...(lo ? { skillIndex: lo.skill, ...(c.isGolden && lo.module ? { moduleId: lo.module } : {}) } : {}) };
  const h = makeBattle({ defs: { enemies: { sd: dummy } }, content: 'full', timeLimit: 300, autoFinish: false, seed: 7, units: [unit], enemies: [{ key: 'sd', pos: TAB[id]?.spot || [10, 5] }], flags: { layerGainsEnabled: false } });
  h.step(1); for (const e of h.b.enemies) h.b.addBuff(e, { key: 'p', flags: { noDisplace: true }, persist: true });
  const ts = []; h.b.on('skillStart', ({ unit: u }) => { if (u === h.unit(1)) ts.push(+h.b.time.toFixed(1)); });
  h.run(60);
  out[id] = { name: c.name, skillIndex: lo?.skill ?? null, in60s: ts.length, at: ts };
}
fs.writeFileSync(`${ECON}rates_skillref.json`, JSON.stringify(out));
for (const v of Object.values(out)) console.log(v.name, 'skill', v.skillIndex ?? 'default', 'activations in 60 s:', v.in60s, v.at.join(' '));
