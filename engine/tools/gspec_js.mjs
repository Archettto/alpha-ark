// JS genericSkillSpec descriptors of every def with a skill in simdata.json (chess, tokens, standIns, diy):
//   node tools/gspec_js.mjs <simdata.json> > js.txt   (compare with: ./target/release/gspec_rs <simdata.json>)
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const G = await import(R('server/sim/content/generic.js'));
const sd = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const n = (x) => (x == null ? '' : typeof x === 'number' ? String(+x.toPrecision(12)) : String(x));
const desc = (s) => {
  const o = [s.kind, n(s.duration), n(s.ammo ?? 0), n(s.spCost), n(s.spType), n(s.trigger), String(!!s.activateOnDeploy)];
  o.push(s.mods ? Object.keys(s.mods).sort().map((k) => `${k}=${n(s.mods[k])}`).join(',') : '-');
  const t = s.targeting; o.push(t ? `mt=${n(t.maxTargets)} re=${n(t.rangeExtend ?? 0)} rg=${t.rangeGrid ? t.rangeGrid.length : ''}` : '-');
  const a = s.attack; o.push(a ? ['dmgType', 'atkScale', 'healScale', 'hits', 'splashRadius', 'noAttack'].map((k) => `${k}=${n(a[k])}`).join(' ') + ` onHit=${!!a.onHit}` : '-');
  o.push(`${!!s.onStart}${!!s.onEnd}${!!s.onTick}`);
  const c = s.counter; o.push(c ? `${n(c.scale)} ${c.stat} ${c.type} ${c.around} ${c.groundOnly} ${n(c.cooldown)} ${!!c.applyElement}` : '-');
  return o.join(' | ');
};
const tal = (d) => (d.talents || []).map((t) => { const m = G.statTalentMods(t); return m ? Object.keys(m).sort().map((k) => `${k}=${n(m[k])}`).join(',') : '-'; }).join(';');
for (const sec of ['chess', 'tokens', 'standIns', 'diy']) {
  for (const [k, d] of Object.entries(sd[sec] || {})) {
    if (!d || !d.skill) continue;
    console.log(`${sec} ${k} ${desc(G.genericSkillSpec(d.skill, d.skill.bb, d))} T:${tal(d)}`);
  }
}
