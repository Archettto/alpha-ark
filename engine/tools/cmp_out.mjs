// Compare two env output directories (env_full.mjs / jsref.mjs / the Rust sh_env): the games.json header and, per seed,
// every games[] field but `fin`, `start` and `kstart`, plus that game's slice of every trajectory array byte for byte
// (env_full writes the games in worker completion order, sh_env in seed order). Exit 1 on any difference.
//   node cmp_out.mjs <dirA> <dirB> [--quiet]
import fs from 'node:fs';

const [A, Bd, ...rest] = process.argv.slice(2);
const quiet = rest.includes('--quiet');
// file → bytes per step ('n', × D for obs) or per candidate ('k', × DYN for cd)
const FILES = { 'obs.f16': ['n', 2, 'D'], 'a.i16': ['n', 2], 'logp.f32': ['n', 4], 'value.f32': ['n', 4], 'round.i16': ['n', 2], 'phi.f32': ['n', 4], 'kc.i32': ['n', 4],
  'ct.u8': ['k', 1], 'cA.u16': ['k', 2], 'cB.u16': ['k', 2], 'cI.u16': ['k', 2], 'cY.u8': ['k', 1], 'cd.f16': ['k', 2, 'DYN'] };
const ga = JSON.parse(fs.readFileSync(`${A}/games.json`, 'utf8'));
const gb = JSON.parse(fs.readFileSync(`${Bd}/games.json`, 'utf8'));
let bad = 0;
const say = (s) => { if (!quiet || bad < 20) console.log(s); };
const bin = (dir) => Object.fromEntries(Object.keys(FILES).map((f) => [f, fs.existsSync(`${dir}/${f}`) ? fs.readFileSync(`${dir}/${f}`) : null]));
const ba = bin(A), bb = bin(Bd);
// the candidate width from cd.f16 (ECON_MORPHFEAT=1: 92; env_full writes DYN 48 into games.json whatever the width, sh_env
// the width it writes — as full_net.py load, the file decides)
for (const [g, b] of [[ga, ba], [gb, bb]]) if (g.K && b['cd.f16']) { const w = b['cd.f16'].length / (2 * g.K); if (Number.isInteger(w) && w !== g.DYN) { console.log(`(${g === ga ? 'A' : 'B'}: games.json DYN ${g.DYN}, cd.f16 is ${w} wide: using ${w})`); g.DYN = w; } }
for (const k of ['N', 'K', 'D', 'DYN', 'mode']) if (ga[k] !== gb[k]) { bad++; say(`header ${k}: ${ga[k]} vs ${gb[k]}`); }
const bySeed = (g) => new Map(g.games.map((x) => [x.seed, x]));
const ma = bySeed(ga), mb = bySeed(gb);
let same = 0;
for (const [seed, x] of ma) {
  const y = mb.get(seed);
  if (!y) { bad++; say(`seed ${seed} missing in B`); continue; }
  const strip = (o) => { const { fin, start, kstart, ...r } = o; void fin; void start; void kstart; return JSON.stringify(r); };
  const diffs = [];
  if (strip(x) !== strip(y)) {
    for (const k of Object.keys({ ...x, ...y })) if (!['fin', 'start', 'kstart'].includes(k) && JSON.stringify(x[k]) !== JSON.stringify(y[k])) diffs.push(`${k} ${String(JSON.stringify(x[k])).slice(0, 200)} vs ${String(JSON.stringify(y[k])).slice(0, 200)}`);
  }
  if (x.n === y.n && x.k === y.k) {
    for (const [f, [unit, bytes, mul]] of Object.entries(FILES)) {
      const a = ba[f], b = bb[f];
      if (!a || !b) { if (x.n) diffs.push(`${f} missing`); continue; }
      const w = bytes * (mul ? ga[mul] : 1), wb = bytes * (mul ? gb[mul] : 1);
      const sa = a.subarray((unit === 'n' ? x.start : x.kstart) * w, ((unit === 'n' ? x.start : x.kstart) + x[unit]) * w);
      const sb = b.subarray((unit === 'n' ? y.start : y.kstart) * wb, ((unit === 'n' ? y.start : y.kstart) + y[unit]) * wb);
      if (!sa.equals(sb)) { let i = 0; while (i < sa.length && sa[i] === sb[i]) i++; diffs.push(`${f} differs at element ${Math.floor(i / w)} (${unit === 'n' ? 'step' : 'cand'})`); }
    }
  }
  if (diffs.length) { bad++; say(`seed ${seed}: ${diffs.join(' | ')}`); } else same++;
}
for (const seed of mb.keys()) if (!ma.has(seed)) { bad++; say(`seed ${seed} missing in A`); }
for (const f of Object.keys(FILES)) {
  const a = ba[f], b = bb[f];
  if (a && b && a.length !== b.length) { bad++; say(`${f}: size ${a.length} vs ${b.length}`); }
}
console.log(`${same}/${ma.size} games identical (games.json fields + array slices); ${bad ? bad + ' differences' : 'no differences'}`);
process.exit(bad ? 1 : 0);
