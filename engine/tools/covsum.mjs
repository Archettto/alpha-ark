// Summarise NODE_V8_COVERAGE output: per source file, the executed functions (count > 0) and the executed source lines
// (block coverage: a range with count 0 inside an executed function is subtracted).
// usage: node covsum.mjs <cov_dir> [filter-substring] [--funcs]
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const [dir, filt = '', ...rest] = process.argv.slice(2);
const showFuncs = rest.includes('--funcs');
const files = new Map();      // url -> { src, lines: Uint8Array (1 = executed), funcs: Map(name@line -> count) }
for (const f of fs.readdirSync(dir)) {
  if (!f.endsWith('.json')) continue;
  const j = JSON.parse(fs.readFileSync(`${dir}/${f}`, 'utf8'));
  for (const s of j.result) {
    if (!s.url.startsWith('file://')) continue;
    if (filt && !s.url.includes(filt)) continue;
    let path; try { path = fileURLToPath(s.url); } catch { continue; }
    if (!fs.existsSync(path)) continue;
    let e = files.get(path);
    if (!e) {
      const src = fs.readFileSync(path, 'utf8');
      const lineStart = [0]; for (let i = 0; i < src.length; i++) if (src[i] === '\n') lineStart.push(i + 1);
      e = { src, lineStart, exec: new Int8Array(src.length), funcs: new Map() };
      files.set(path, e);
    }
    // ranges are nested: outer first. Paint offsets: count>0 → 1, count 0 → -1 (later, inner ranges override)
    const paint = new Int8Array(e.src.length);
    for (const fn of s.functions) {
      if (fn.ranges[0].startOffset === 0 && fn.functionName === '') { for (const r of fn.ranges.slice(1)) for (let i = r.startOffset; i < Math.min(r.endOffset, e.src.length); i++) paint[i] = -1; continue; }   // module top level: not counted
      for (const r of fn.ranges) {
        const v = r.count > 0 ? 1 : -1;
        for (let i = r.startOffset; i < Math.min(r.endOffset, e.src.length); i++) paint[i] = v;
      }
      const r0 = fn.ranges[0];
      if (r0.count > 0 && fn.functionName !== '') {
        const line = lineOf(e, r0.startOffset);
        const key = `${fn.functionName}@${line}`;
        e.funcs.set(key, (e.funcs.get(key) || 0) + r0.count);
      } else if (r0.count > 0) {
        const line = lineOf(e, r0.startOffset);
        const key = `(anon)@${line}`;
        e.funcs.set(key, (e.funcs.get(key) || 0) + r0.count);
      }
    }
    for (let i = 0; i < paint.length; i++) if (paint[i] === 1) e.exec[i] = 1;
  }
}
function lineOf(e, off) { let lo = 0, hi = e.lineStart.length - 1; while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (e.lineStart[mid] <= off) lo = mid; else hi = mid - 1; } return lo + 1; }
const rows = [];
for (const [path, e] of files) {
  const nLines = e.lineStart.length;
  let execLines = 0;
  for (let l = 0; l < nLines; l++) {
    const a = e.lineStart[l], b = l + 1 < nLines ? e.lineStart[l + 1] : e.src.length;
    let any = false; for (let i = a; i < b; i++) if (e.exec[i] && !/\s/.test(e.src[i])) { any = true; break; }
    if (any) execLines++;
  }
  rows.push({ path, nLines, execLines, nFuncs: e.funcs.size, funcs: e.funcs });
}
rows.sort((a, b) => b.execLines - a.execLines);
const short = (p) => p.replace(/.*\/(Stronghold-Protocol|engine|training)\//, '$1/');
let tot = 0, totAll = 0;
for (const r of rows) {
  tot += r.execLines; totAll += r.nLines;
  console.log(`${String(r.execLines).padStart(6)} / ${String(r.nLines).padStart(6)}  ${String(r.nFuncs).padStart(4)} fn  ${short(r.path)}`);
  if (showFuncs) for (const [k, c] of [...r.funcs].sort((a, b) => b[1] - a[1])) console.log(`          ${String(c).padStart(9)}  ${k}`);
}
console.log(`total executed lines ${tot} of ${totAll} in ${rows.length} files`);
