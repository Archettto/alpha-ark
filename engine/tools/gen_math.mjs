// Random inputs and V8's results for the math functions the port re-implements; binary f64 triples per function.
import fs from 'node:fs';
const out = process.argv[2]; const N = +(process.argv[3] || 200000);
let s = 12345; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
const rows = [];
const add = (fn, x, y) => rows.push([fn, x, y]);
const bits = () => { const b = new Float64Array(1); const u = new Uint32Array(b.buffer); u[0] = (r() * 4294967296) >>> 0; u[1] = (r() * 4294967296) >>> 0; return b[0]; };
for (let i = 0; i < N; i++) {
  const xe = -60 * r(); add(0, xe, Math.exp(xe));
  const xe2 = (r() - 0.5) * 1500; add(0, xe2, Math.exp(xe2));
  const xe3 = (r() - 0.5) * 4; add(0, xe3, Math.exp(xe3));
  const xl = r(); add(1, xl, Math.log(xl));
  const xl2 = Math.exp((r() - 0.5) * 1400); add(1, xl2, Math.log(xl2));
  const xl3 = bits(); add(1, xl3, Math.log(xl3));
  const xp = r() * 200; add(2, xp, Math.log1p(xp));
  const xp2 = (r() - 0.5) * 2; add(2, xp2, Math.log1p(xp2));
  const xp3 = Math.exp((r() - 0.5) * 100); add(2, xp3, Math.log1p(xp3));
  const a = Math.round((r() - 0.5) * 10), b = Math.round((r() - 0.5) * 10); add(3, a * 16 + b, Math.hypot(a, b));
  const xr = (r() - 0.5) * 1000; add(4, xr, Math.round(xr));
}
const buf = new Float64Array(rows.length * 3);
rows.forEach(([f, x, y], i) => { buf[i * 3] = f; buf[i * 3 + 1] = x; buf[i * 3 + 2] = y; });
fs.writeFileSync(out, new Uint8Array(buf.buffer));
// toFixed / toString cases as JSON
const fx = [];
for (let i = 0; i < 20000; i++) { const x = (r() - 0.3) * Math.pow(10, Math.floor(r() * 8) - 3); fx.push([x, x.toFixed(3), x.toFixed(2), x.toFixed(1), String(x), String(+x.toFixed(3))]); }
for (const x of [0.0625, 1.0005, 2.5, -2.5, 0.5, 1e-7, 123456.0005, 0.1 + 0.2]) fx.push([x, x.toFixed(3), x.toFixed(2), x.toFixed(1), String(x), String(+x.toFixed(3))]);
fs.writeFileSync(out + '.fixed.json', JSON.stringify(fx));
console.log(rows.length, 'math rows', fx.length, 'fixed rows');
