// JS forward of the candidate-scoring policy (rl/full_net.py exports it): s = MLP(state); value = v·s; for every
// candidate x = [type emb, chess A emb + static, chess B emb + static, item emb + static, bounty emb, dyn];
// logit = w3 · relu(W2 · relu(W1s·s + W1x·x + b1) + b2) + b3.
import fs from 'node:fs';
import { DYN } from './cands.mjs';

export function loadPolicy(path, V) {
  const spec = JSON.parse(fs.readFileSync(path + '.json', 'utf8'));
  const buf = fs.readFileSync(path); const f = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  let off = 0; const P = {};
  for (const [name, shape] of spec.tensors) { const n = shape.reduce((a, b) => a * b, 1); P[name] = { shape, d: f.subarray(off, off + n) }; off += n; }
  if (off !== f.length) throw new Error(`policy size mismatch ${off} vs ${f.length}`);
  const pol = { spec, P, V, CS: V.CS, IS: V.IS };
  if (dynWidth(pol) !== DYN) throw new Error(`${path}: the net reads ${dynWidth(pol)} dyn features, the candidates carry ${DYN}: ECON_MORPHFEAT=1 needs a net widened by rl/widen_morph.py (and such a net needs ECON_MORPHFEAT=1)`);
  return pol;
}

// the dyn width the net reads (c1x columns after the embeddings and static features) must be the candidates': 48, or 92
// with ECON_MORPHFEAT=1 (cands.mjs MORPH_DYN; a net widened by rl/widen_morph.py)
function dynWidth(pol) {
  if (pol.dynW != null) return pol.dynW;
  const { P } = pol;
  return (pol.dynW = P['c1x.w'].shape[1] - (P['embT'].shape[1] + 2 * (P['embC'].shape[1] + pol.CS) + P['embI'].shape[1] + pol.IS + P['embY'].shape[1]));
}
function checkDyn(pol, cands) {
  if (cands.length && cands[0].dyn.length !== dynWidth(pol)) throw new Error(`the candidates carry ${cands[0].dyn.length} dyn features, the net reads ${dynWidth(pol)}: ECON_MORPHFEAT=1 needs a net widened by rl/widen_morph.py (and such a net needs ECON_MORPHFEAT=1)`);
}

function linear(W, b, x, relu) {          // W: [out, in] row-major
  const [o, i] = W.shape; const y = new Float32Array(o);
  for (let j = 0; j < o; j++) { let s = b ? b.d[j] : 0; const r = j * i; for (let k = 0; k < i; k++) s += W.d[r + k] * x[k]; y[j] = relu && s < 0 ? 0 : s; }
  return y;
}

export function forward(pol, obs, cands) {
  const { P, V } = pol; checkDyn(pol, cands);
  let s = obs;
  for (let l = 0; P[`s${l}.w`]; l++) s = linear(P[`s${l}.w`], P[`s${l}.b`], s, true);
  const value = linear(P['v.w'], P['v.b'], s, false)[0];
  const hs = linear(P['c1s.w'], P['c1.b'], s, false);
  const [H, X] = P['c1x.w'].shape;
  const dT = P['embT'].shape[1], dC = P['embC'].shape[1], dI = P['embI'].shape[1], dY = P['embY'].shape[1];
  const x = new Float32Array(X);
  const logits = new Float32Array(cands.length);
  for (let n = 0; n < cands.length; n++) {
    const c = cands[n]; let o = 0; x.fill(0);
    x.set(P['embT'].d.subarray(c.t * dT, (c.t + 1) * dT), o); o += dT;
    for (const id of [c.A, c.B]) {
      if (id > 0) { x.set(P['embC'].d.subarray(id * dC, (id + 1) * dC), o); const st = V.chessStatic[id - 1]; for (let k = 0; k < pol.CS; k++) x[o + dC + k] = st[k]; }
      o += dC + pol.CS;
    }
    if (c.I > 0) { x.set(P['embI'].d.subarray(c.I * dI, (c.I + 1) * dI), o); const st = V.itemStatic[c.I - 1]; for (let k = 0; k < pol.IS; k++) x[o + dI + k] = st[k]; }
    o += dI + pol.IS;
    x.set(P['embY'].d.subarray(c.Y * dY, (c.Y + 1) * dY), o); o += dY;
    x.set(c.dyn, o); o += c.dyn.length;
    const h1 = new Float32Array(H);
    const W = P['c1x.w'].d;
    for (let j = 0; j < H; j++) { let v = hs[j]; const r = j * X; for (let k = 0; k < X; k++) { const xv = x[k]; if (xv !== 0) v += W[r + k] * xv; } h1[j] = v > 0 ? v : 0; }
    const h2 = linear(P['c2.w'], P['c2.b'], h1, true);
    logits[n] = linear(P['c3.w'], P['c3.b'], h2, false)[0];
  }
  return { logits, value };
}

// ---- fast forward (2026-11-29): same arithmetic as forward(), bit for bit, but every layer is computed from the nonzero
// inputs only, against a transposed copy of its weights ([in][out], built once per loaded policy). For each output the
// terms are added in the same ascending input order and in doubles, and a zero input adds exactly nothing, so the result
// is identical; the observation is ~89 % zeros and the ReLU outputs about half, so far fewer multiply-adds are done.
// Work buffers are allocated once per policy (one worker thread runs one game at a time).
// forwardTable (ECON_FASTFWD=2): the candidate layer's embedding/static part comes from per-id tables (W1x·segment, built
// once), only the 48 (ECON_MORPHFEAT: 92) dyn features are multiplied per candidate. Same math, different summation grouping: outputs differ
// from forward() by float rounding only (not bit-identical, so the reference check does not apply to it).
function prep(pol) {
  if (pol.fast) return pol.fast;
  const { P, V } = pol;
  const T = (W) => { const [o, i] = W.shape; const t = new Float32Array(o * i); for (let j = 0; j < o; j++) for (let k = 0; k < i; k++) t[k * o + j] = W.d[j * i + k]; return { o, i, t, y: new Float32Array(o) }; };
  const layers = []; for (let l = 0; P[`s${l}.w`]; l++) layers.push({ W: T(P[`s${l}.w`]), b: P[`s${l}.b`].d });
  const c1x = T(P['c1x.w']);
  const maxO = Math.max(...layers.map((L) => L.W.o), P['c1s.w'].shape[0], P['c2.w'].shape[0]);
  const maxI = Math.max(...layers.map((L) => L.W.i), P['c1x.w'].shape[1], P['c2.w'].shape[1], P['c1s.w'].shape[1]);
  const dT = P['embT'].shape[1], dC = P['embC'].shape[1], dI = P['embI'].shape[1], dY = P['embY'].shape[1];
  const F = { layers, c1s: T(P['c1s.w']), c1x, c2: T(P['c2.w']), acc: new Float64Array(maxO), nz: new Int32Array(maxI), x: new Float32Array(c1x.i),
    dT, dC, dI, dY, h1: new Float32Array(c1x.o) };
  // candidate-input segments: [T | A emb + static | B emb + static | I emb + static | Y | dyn]
  const H = c1x.o, oA = dT, oB = oA + dC + pol.CS, oI = oB + dC + pol.CS, oY = oI + dI + pol.IS, oD = oY + dY;
  const seg = (o0, vec) => { const r = new Float64Array(H); for (let k = 0; k < vec.length; k++) { const xv = vec[k]; if (xv === 0) continue; const base = (o0 + k) * H; for (let j = 0; j < H; j++) r[j] += c1x.t[base + j] * xv; } return r; };
  const chessVec = (id) => { const v = new Float32Array(dC + pol.CS); if (id > 0) { v.set(P['embC'].d.subarray(id * dC, (id + 1) * dC), 0); const st = V.chessStatic[id - 1]; for (let k = 0; k < pol.CS; k++) v[dC + k] = st[k]; } return v; };
  const itemVec = (id) => { const v = new Float32Array(dI + pol.IS); if (id > 0) { v.set(P['embI'].d.subarray(id * dI, (id + 1) * dI), 0); const st = V.itemStatic[id - 1]; for (let k = 0; k < pol.IS; k++) v[dI + k] = st[k]; } return v; };
  F.tab = null;
  F.buildTables = () => {
    if (F.tab) return F.tab;
    const nT = P['embT'].shape[0], nC = P['embC'].shape[0], nI = P['embI'].shape[0], nY = P['embY'].shape[0];
    F.tab = { H, oD,
      T: Array.from({ length: nT }, (_, t) => seg(0, P['embT'].d.subarray(t * dT, (t + 1) * dT))),
      A: Array.from({ length: nC }, (_, id) => seg(oA, chessVec(id))),
      B: Array.from({ length: nC }, (_, id) => seg(oB, chessVec(id))),
      I: Array.from({ length: nI }, (_, id) => seg(oI, itemVec(id))),
      Y: Array.from({ length: nY }, (_, y) => seg(oY, P['embY'].d.subarray(y * dY, (y + 1) * dY))) };
    return F.tab;
  };
  pol.fast = F;
  return F;
}
// y = act(init + W·x) with x sparse, into L.y (reused); init: bias or a starting vector; relu: clamp below 0 like linear()
function sparseLinear(F, L, init, x, relu) {
  const { o, i, t, y } = L; const acc = F.acc, nz = F.nz;
  for (let j = 0; j < o; j++) acc[j] = init ? init[j] : 0;
  let n = 0; for (let k = 0; k < i; k++) if (x[k] !== 0) nz[n++] = k;
  for (let q = 0; q < n; q++) { const k = nz[q], xv = x[k], base = k * o; for (let j = 0; j < o; j++) acc[j] += t[base + j] * xv; }
  for (let j = 0; j < o; j++) { const s = acc[j]; y[j] = relu && s < 0 ? 0 : s; }
  return y;
}
function head(pol, F, h1) {          // logit = w3 · relu(W2 h1 + b2) + b3  (linear() order for the last dot product)
  const { P } = pol; const h2 = sparseLinear(F, F.c2, P['c2.b'].d, h1, true);
  const w = P['c3.w'].d; let s = P['c3.b'].d[0]; for (let k = 0; k < h2.length; k++) s += w[k] * h2[k];
  return Math.fround(s);
}
function trunk(pol, F, obs) {
  const { P } = pol; let s = obs;
  for (const L of F.layers) s = sparseLinear(F, L.W, L.b, s, true);
  const value = linear(P['v.w'], P['v.b'], s, false)[0];
  const hs = sparseLinear(F, F.c1s, P['c1.b'].d, s, false);
  return { value, hs };
}
export function forwardFast(pol, obs, cands) {
  const { P, V } = pol; const F = prep(pol); checkDyn(pol, cands);
  const { value, hs } = trunk(pol, F, obs);
  const { dT, dC, dI, dY, x } = F;
  const logits = new Float32Array(cands.length);
  for (let n = 0; n < cands.length; n++) {
    const c = cands[n]; let o = 0; x.fill(0);
    x.set(P['embT'].d.subarray(c.t * dT, (c.t + 1) * dT), o); o += dT;
    for (const id of [c.A, c.B]) {
      if (id > 0) { x.set(P['embC'].d.subarray(id * dC, (id + 1) * dC), o); const st = V.chessStatic[id - 1]; for (let k = 0; k < pol.CS; k++) x[o + dC + k] = st[k]; }
      o += dC + pol.CS;
    }
    if (c.I > 0) { x.set(P['embI'].d.subarray(c.I * dI, (c.I + 1) * dI), o); const st = V.itemStatic[c.I - 1]; for (let k = 0; k < pol.IS; k++) x[o + dI + k] = st[k]; }
    o += dI + pol.IS;
    x.set(P['embY'].d.subarray(c.Y * dY, (c.Y + 1) * dY), o); o += dY;
    x.set(c.dyn, o);
    logits[n] = head(pol, F, sparseLinear(F, F.c1x, hs, x, true));
  }
  return { logits, value };
}
export function forwardTable(pol, obs, cands) {
  const F = prep(pol); const tb = F.buildTables(); checkDyn(pol, cands);
  const { value, hs } = trunk(pol, F, obs);
  const { H, oD } = tb; const t = F.c1x.t, h1 = F.h1, acc = F.acc;
  const logits = new Float32Array(cands.length);
  for (let n = 0; n < cands.length; n++) {
    const c = cands[n];
    const TT = tb.T[c.t], TA = tb.A[c.A], TB = tb.B[c.B], TI = tb.I[c.I], TY = tb.Y[c.Y];
    for (let j = 0; j < H; j++) acc[j] = hs[j] + TT[j] + TA[j] + TB[j] + TI[j] + TY[j];
    const d = c.dyn;
    for (let k = 0; k < d.length; k++) { const xv = d[k]; if (xv === 0) continue; const base = (oD + k) * H; for (let j = 0; j < H; j++) acc[j] += t[base + j] * xv; }
    for (let j = 0; j < H; j++) { const s = acc[j]; h1[j] = s < 0 ? 0 : s; }
    logits[n] = head(pol, F, h1);
  }
  return { logits, value };
}

export function sample(logits, rnd, greedy) {
  let mx = -Infinity; for (const v of logits) if (v > mx) mx = v;
  const p = new Float64Array(logits.length); let z = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] - mx); z += p[i]; }
  let a = 0;
  if (greedy) { let bv = -1; for (let i = 0; i < p.length; i++) if (p[i] > bv) { bv = p[i]; a = i; } }
  else { let u = rnd() * z; for (let i = 0; i < p.length; i++) { u -= p[i]; a = i; if (u <= 0) break; } }
  return { a, logp: Math.log(p[a] / z) };
}
