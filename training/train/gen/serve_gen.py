# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Generator picker server for the economy env (ECON_GEN, 2026-12-02): the placement generator (stage 1 / stage 2
checkpoint, train/gen) proposes the layout of a prep's fielded set instead of the edit picker (built-in + 63 random edits
rated by v5r).

POST /  {"state": <exp/teacher2.mjs stateOf — the same state the env sends serve_scorer.py for a pick>,
         "seed": u32 (optional; the sampling stream of this request), "mode": "a" | "b" (optional), "K": n (optional)}
  → {"plan": [[uid, "r,c", dir], …] every board piece once (the generator places the operators; summons stay where
     they stand), "src": "start" | "greedy" | "sample", "changed": bool, "mode": "a" | "b",
     "vStart", "vPick", "gain" (v5r objective of the built-in layout / the pick, pick − built-in), "fallback": null or
     the reason the built-in layout came back, "illegal": generated layouts dropped by the legality check, "ms"}
GET /stats → counters since start (requests, picks by source, fallbacks by reason, illegal proposals, time per stage)

Proposals: the generator's greedy layout and, in mode a, K samples (temperature 1; the per-request seed makes them
reproducible up to float rounding, whatever the batching), plus the built-in layout (the state's own board).
Choice:
  a  v5r (--scorer) rates built-in + greedy + samples, the best wins; on normal rounds only when it beats the built-in
     layout by more than --gate (0.5, as ECON_PICK_GATE) — the "g1 picker" of the real-battle validation
  b  the greedy layout as is (v5r rates it next to the built-in one for the log only, --rate-b 1); the default: with the
     stage-2 generator rl1 it beat mode a in the paired economy evaluation (train/gen/README.md, ECON_GEN)
Legality: every proposal goes through online.plan_legal — the Rust evaluator's checks (each board piece exactly once, one
piece per tile, deploy map and placement class from SH_TABLES — a 自选 piece's from its rec —, summon owner-range rules)
— and an operator left unplaced is dropped too; mode b falls back to the built-in layout when the greedy one fails, mode
a picks among the legal ones. Any exception → the built-in layout with fallback "error: …". The env checks the plan again
with the game's own rules before it applies it (teacher2.mjs genPick).

CPU by default, --threads torch threads (OMP / MKL set before torch loads); requests are served one at a time per
process (several processes, as the scorer servers). Requests that queue up while one is decoded are decoded together
up to --max-batch states (default 1: none; batching changes a layout only through float rounding, 1 in 160 in a test).
--dev cuda (+ --bf16 1) runs on the GPU, where --max-batch 32 --batch-ms 2 batches the env workers' requests (not tested
on ROCm). Mode b costs about as much as the edit picker (~10 ms per request on one Mac thread), mode a K 16 ~7 times more
(models/gen/econ_gen/bench.txt).

usage: python serve_gen.py <generator.pt> [port=8850] [--mode b] [--K 16] [--gate 0.5] [--scorer models/scorer_v5r.pt]
       [--threads 1] [--dev cpu] [--max-batch 1] [--batch-ms 0] [--log file] [--dump requests.jsonl]
env: ECON_VERSION, SP_REPO (features.py), SH_TABLES (online.py; default stronghold-rs/tables[_<tag>].json)
"""
import os, sys, json, time, threading, argparse, queue

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('port', nargs='?', type=int, default=8850)
ap.add_argument('--mode', default='b', choices=['a', 'b']); ap.add_argument('--K', type=int, default=16)
ap.add_argument('--gate', type=float, default=0.5); ap.add_argument('--builtin', type=int, default=1)
ap.add_argument('--scorer', default=os.path.join(HERE, '..', '..', 'models', 'scorer_v5r.pt'))
ap.add_argument('--threads', type=int, default=int(os.environ.get('GEN_THREADS', 1)))
ap.add_argument('--dev', default='cpu'); ap.add_argument('--bf16', type=int, default=0)
ap.add_argument('--max-batch', type=int, default=1); ap.add_argument('--batch-ms', type=float, default=0.0)
ap.add_argument('--rate-b', type=int, default=1); ap.add_argument('--log', default=''); ap.add_argument('--dump', default='')
# --a-leader greedy (2026-12-13, placement plan): in mode a, leader rounds take the greedy layout (as mode b) and only the normal
# rounds go by the scorer — for a scorer trained on normal rounds alone (the ECON_GEN_LABEL records)
ap.add_argument('--a-leader', default='scorer', choices=['scorer', 'greedy'])
args = ap.parse_args()
# every request runs on a handler thread; the model runs on one worker thread, but OpenMP must not grab every core
os.environ['OMP_NUM_THREADS'] = str(args.threads); os.environ['MKL_NUM_THREADS'] = str(args.threads)

import numpy as np
import torch

torch.set_num_threads(args.threads)
sys.path.insert(0, HERE)
import common as C
import online as O
import policy as PL
import scorer_ref
from model import geometry
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

dev = torch.device(args.dev)
model, ck = O.load_gen(args.ckpt, dev)
scorer = scorer_ref.load_scorer(args.scorer, dev) if args.mode == 'a' or args.rate_b else None   # mode b without the rating needs no scorer
amp = (lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16)) if (args.bf16 and dev.type == 'cuda') else (lambda: torch.autocast(device_type='cpu', enabled=False))
TB = {'n': -1, 'tb': None}
NEG = -1e9
LOGF = open(args.log, 'a') if args.log else None
DUMPF = open(args.dump, 'a') if args.dump else None   # --dump: every request body (bench_gen.py replays them)


def tables():
    """range tables, rebuilt when a 自选 piece brought a range grid not seen before (online.EXTRA_RG)"""
    if TB['n'] != len(O.EXTRA_RG): TB['tb'] = O.range_tables(dev); TB['n'] = len(O.EXTRA_RG)
    return TB['tb']


def inv_cdf(p, u):
    """index drawn from the (unnormalised, non-negative) rows of p [B,n] with uniforms u [B]"""
    c = p.cumsum(1)
    v = (u.clamp(min=1e-7) * c[:, -1]).unsqueeze(1)
    return torch.searchsorted(c.contiguous(), v.contiguous()).squeeze(1).clamp(max=p.shape[1] - 1)


@torch.no_grad()
def decode_mixed(Bt, tb, greedy, U):
    """policy.decode with greedy rows (joint argmax over piece × tile × facing, as policy.decode 'greedy') and sampled rows
    (piece, then tile × facing, temperature 1, as policy.decode 'sample') in one batch; the samples use the uniforms
    U [B,P,2] (per-request streams). → cur_t, cur_d [B,T]"""
    bt = Bt.bt
    geo = geometry(tb, bt['frg'], bt['tiles'], bt['route'])
    cur_t, cur_d = Bt.init_cur()
    B, P = bt['fsl'].shape
    ar = torch.arange(B, device=cur_t.device)
    for k in range(P):
        with amp(): lpp, lpl, sel, legal, _ = PL.step_dists(model, bt, cur_t, cur_d, geo, Bt.xmask, Bt.prio)
        act = sel.any(1)
        if not act.any(): break
        NT4 = lpl.shape[2]
        joint = (lpp[:, :, None] + lpl).masked_fill(~(legal & sel[:, :, None]), NEG).reshape(B, -1)
        a = joint.argmax(1); ig = a // NT4; tdg = a % NT4
        i_s = inv_cdf(lpp.exp() * sel, U[:, k, 0])
        td_s = inv_cdf(lpl[ar, i_s].exp() * legal[ar, i_s], U[:, k, 1])
        i = torch.where(greedy, ig, i_s); td = torch.where(greedy, tdg, td_s)
        slot = torch.where(act, bt['fsl'][ar, i], torch.zeros_like(i))
        nt_, nd_ = PL.td_place(td, bt['tiles'].shape[1])   # the summon phase: the stay action (index NT·4) → −2
        cur_t[ar, slot] = torch.where(act, nt_, cur_t[ar, slot]); cur_d[ar, slot] = torch.where(act, nd_, cur_d[ar, slot])
    return cur_t, cur_d


def start_of(s):
    return [[p['uid'], p['at'], p.get('d') or 'RIGHT'] for p in s['pieces'] if p.get('at')]


ST = dict(requests=0, normal=0, leader=0, changed=0, src={}, fallback={}, illegal=0, illegal_reasons={}, unplaced=0,
          ms=dict(feats=0.0, decode=0.0, legal=0.0, rate=0.0, total=0.0), batches=0, batch_states=0, t0=time.time())
SLOCK = threading.Lock()


def bump(d, k, n=1): d[k] = d.get(k, 0) + n


def process(reqs):
    """reqs: list of request dicts → list of response dicts (same order)"""
    t0 = time.perf_counter(); tm = dict(feats=0.0, decode=0.0, legal=0.0, rate=0.0)
    out = [None] * len(reqs); live = []
    for j, r in enumerate(reqs):
        s = r['state']; r['start'] = start_of(s)
        r['mode'] = r.get('mode') or args.mode
        r['K'] = (int(r['K']) if r.get('K') is not None else args.K) if r['mode'] == 'a' else 0
        try: f, why = O.feats(s)
        except Exception as e: f, why = None, f'error {e!r}'[:160]
        if f is None: out[j] = dict(fb=f'feats: {why}'); continue
        r['f'] = f; live.append(j)
    tm['feats'] = time.perf_counter() - t0
    if live:
        t1 = time.perf_counter()
        tb = tables()
        rows, greedy, Us, owner = [], [], [], []
        for j in live:
            r = reqs[j]; n = 1 + r['K']; f = r['f']
            rng = np.random.default_rng(int(r.get('seed') or 0) & 0xFFFFFFFF)
            U = rng.random((n, len(f['fsl']), 2))
            for q in range(n): rows.append(f); greedy.append(q == 0); Us.append(U[q]); owner.append((j, q))
        Bt = O.Batch(rows, dev)
        Ut = np.full((len(rows), Bt.P, 2), 0.5)
        for b, u in enumerate(Us): Ut[b, :u.shape[0]] = u
        ct, cd = decode_mixed(Bt, tb, torch.as_tensor(greedy, device=dev), torch.as_tensor(Ut, dtype=torch.float32, device=dev))
        ct, cd = ct.cpu().numpy(), cd.cpu().numpy()
        tm['decode'] = time.perf_counter() - t1
        t1 = time.perf_counter()
        props = {j: [] for j in live}   # (plan, src)
        for b, (j, q) in enumerate(owner):
            r = reqs[j]
            plan = O.plan_of(r['state'], r['f']['kind'], Bt.tiles_np[b], ct[b], cd[b], rows=r['f'].get('rows'))
            src = 'greedy' if q == 0 else 'sample'
            if plan is None: props[j].append((None, src, 'unplaced')); continue
            why = O.plan_legal(r['state'], plan)
            props[j].append((plan if why is None else None, src, why))
        tm['legal'] = time.perf_counter() - t1
        t1 = time.perf_counter()
        items, meta = [], []
        for j in live:
            r = reqs[j]; s = r['state']
            seen = {C.plan_sig(r['start']): 0}; cand = [(r['start'], 'start')]
            for plan, src, why in props[j]:
                if plan is None: continue
                g = C.plan_sig(plan)
                if g in seen: continue
                seen[g] = len(cand); cand.append((plan, src))
            r['cand'] = cand
            g0 = props[j][0][0]; r['gidx'] = seen.get(C.plan_sig(g0), 0) if g0 is not None else 0
            if r['mode'] == 'a' or args.rate_b:
                items.append((s, [p for p, _ in cand] if r['mode'] == 'a' else [r['start']] + ([props[j][0][0]] if props[j][0][0] is not None else [])))
                meta.append(j)
        vals = dict(zip(meta, scorer_ref.rate(scorer, dev, items))) if items else {}
        tm['rate'] = time.perf_counter() - t1
        for j in live:
            r = reqs[j]; s = r['state']; cand = r['cand']; v = vals.get(j)
            nill = sum(1 for p, _, _ in props[j] if p is None)
            reasons = [why for p, _, why in props[j] if p is None]
            g_plan, _, g_why = props[j][0]
            if r['mode'] == 'a':
                k = int(np.argmax(v))
                if not args.builtin and len(cand) > 1: k = 1 + int(np.argmax(v[1:]))
                elif not s['boss'] and v[k] - v[0] <= args.gate: k = 0
                if s['boss'] and args.a_leader == 'greedy': k = r['gidx']
                fb = None if len(cand) > 1 or not nill else f'no legal proposal ({reasons[0]})'
                out[j] = dict(plan=cand[k][0], src=cand[k][1], vStart=float(v[0]), vPick=float(v[k]), fb=fb, nill=nill, reasons=reasons)
            else:
                if g_plan is None:
                    out[j] = dict(fb=f'greedy {g_why}', nill=nill, reasons=reasons, vStart=float(v[0]) if v is not None else None)
                else:
                    vp = float(v[1]) if v is not None and len(v) > 1 else (float(v[0]) if v is not None else None)
                    out[j] = dict(plan=g_plan, src='greedy', vStart=float(v[0]) if v is not None else None, vPick=vp, fb=None, nill=nill, reasons=reasons)
    ms = (time.perf_counter() - t0) * 1000
    res = []
    for j, r in enumerate(reqs):
        o = out[j]; s = r['state']
        plan = o.get('plan') or r['start']; src = o.get('src') or 'start'
        changed = C.plan_sig(plan) != C.plan_sig(r['start'])
        vs, vp = o.get('vStart'), o.get('vPick', o.get('vStart'))
        res.append(dict(plan=plan, src=src, changed=changed, mode=r['mode'], vStart=vs, vPick=vp,
                        gain=(vp - vs) if (vs is not None and vp is not None) else None, fallback=o.get('fb'), illegal=o.get('nill', 0), ms=round(ms, 1), plans=([p for p, _ in r['cand']] if r.get('plans') and 'cand' in r else None)))   # "plans": true (mode a): every sampled layout, for a battle search (teacher2.genSearch, sh_env ECON_GEN_SEARCH)
        with SLOCK:
            ST['requests'] += 1; ST['leader' if s.get('boss') else 'normal'] += 1; ST['changed'] += int(changed)
            bump(ST['src'], src)
            if o.get('fb'): bump(ST['fallback'], o['fb'].split(' (')[0][:60])
            ST['illegal'] += o.get('nill', 0)
            for why in o.get('reasons') or []:
                if why == 'unplaced': ST['unplaced'] += 1
                else: bump(ST['illegal_reasons'], str(why).split(' ')[-1][:40] if 'summon' not in str(why) else 'summon range')
    with SLOCK:
        for k, x in tm.items(): ST['ms'][k] += x * 1000
        ST['ms']['total'] += ms; ST['batches'] += 1; ST['batch_states'] += len(reqs)
    if LOGF:
        for r, o in zip(reqs, res):
            LOGF.write(json.dumps(dict(t=round(time.time(), 2), round=r['state'].get('round'), boss=r['state'].get('boss'), src=o['src'], changed=o['changed'],
                                       gain=o['gain'], fb=o['fallback'], ill=o['illegal'], ms=o['ms'], n=len(reqs))) + '\n')
        LOGF.flush()
    return res


Q = queue.Queue()


def worker():
    while True:
        batch = [Q.get()]
        if args.max_batch > 1:
            deadline = time.perf_counter() + args.batch_ms / 1000
            while len(batch) < args.max_batch:
                try: batch.append(Q.get(timeout=max(0.0, deadline - time.perf_counter())) if args.batch_ms > 0 else Q.get_nowait())
                except queue.Empty: break
        reqs = [b[0] for b in batch]
        try: res = process(reqs)
        except Exception as e:
            err = f'error: {e!r}'[:200]
            res = []
            for r in reqs:
                st = start_of(r['state']) if isinstance(r.get('state'), dict) else None
                res.append(dict(plan=st, src='start', changed=False, mode=r.get('mode') or args.mode, vStart=None, vPick=None, gain=None, fallback=err, illegal=0, ms=0) if st is not None else dict(error=err))
                with SLOCK: bump(ST['fallback'], 'error'); ST['requests'] += 1
        for (r, box), o in zip(batch, res): box['out'] = o; box['ev'].set()


threading.Thread(target=worker, daemon=True).start()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, code, out):
        b = json.dumps(out).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        with SLOCK: st = json.loads(json.dumps(ST))
        n = max(1, st['requests'])
        st['ms_per_request'] = {k: round(v / n, 2) for k, v in st['ms'].items()}; st['uptime_s'] = round(time.time() - st['t0'], 1)
        self.reply(200, st)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            req = json.loads(body)
            if not isinstance(req.get('state'), dict): raise ValueError('no state')
        except Exception as e: return self.reply(400, {'error': repr(e)})
        if DUMPF:
            with SLOCK: DUMPF.write(body.decode() + '\n'); DUMPF.flush()
        box = {'ev': threading.Event()}
        Q.put((req, box)); box['ev'].wait()
        o = box['out']
        self.reply(200 if 'plan' in o else 500, o)


print(f'generator {args.ckpt} ({ck["cfg"]["d"]}d L{ck["cfg"]["L"]}, {ck.get("stage", "?")} epoch {ck.get("epoch", "?")}) mode {args.mode} K {args.K} gate {args.gate} '
      f'scorer {os.path.basename(args.scorer) if scorer is not None else None} dev {dev} threads {args.threads} max-batch {args.max_batch}', flush=True)
print(f'serving on 127.0.0.1:{args.port}', flush=True)
ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()
