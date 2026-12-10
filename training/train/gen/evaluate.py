"""Offline evaluation of the generator on held-out states: match with the teacher's best / the built-in layout, distance
from the built-in layout, and the v5r scorer's rating of the generated layouts vs the built-in vs the teacher's best
(plus the simulated objective where a generated layout equals one the teacher evaluated)."""
import json, time
import numpy as np
import torch

import common as C
from model import geometry, decode
import scorer_ref


def load_raw(path, keys=None):
    keys = None if keys is None else set(int(k) for k in keys)
    out = {}
    with open(path) as f:
        for line in f:
            k = int(line[5:line.index(',')])          # lines start with {"k":<int>,
            if keys is not None and k not in keys: continue
            out[k] = json.loads(line)
    return out


def plan_of(state, tiles, cur_t, cur_d):
    """generated slots -> [[uid, 'r,c', dir], ...] (chess pieces placed by the generator, tokens where they stand)"""
    pieces = state['pieces'][:C.T]
    plan = []
    for i, p in enumerate(pieces):
        if p.get('kind'):
            if p.get('at'): plan.append([p['uid'], p['at'], p.get('d') or 'RIGHT'])
            continue
        if cur_t[i] < 0: continue
        plan.append([p['uid'], C.tile_key(int(tiles[cur_t[i]])), C.DIRS[int(cur_d[i])]])
    return plan


def layout_diff(a, b):
    """(pieces on another tile, pieces on the same tile with another facing) between two plans of the same pieces"""
    A = {u: (k, d) for u, k, d in a}; moved = turned = 0
    for u, k, d in b:
        if u not in A: moved += 1; continue
        if A[u][0] != k: moved += 1
        elif A[u][1] != d: turned += 1
    return moved, turned


@torch.no_grad()
def generate(model, data, idx, K=16, temp=1.0, bs=512, seed=0, dev=None, rows=1024):
    """greedy + K sampled layouts for state indices idx → (greedy (t, d) [n,T] numpy, samples (t, d) [n,K,T], logp [n,K])"""
    dev = dev or data.dev
    model.eval()
    g = torch.Generator(device=dev); g.manual_seed(seed)
    gt, gd, st, sd, lp = [], [], [], [], []
    for a in range(0, len(idx), bs):
        ii = torch.as_tensor(idx[a:a + bs], device=dev, dtype=torch.long)
        bt = data.batch(ii)
        geo = geometry(data.tb, bt['frg'], bt['tiles'], bt['route'])
        t, d, _ = decode(model, bt, geo, 'greedy')
        gt.append(t.cpu().numpy()); gd.append(d.cpu().numpy())
    sb = max(1, rows // max(1, K))
    for a in range(0, len(idx) if K else 0, sb):
        ii = torch.as_tensor(idx[a:a + sb], device=dev, dtype=torch.long)
        rep = ii.repeat_interleave(K)
        bt = data.batch(rep); geo = geometry(data.tb, bt['frg'], bt['tiles'], bt['route'])
        t, d, l = decode(model, bt, geo, 'sample', temp, g)
        st.append(t.view(len(ii), K, -1).cpu().numpy()); sd.append(d.view(len(ii), K, -1).cpu().numpy()); lp.append(l.view(len(ii), K).cpu().numpy())
    model.train()
    cat = lambda L: np.concatenate(L) if L else None
    return cat(gt), cat(gd), cat(st), cat(sd), cat(lp)


JS_DIRS = ['RIGHT', 'UP', 'DOWN', 'LEFT']


def legal_of(s):
    out = {}
    for p in s['pieces']:
        if p.get('kind') or not p.get('at'): continue
        pc = C.place_class(p['id'])
        out[p['uid']] = [k for k, v in s['deployMap'] if C.legal_tile(pc, C.T_MELEE if v == 'melee' else C.T_RANGED)]
    return out


def edit(plan, legal, rng):
    """one random move / swap / rotate (exp/teacher2.mjs pick: edit)"""
    cand = {u: [k, d] for u, k, d in plan}
    occ = {k: u for u, (k, d) in cand.items()}
    F = [u for u in cand if u in legal]
    if not F: return None
    u = F[int(rng.random() * len(F))]; mv = rng.random()
    if mv < 0.4:
        free = [k for k in legal[u] if k not in occ]
        if not free: return None
        cand[u][0] = free[int(rng.random() * len(free))]
        if rng.random() < 0.5: cand[u][1] = JS_DIRS[int(rng.random() * 4)]
    elif mv < 0.7:
        v = F[int(rng.random() * len(F))]
        if v == u: return None
        ku, kv = cand[u][0], cand[v][0]
        if kv not in legal[u] or ku not in legal[v]: return None
        cand[u][0], cand[v][0] = kv, ku
    else:
        ds = [x for x in JS_DIRS if x != cand[u][1]]; cand[u][1] = ds[int(rng.random() * len(ds))]
    return [[u, k, d] for u, (k, d) in cand.items()]


def edit_pick(states, scorer, dev, rng, gate=0.5):
    """the current scorer picker (exp/teacher2.mjs pick): the built-in layout + 63 random 1-step edits (leader rounds:
    1–2 steps and 3 refinement rounds of 8 edits around the top 6); normal rounds change only for a predicted gain > gate.
    → per state (scorer value of the pick, number of candidates scored)"""
    pool = []
    for s in states:
        lg = legal_of(s); boss = bool(s['boss'])
        def mutate(p, lg=lg, boss=boss):
            k = 1 if not boss else (2 if rng.random() < 0.4 else 1)
            for _ in range(k): p = edit(p, lg, rng) or p
            return p
        pool.append(dict(s=s, mut=mutate, seen=set(), plans=[], vals=[]))
    def add(new):
        items = []
        for st, plans in zip(pool, new):
            fresh = []
            for p in plans:
                g = C.plan_sig(p)
                if g in st['seen']: continue
                st['seen'].add(g); fresh.append(p)
            items.append((st['s'], fresh))
        vals = scorer_ref.rate(scorer, dev, items)
        for st, (s_, fresh), v in zip(pool, items, vals): st['plans'] += fresh; st['vals'] += list(v)
    add([[st['s']['start']] + [st['mut'](st['s']['start']) for _ in range(63)] for st in pool])
    for _ in range(3):
        add([[st['mut'](st['plans'][j]) for j in np.argsort(st['vals'])[::-1][:6] for _ in range(8)] if st['s']['boss'] else [] for st in pool])
    out = []
    for st in pool:
        v = np.array(st['vals']); j = int(v.argmax())
        if not st['s']['boss'] and v[j] - v[0] <= gate: j = 0
        out.append((float(v[j]), len(v), j != 0))
    return out


def offline_eval(model, data, idx, raws, scorer, dev, K=16, temp=1.0, log=print, label='val', picker=False, gate=0.5):
    t0 = time.time()
    idx = np.array([k for k in idx if k in raws])
    gt, gd, st, sd, _ = generate(model, data, idx, K, temp, dev=dev)
    t1 = time.time()
    dm = data.A['dm'][torch.as_tensor(idx, device=dev, dtype=torch.long)].long().cpu().numpy()
    tiles_tab = data.tb.dm_tiles.cpu().numpy()
    items, recs = [], []
    for n, k in enumerate(idx):
        r = raws[k]; s = r['state']; tl = tiles_tab[dm[n]]
        g = plan_of(s, tl, gt[n], gd[n])
        smp = [plan_of(s, tl, st[n, j], sd[n, j]) for j in range(K)] if K else []
        plans = [s['start'], s['best'], g] + smp
        items.append((s, plans)); recs.append((r, g, smp))
    vals = scorer_ref.rate(scorer, dev, items)
    t2 = time.time()
    ep = edit_pick([r[0]['state'] for r in recs], scorer, dev, np.random.RandomState(0)) if picker else [None] * len(recs)
    t3 = time.time()
    R = {'normal': [], 'boss': []}
    srcs = data.meta[idx, 4]
    for (r, g, smp), v, epk, src in zip(recs, vals, ep, srcs):
        s = r['state']; sims = r['sims']
        chess = {p['uid'] for p in s['pieces'] if not p.get('kind')}
        sig = lambda p: C.plan_sig(p)
        sg, ss, sb = sig(g), sig(s['start']), sig(s['best'])
        ms = C.multiset_sig(s, g); mb = C.multiset_sig(s, s['best']); mst = C.multiset_sig(s, s['start'])
        mv, tu = layout_diff(s['start'], g)
        nf = sum(1 for u, *_ in s['start'] if u in chess)
        bt_by = {u: (k, d) for u, k, d in s['best']}
        tile_ok = sum(1 for u, k, d in g if u in chess and bt_by.get(u, (None,))[0] == k) / max(1, nf)
        td_ok = sum(1 for u, k, d in g if u in chess and bt_by.get(u) == (k, d)) / max(1, nf)
        v0, vb, vg = v[0], v[1], v[2]; vs = v[3:]
        sim_s = sims.get(ss, [np.nan])[0]; sim_g = sims.get(sg, [np.nan])[0]
        smp_sigs = [C.multiset_sig(s, p) for p in smp]
        row = dict(eq_best=float(ms == mb), eq_start=float(ms == mst), best_is_start=float(mb == mst), tile_ok=tile_ok, td_ok=td_ok,
                   moved=mv / max(1, nf), turned=tu / max(1, nf), moved_n=mv, nf=nf,
                   v_start=v0, v_best=vb, v_greedy=vg, v_smean=float(np.mean(vs)) if len(vs) else np.nan, v_smax=float(np.max(vs)) if len(vs) else np.nan,
                   v_pick=float(max(v0, np.max(vs))) if len(vs) else np.nan,
                   smp_eq_best=float(np.mean([x == mb for x in smp_sigs])) if smp_sigs else np.nan,
                   smp_eq_start=float(np.mean([x == mst for x in smp_sigs])) if smp_sigs else np.nan,
                   smp_unique=len(set(smp_sigs)) if smp_sigs else 0,
                   smp_moved=float(np.mean([layout_diff(s['start'], p)[0] / max(1, nf) for p in smp])) if smp else np.nan,
                   sim_cov=float(not np.isnan(sim_g)), d_sim=(sim_g - sim_s) if not (np.isnan(sim_g) or np.isnan(sim_s)) else np.nan,
                   d_sim_best=(sims.get(sb, [np.nan])[0] - sim_s), src=int(src))
        if epk is not None:   # generator + scorer picker: built-in, greedy and the samples, same gate as the edit picker
            cand = np.concatenate([[v0, vg], vs]); j = int(cand.argmax())
            if not s['boss'] and cand[j] - v0 <= gate: j = 0
            row.update(v_editpick=epk[0], editpick_changed=float(epk[2]), editpick_n=epk[1], v_genpick=float(cand[j]), genpick_changed=float(j != 0))
        R['boss' if s['boss'] else 'normal'].append(row)
    out = {}
    for kind, rows in R.items():
        if not rows: continue
        M = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        M['n'] = len(rows)
        out[kind] = M
        log(f"[{label}] {kind:6s} n={len(rows)}  greedy = teacher-best {100*M['eq_best']:.1f}% (teacher-best = built-in {100*M['best_is_start']:.1f}%), "
            f"= built-in {100*M['eq_start']:.1f}%; pieces on the best's tile {100*M['tile_ok']:.1f}%, tile+facing {100*M['td_ok']:.1f}%; "
            f"moved vs built-in {100*M['moved']:.1f}% of pieces, turned {100*M['turned']:.1f}%")
        log(f"[{label}] {kind:6s} v5r rating vs built-in: teacher-best {M['v_best']-M['v_start']:+.4f}, greedy {M['v_greedy']-M['v_start']:+.4f}, "
            f"sample mean {M['v_smean']-M['v_start']:+.4f}, best of {K} samples {M['v_smax']-M['v_start']:+.4f} (built-in {M['v_start']:.4f}); "
            f"samples = best {100*M['smp_eq_best']:.1f}%, = built-in {100*M['smp_eq_start']:.1f}%, unique {M['smp_unique']:.1f}/{K}, moved {100*M['smp_moved']:.1f}%; "
            f"simulated: greedy found among evaluated {100*M['sim_cov']:.1f}%, Δsim vs built-in there {M['d_sim']:+.4f} (teacher-best {M['d_sim_best']:+.4f})")
        by = {}
        for r in rows: by.setdefault(r['src'], []).append(r)
        log(f"[{label}] {kind:6s} by data source (v1 rule AI, v2 full2, v3/v4 full6a): " + '; '.join(
            f"v{k} n={len(rr)} teacher-best {np.mean([x['v_best'] - x['v_start'] for x in rr]):+.3f} greedy {np.mean([x['v_greedy'] - x['v_start'] for x in rr]):+.3f} "
            f"best-of-{K} {np.nanmean([x['v_smax'] - x['v_start'] for x in rr]):+.3f} = best {100*np.mean([x['eq_best'] for x in rr]):.0f}% = built-in {100*np.mean([x['eq_start'] for x in rr]):.0f}%"
            for k, rr in sorted(by.items())))
        M['by_src'] = {int(k): {'n': len(rr), **{q: float(np.nanmean([x[q] for x in rr])) for q in ('v_start', 'v_best', 'v_greedy', 'v_smean', 'v_smax', 'eq_best', 'eq_start', 'moved')}} for k, rr in by.items()}
        if picker:
            log(f"[{label}] {kind:6s} picks (v5r rating vs built-in): edit picker (built-in + 63 edits{', 3 refinements' if kind == 'boss' else ', gate ' + str(gate)}, "
                f"{M['editpick_n']:.0f} candidates, changed {100*M['editpick_changed']:.1f}%) {M['v_editpick']-M['v_start']:+.4f}; "
                f"generator picker (built-in + greedy + {K} samples, changed {100*M['genpick_changed']:.1f}%) {M['v_genpick']-M['v_start']:+.4f}")
    log(f'[{label}] eval {len(idx)} states: generation {t1-t0:.0f}s, scoring {t2-t1:.0f}s' + (f', edit picker {t3-t2:.0f}s' if picker else ''))
    return out
