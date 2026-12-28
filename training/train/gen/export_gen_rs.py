# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""The placement generator for the Rust env (stronghold-rs src/gen.rs, sh_env ECON_GEN_RS=<file>, 2026-12-03): sh_env
decodes the layout in its own game threads instead of asking serve_gen.py over HTTP.

export  one binary file: the checkpoint's weights (float32; the id embedding widened for operators the V3_1 index never saw,
        as online.load_gen) and every static table serve_gen.py's feature construction reads — features.py's index spaces of
        this ECON_VERSION, the chess records' feature fields, the stages' ground paths, the evaluator's placement / summon
        tables (SH_TABLES) — so sh_env builds the same inputs from the same state (teacher2 stateOf / teach.rs state_of).
        Summons (2026-12-18, model summon / online SUMMON): a generator with the summon phase adds sumemb / gate, cfg.summon = 1,
        tab.sumids (the token id of each embedding row) and tab.tok_range (each token's own range grid, per summoner), and starts
        with b'SHGENRS4' (an sh_env from before the phase refuses it): sh_env then fields the summons of a state that carries them.
        Format: b'SHGENRS1', u64 LE header length, the header (UTF-8 JSON: cfg, tensors [[name, shape, offset]], tab), then
        the float32 data (LE; offsets in floats). The tables depend on ECON_VERSION / SP_REPO / SH_TABLES: export with the
        environment the servers would run with. Terrain (2026-12-15): tab.terrain = train/terrain.py's table (ids, the stage
        names of its rows = stages_idx, per stage [[board index, id], …]); a checkpoint from before it is exported with the
        zero teremb tensor online.load_gen adds (the same layouts); sh_env adds the terrain embedding when the tensor is there.
        A bundle whose terrain weights are not all zero starts with b'SHGENRS2' instead, so an sh_env from before the terrain
        input (which would ignore them and decode other layouts than this generator) refuses it; one with zero terrain
        weights keeps b'SHGENRS1' (any sh_env decodes the same layouts from it).
        Layer potential (2026-12-17, model lp / lpfeat.py): a generator with non-zero lpg / lpp weights adds them, cfg.lp = 1 and
        tab.lp = its frozen table (ck['lptab'], layerpot.export_table()) and starts with b'SHGENRS3' (an sh_env without
        src/lpfeat.rs refuses it); with zero lp weights they are left out (SHGENRS1 / 2: the same layouts).
        Routes: a generator trained on the ways the enemies really take has cfg.routes = 2 and starts with
        b'SHGENRS5', whatever else it has (an sh_env from before src/ways.rs refuses it).
ref     serve_gen.py's own responses to recorded requests (serve_gen.py --dump): its process() run in this process on one
        request at a time (as --max-batch 1), mode b and / or mode a with K samples and "plans" (the battle search's
        request) → one JSON line per request {i, b: response, a: response}; plus, with --feats, the generator inputs and the
        first decoding step's logits of every request (the Rust port's unit check).

usage: python export_gen_rs.py export <generator.pt> <out.bin>
       python export_gen_rs.py ref <generator.pt> <requests.jsonl> <out.jsonl> [--modes b,a] [--K 16] [--n 0] [--feats 0] [--step k]
       python export_gen_rs.py cmp <ref.jsonl> <sh_gen --debug out.jsonl>     (ref --feats against sh_gen --debug, the same --step k)
  --step k: the logits of the decoding step after the first k fielded operators stand on their built-in tiles (0: the first
  step); ref --feats also dumps lpv / lpk.
env: ECON_VERSION, SP_REPO, SH_TABLES (as serve_gen.py)
"""
import os, sys, json, struct, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def export(ckpt, out):
    import numpy as np
    import torch
    import common as C
    import online as O
    Fe = C.Fe
    model, ck = O.load_gen(ckpt, torch.device('cpu'))
    cfg = dict(model.cfg)
    sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    lp_on = bool(cfg.get('lp')) and any(bool(sd[k].any()) for k in ('lpg.weight', 'lpp.weight') if k in sd)
    if not lp_on:   # zero (or no) lp weights: left out, a bundle any sh_env reads (the same layouts)
        for k in ('lpg.weight', 'lpp.weight'): sd.pop(k, None)
        cfg.pop('lp', None)
    elif ck.get('lptab') is None: raise SystemExit(f'{ckpt}: lp weights but no frozen table (ck["lptab"])')
    sm_on = bool(cfg.get('summon'))   # the summon phase (2026-12-18): its tensors, the token order of the embedding and the tokens' range grids
    tensors, blobs, off = [], [], 0
    for k, v in sd.items():
        a = v.numpy().astype('<f4').ravel()
        tensors.append([k, list(v.shape), off]); blobs.append(a.tobytes()); off += a.size
    chess = {}
    for cid, c in Fe.chess.items():
        gk = []
        for g in c.get('garrisonIds') or []:
            gg = Fe.GAR.get(g)
            j = Fe.GKI.get(f"{gg['eventType']}:{gg['effectKey']}") if gg else None
            if j is not None: gk.append(j)
        chess[cid] = dict(sid=int(Fe.BASEI.get(c.get('baseId') or cid, 0)), tier=c.get('tier'), position=c.get('position'),
                          hitfly=bool(c.get('canHitFly')), bonds=[b for b in (c.get('bonds') or [])], gk=gk,
                          rg=[[int(a), int(b)] for a, b in C.range_offsets(cid)], pcls=int(C.place_class(cid)))
    tab_chess = {cid: dict(place=r.get('place', 'all'), tokens=sorted(O.CHESS_TOKENS.get(cid, ())), owner=[list(g) for g in O.OWNER_GRID.get(cid, [])])
                 for cid, r in O.TAB['chess'].items()}
    stages = {sid: {k: [[int(t[0]), int(t[1])] for t in v] for k, v in (st.get('groundPaths') or {}).items()} for sid, st in Fe.stages.items()}
    import terrain as TR
    tab = dict(version=Fe.version.VERSION, T=C.T, NR=C.NR, NC=C.NC,
               bond=list(Fe.BOND), ngk=len(Fe.GKEYS), basei={k: int(v) for k, v in Fe.BASEI.items()},
               eki={k: int(v) for k, v in Fe.EKI.items()}, ne=len(Fe.EKEYS), stages_idx=list(Fe.STAGES), bosses=list(Fe.bosses_list),
               chess=chess, stages=stages, tab_chess=tab_chess,
               tab_tokens={k: v.get('place', 'all') for k, v in O.TAB['tokens'].items()},
               tok_inside=sorted(O.TOK_INSIDE), tok_outside=sorted(O.TOK_OUTSIDE), adj_token=O.ADJ_TOKEN,
               log1p=[float(x) for x in np.log1p(np.arange(4097, dtype=np.float32))],   # numpy's float32 log1p of the enemy counts
               terrain=TR.export_field(), **({'lp': ck['lptab']} if lp_on else {}),
               **({'sumids': list(O.sum_ids()),
                   'tok_range': {tid: dict(g=[[int(a), int(b)] for a, b in (t.get('rangeGrid') or [])],
                                           v={o: [[int(a), int(b)] for a, b in (v.get('rangeGrid') or [])] for o, v in (t.get('variants') or {}).items() if v.get('rangeGrid')})
                                 for tid, t in O.TOKDATA.items() if isinstance(t, dict)}} if sm_on else {}),
               src=dict(ckpt=os.path.basename(ckpt), stage=ck.get('stage'), epoch=ck.get('epoch'), tables=os.path.basename(O._tables_path())))   # names only: bundles are published
    if cfg.get('routes', 1) == 1: cfg.pop('routes', None)
    assert cfg['FS'] == 8 + len(Fe.BOND) + len(Fe.GKEYS) and cfg['FG'] == 8 + 3 * len(Fe.BOND) and cfg['FE'] == len(Fe.EKEYS), cfg
    head = json.dumps(dict(cfg=cfg, tensors=tensors, tab=tab), ensure_ascii=False).encode()
    magic = b'SHGENRS5' if cfg.get('routes') == 2 else b'SHGENRS4' if sm_on else b'SHGENRS3' if lp_on else (b'SHGENRS2' if 'teremb.weight' in sd and bool(sd['teremb.weight'].any()) else b'SHGENRS1')
    with open(out, 'wb') as f:
        f.write(magic); f.write(struct.pack('<Q', len(head))); f.write(head)
        for b in blobs: f.write(b)
    print(f'{out} ({magic.decode()}): {off} floats, header {len(head)} bytes, cfg {cfg}, version {tab["version"]}, tables {tab["src"]["tables"]}')


def ref(ckpt, reqf, out, modes, K, n, feats, step=0):
    # serve_gen.py's process() in this process: its HTTP server replaced by a stub before the import runs it
    import http.server

    class _Stub:
        def __init__(self, *a, **k): pass
        def serve_forever(self): pass
    http.server.ThreadingHTTPServer = _Stub
    sys.argv = ['serve_gen.py', ckpt, '0', '--mode', 'b', '--K', str(K), '--rate-b', '0', '--threads', os.environ.get('GEN_THREADS', '1')] + (['--scorer', os.environ['GEN_SCORER']] if os.environ.get('GEN_SCORER') else [])
    import scorer_ref as _SR   # no v5r scorer file here: the replies this check reads (mode b without rating, mode a with "plans") do not use it
    if not os.path.exists(os.environ.get('GEN_SCORER') or os.path.join(HERE, '..', '..', 'models', 'scorer_v5r.pt')): _SR.load_scorer = lambda *a, **k: None; _SR.rate = lambda sc, dev, items: [__import__('numpy').zeros(len(pl)) for _, pl in items]   # (mode a's pick is then arbitrary; its "plans" list is what sh_gen compares)
    import serve_gen as SG
    import torch
    import online as O
    import policy as PL
    from model import geometry
    reqs = [json.loads(l) for l in open(reqf)]
    if n: reqs = reqs[:n]
    with open(out, 'w') as fo:
        for i, rq in enumerate(reqs):
            line = dict(i=i, seed=rq.get('seed'))
            if 'b' in modes:
                r = dict(rq); r['mode'] = 'b'; r.pop('K', None); r.pop('plans', None)
                line['b'] = SG.process([json.loads(json.dumps(r))])[0]
            if 'a' in modes:
                r = dict(rq); r['mode'] = 'a'; r['K'] = K; r['plans'] = True
                line['a'] = SG.process([json.loads(json.dumps(r))])[0]
            if feats:
                f, why = O.feats(rq['state'])
                if f is None: line['feats'] = dict(fb=why)
                else:
                    Bt = O.Batch([f], SG.dev); tb = SG.tables(); bt = Bt.bt
                    with torch.no_grad():
                        geo = geometry(tb, bt['frg'], bt['tiles'], bt['route'])
                        cur_t, cur_d = Bt.init_cur()
                        for sl in f['fsl'][:step]:
                            if f['ys'][sl] >= 0: cur_t[0, sl] = int(f['ys'][sl]); cur_d[0, sl] = int(f['ds'][sl])   # (a summon slot has no built-in tile)
                        if 'late' in bt: plog, llog, legal, remaining, glog = SG.model(bt, cur_t, cur_d, geo, ret_gate=True)
                        else: plog, llog, legal, remaining = SG.model(bt, cur_t, cur_d, geo); glog = None
                        lpp, lpl, sel, lg, _ = PL.step_dists(SG.model, bt, cur_t, cur_d, geo, Bt.xmask, Bt.prio)
                    L = lambda x: x.detach().cpu().numpy().tolist()
                    if glog is not None: line['sm'] = dict(glog=L(glog[0]), lpl=L(lpl[0]), legal=L(lg[0]))
                    line['feats'] = dict({k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in f.items() if k not in ('xm', 'note', 'rows')}, step=step,
                                         xm=(f['xm'].tolist() if f['xm'] is not None else None), note=f['note'],
                                         geo=L(geo[0]), plog=L(plog[0]), llog=L(llog[0]), lpp=L(lpp[0]), sel=L(sel[0]), cur_t=L(cur_t[0]), cur_d=L(cur_d[0]))
            fo.write(json.dumps(line) + '\n')
            if (i + 1) % 100 == 0: print(f'{i + 1}/{len(reqs)}', flush=True)
    print(f'{out}: {len(reqs)} requests, modes {modes}, K {K}')


def cmp(reff, dbgf, tol=1e-4):
    """ref --feats against sh_gen --debug (the same requests and --step): lpv / lpk equal, the selectable pieces equal, the piece
    logits and every legal entry's place logit within tol"""
    import numpy as np
    n = bad = nent = 0; mp = ml = 0.0; msm = [0.0, 0.0]; nsm = [0, 0]
    for lr, ld in zip(open(reff), open(dbgf)):
        r = json.loads(lr).get('feats') or {}; d = json.loads(ld)
        if 'fb' in r or 'fb' in d:
            if ('fb' in r) != ('fb' in d): bad += 1; print('fallback differs', r.get('fb'), d.get('fb'))
            continue
        n += 1
        if 'lpv' in r or 'lpv' in d:
            if not (np.array_equal(np.asarray(r.get('lpv'), np.float32).ravel(), np.asarray(d.get('lpv'), np.float32).ravel()) and list(r.get('lpk')) == list(d.get('lpk'))):
                bad += 1; print('lpv / lpk differ in request', n - 1)
        sel = [bool(x) for x in r['sel']]
        if sel != [bool(x) for x in d['sel']]: bad += 1; print('sel differs in request', n - 1); continue
        sm = json.loads(lr).get('sm')
        if (sm is not None) != ('late' in d): bad += 1; print('summon phase on one side only in request', n - 1); continue
        if sm is not None:   # the summon phase: the slots, the rule inputs, the gate and every legal entry's log-probability (the stay action too)
            for k in ('late', 'sm_own', 'sm_rule', 'smid'):
                a_, b_ = [int(x) for x in r[k]], [int(x) for x in d[k]]   # (smid: Python has all T slots, sh_gen the real ones)
                if a_[:len(b_)] != b_ or any(a_[len(b_):]): bad += 1; print(k, 'differs in request', n - 1)
            for p, ok in enumerate(sel):
                if not ok: continue
                leg = [td for td, x in enumerate(sm['legal'][p]) if x]
                if leg != [int(td) for td, _ in d['rows'][p]]: bad += 1; print('legal entries differ in request', n - 1, 'slot', p); continue
                nsm[0] += len(leg)
                for td, v in d['rows'][p]: msm[0] = max(msm[0], abs(sm['lpl'][p][int(td)] - v))
                if r['late'][p]: msm[1] = max(msm[1], abs(sm['glog'][p] - d['glog'][p])); nsm[1] += 1
        for p, ok in enumerate(sel):
            if not ok: continue
            mp = max(mp, abs(r['plog'][p] - d['plog'][p]))
            ll = np.asarray(r['llog'][p], np.float64).reshape(-1)
            for td, v in d['raw'][p]:
                nent += 1; ml = max(ml, abs(ll[td] - v))
    ok = bad == 0 and mp < tol and ml < tol and n > 0 and msm[0] < tol and msm[1] < tol
    print(f'cmp: {n} requests, {nent} legal entries; max |Δ piece logit| {mp:.3g}, max |Δ place logit| {ml:.3g}'
          + (f'; summon phase: {nsm[0]} entries max |Δ log p| {msm[0]:.3g}, {nsm[1]} gates max |Δ| {msm[1]:.3g}' if nsm[0] else '') + f'; mismatches {bad} -> {"OK" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['export', 'ref', 'cmp'])
    ap.add_argument('ckpt'); ap.add_argument('a1'); ap.add_argument('a2', nargs='?')
    ap.add_argument('--modes', default='b,a'); ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--feats', type=int, default=0); ap.add_argument('--step', type=int, default=0)
    args = ap.parse_args()
    if args.cmd == 'export': export(args.ckpt, args.a1)
    elif args.cmd == 'cmp': sys.exit(0 if cmp(args.ckpt, args.a1) else 1)
    else: ref(args.ckpt, args.a1, args.a2, args.modes.split(','), args.K, args.n, args.feats, args.step)
