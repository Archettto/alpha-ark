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
        Format: b'SHGENRS1', u64 LE header length, the header (UTF-8 JSON: cfg, tensors [[name, shape, offset]], tab), then
        the float32 data (LE; offsets in floats). The tables depend on ECON_VERSION / SP_REPO / SH_TABLES: export with the
        environment the servers would run with. Terrain (2026-12-15): tab.terrain = train/terrain.py's table (ids, the stage
        names of its rows = stages_idx, per stage [[board index, id], …]); a checkpoint from before it is exported with the
        zero teremb tensor online.load_gen adds (the same layouts); sh_env adds the terrain embedding when the tensor is there.
        A bundle whose terrain weights are not all zero starts with b'SHGENRS2' instead, so an sh_env from before the terrain
        input (which would ignore them and decode other layouts than this generator) refuses it; one with zero terrain
        weights keeps b'SHGENRS1' (any sh_env decodes the same layouts from it).
ref     serve_gen.py's own responses to recorded requests (serve_gen.py --dump): its process() run in this process on one
        request at a time (as --max-batch 1), mode b and / or mode a with K samples and "plans" (the battle search's
        request) → one JSON line per request {i, b: response, a: response}; plus, with --feats, the generator inputs and the
        first decoding step's logits of every request (the Rust port's unit check).

usage: python export_gen_rs.py export <generator.pt> <out.bin>
       python export_gen_rs.py ref <generator.pt> <requests.jsonl> <out.jsonl> [--modes b,a] [--K 16] [--n 0] [--feats 0]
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
               terrain=TR.export_field(),
               src=dict(ckpt=os.path.abspath(ckpt), stage=ck.get('stage'), epoch=ck.get('epoch'), tables=O._tables_path()))
    assert cfg['FS'] == 8 + len(Fe.BOND) + len(Fe.GKEYS) and cfg['FG'] == 8 + 3 * len(Fe.BOND) and cfg['FE'] == len(Fe.EKEYS), cfg
    head = json.dumps(dict(cfg=cfg, tensors=tensors, tab=tab), ensure_ascii=False).encode()
    magic = b'SHGENRS2' if 'teremb.weight' in sd and bool(sd['teremb.weight'].any()) else b'SHGENRS1'
    with open(out, 'wb') as f:
        f.write(magic); f.write(struct.pack('<Q', len(head))); f.write(head)
        for b in blobs: f.write(b)
    print(f'{out} ({magic.decode()}): {off} floats, header {len(head)} bytes, cfg {cfg}, version {tab["version"]}, tables {tab["src"]["tables"]}')


def ref(ckpt, reqf, out, modes, K, n, feats):
    # serve_gen.py's process() in this process: its HTTP server replaced by a stub before the import runs it
    import http.server

    class _Stub:
        def __init__(self, *a, **k): pass
        def serve_forever(self): pass
    http.server.ThreadingHTTPServer = _Stub
    sys.argv = ['serve_gen.py', ckpt, '0', '--mode', 'b', '--K', str(K), '--rate-b', '0', '--threads', os.environ.get('GEN_THREADS', '1')]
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
                        plog, llog, legal, remaining = SG.model(bt, cur_t, cur_d, geo)
                        lpp, lpl, sel, lg, _ = PL.step_dists(SG.model, bt, cur_t, cur_d, geo, Bt.xmask, Bt.prio)
                    L = lambda x: x.detach().cpu().numpy().tolist()
                    line['feats'] = dict({k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in f.items() if k not in ('xm', 'note')},
                                         xm=(f['xm'].tolist() if f['xm'] is not None else None), note=f['note'],
                                         geo=L(geo[0]), plog=L(plog[0]), llog=L(llog[0]), lpp=L(lpp[0]), sel=L(sel[0]), cur_t=L(cur_t[0]), cur_d=L(cur_d[0]))
            fo.write(json.dumps(line) + '\n')
            if (i + 1) % 100 == 0: print(f'{i + 1}/{len(reqs)}', flush=True)
    print(f'{out}: {len(reqs)} requests, modes {modes}, K {K}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['export', 'ref'])
    ap.add_argument('ckpt'); ap.add_argument('a1'); ap.add_argument('a2', nargs='?')
    ap.add_argument('--modes', default='b,a'); ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--feats', type=int, default=0)
    args = ap.parse_args()
    if args.cmd == 'export': export(args.ckpt, args.a1)
    else: ref(args.ckpt, args.a1, args.a2, args.modes.split(','), args.K, args.n, args.feats)
