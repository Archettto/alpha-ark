# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""The placement scorer (scorer_ref.Scorer: v5r, or one trained on the ECON_GEN_LABEL records) for stronghold-rs (2026-12-13).

    python export_scorer_rs.py export <scorer.pt> <out.bin>
        Format: b'SHSCORE1', u64 LE header length, the header (UTF-8 JSON: cfg {nb, d, L, heads, FS, FG, FE, G, YS, LAM},
        tensors [[name, shape, offset in floats]]), then the float32 LE weights. The embedding of the bases is widened to
        len(features.BASES) + 1 as scorer_ref.load_scorer does (new operators get the mean embedding), so export with the
        game data the engine runs (ECON_VERSION / SP_REPO). The engine reads the state features with the generator's tables
        (ECON_GEN_RS: the same features.py index spaces), so FS / FG / FE must match the generator's. Terrain (2026-12-15):
        header `terrain` = train/terrain.py's table (ids, the stage names of its rows, per stage [[board index, id], …]); a
        checkpoint from before it is exported with the zero teremb tensor scorer_ref.load_scorer adds (the same ratings).
        With terrain weights not all zero the file starts with b'SHSCORE2' (an sh_env from before the terrain input refuses it
        instead of rating without them); zero ones keep b'SHSCORE1'.
    python export_scorer_rs.py ref <scorer.pt> <requests.jsonl> <out.jsonl>
        requests: one JSON object per line {"state": <stateOf>, "plans": [plan, …]} (an ECON_GEN_LABEL record works too: its
        own fields are the state and its cands' plans are the plans); out: {"pn": [[4]…], "pb": [[3]…]} per line, the network's
        raw heads (scorer_ref.rate's inputs, before the objective) — stronghold-rs `sh_env scorer_ref` writes the same.
env: ECON_VERSION, SP_REPO (as features.py)
"""
import json, struct, sys
import numpy as np
import torch

import common as C
import scorer_ref as SR
import terrain as TR
Fe = C.Fe


def export(ckpt, out):
    m = SR.load_scorer(ckpt, 'cpu')
    sd = m.state_dict()
    d = sd['tok.0.weight'].shape[0]; L = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})
    cfg = dict(nb=sd['idemb.weight'].shape[0], d=d, L=L, heads=m.enc.layers[0].self_attn.num_heads, FS=SR.FS, FG=SR.FG, FE=SR.FE, G=SR.G,
               YS=[float(x) for x in SR.YS], LAM=C.LAM, LEADER_W=getattr(m, 'leader_w', 0.2), version=Fe.version.VERSION)
    tensors, blobs, off = [], [], 0
    for k, v in sd.items():
        a = v.detach().float().contiguous().numpy().astype('<f4')
        tensors.append([k, list(v.shape), off]); blobs.append(a.tobytes()); off += a.size
    head = json.dumps(dict(cfg=cfg, tensors=tensors, terrain=TR.export_field()), ensure_ascii=False).encode()
    magic = b'SHSCORE2' if 'teremb.weight' in sd and bool(sd['teremb.weight'].any()) else b'SHSCORE1'
    with open(out, 'wb') as f:
        f.write(magic); f.write(struct.pack('<Q', len(head))); f.write(head)
        for b in blobs: f.write(b)
    print(f'{out} ({magic.decode()}): {off} floats, header {len(head)} bytes, cfg {cfg}')


@torch.no_grad()
def ref(ckpt, reqs, out):
    m = SR.load_scorer(ckpt, 'cpu')
    G = SR.G
    with open(reqs) as fi, open(out, 'w') as fo:
        for line in fi:
            r = json.loads(line)
            if 'state' in r: s, plans = r['state'], r['plans']
            else: s, plans = r, [c['plan'] for c in r['cands']]
            st = Fe.encode_state(s)
            enc = [Fe.encode_cand(st, p) for p in plans]
            n = len(enc)
            rep = lambda a, dt: torch.as_tensor(np.stack([a] * n), dtype=dt)
            sid = rep(st['sid'], torch.long); sf = rep(st['sf'], torch.float32); mask = rep(st['smask'], torch.float32); gl = rep(st['gl'], torch.float32)
            ecnt = rep(np.log1p(st['ecnt']), torch.float32)
            stage = torch.full((n,), st['stage'], dtype=torch.long); boss = torch.full((n,), st['boss_id'], dtype=torch.long)
            tile = torch.as_tensor(np.stack([x[0] for x in enc]).astype(np.int64) % (G + 1)); dirs = torch.as_tensor(np.stack([x[1] for x in enc]).astype(np.int64))
            front = torch.as_tensor(np.stack([x[2] for x in enc]).astype(np.int64)); behind = torch.as_tensor(np.stack([x[3] for x in enc]).astype(np.int64))
            geo = torch.as_tensor(np.stack([x[4] for x in enc]).astype(np.float32))
            pn, pb = m(sid, sf, mask, gl, ecnt, stage, boss, tile, dirs, front, behind, geo)
            fo.write(json.dumps(dict(pn=pn.float().tolist(), pb=pb.float().tolist())) + '\n')


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'export': export(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == 'ref': ref(sys.argv[2], sys.argv[3], sys.argv[4])
    else: print(__doc__); sys.exit(2)
