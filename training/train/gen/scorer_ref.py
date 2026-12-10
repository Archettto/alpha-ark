"""The placement scorer (v5r) as a library: the network of train/serve_scorer.py (same submodules and names, so its
checkpoints load) and a batched rating of plans for raw states. The objective is the scorer's: normal rounds
−LP + LAM × (layers + temp + positional prep layers), leader rounds share + 0.2 × kill-speed. The positional prep layers
of a plan come from common.prep_positional (the teacher's rule, 99.9 % equal to the recorded values).
"""
import numpy as np
import torch, torch.nn as nn

import common as C
Fe = C.Fe
G = C.G
YS = torch.tensor([10, 20, 10, 50], dtype=torch.float32)
FS = 8 + len(Fe.BOND) + len(Fe.GKEYS); FG = 8 + 3 * len(Fe.BOND); FE = len(Fe.EKEYS)


class Scorer(nn.Module):  # = serve_scorer.Scorer
    def __init__(s, nb, fs=FS, fg=FG, fe=FE, d=128, L=3):
        super().__init__()
        s.idemb = nn.Embedding(nb, 32); s.temb = nn.Embedding(G + 1, 16); s.demb = nn.Embedding(4, 4)
        s.tok = nn.Sequential(nn.Linear(32 + fs + 16 + 4 + 1 + 7 + 2 * (32 + fs), d), nn.GELU(), nn.Linear(d, d))
        s.glob = nn.Sequential(nn.Linear(fg + fe + 16 + 16, d), nn.GELU(), nn.Linear(d, d))
        s.semb = nn.Embedding(16, 16); s.bemb = nn.Embedding(20, 16)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.05, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L)
        s.head_n = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))
        s.head_b = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))

    def forward(s, sid, sf, mask, gl, ecnt, stage, boss, tile, dirs, front, behind, geo):
        base = torch.cat([s.idemb(sid), sf], -1)
        def nb(idx):
            ok = (idx >= 0).float().unsqueeze(-1)
            return torch.gather(base, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, base.shape[-1])) * ok
        onb = (tile < G).float().unsqueeze(-1)
        x = s.tok(torch.cat([base, s.temb(tile), s.demb(dirs), onb, geo, nb(front), nb(behind)], -1))
        g = s.glob(torch.cat([gl, ecnt, s.semb(stage), s.bemb(boss)], -1)).unsqueeze(1)
        h = s.enc(torch.cat([g, x], 1), src_key_padding_mask=torch.cat([torch.zeros_like(mask[:, :1]), 1 - mask], 1).bool())
        m = mask.unsqueeze(-1)
        pooled = torch.cat([h[:, 0], (h[:, 1:] * m * onb).sum(1) / (m * onb).sum(1).clamp(min=1)], -1)
        return s.head_n(pooled), s.head_b(pooled)


def load_scorer(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False); sd = ck['model']
    nb = sd['idemb.weight'].shape[0]
    if nb < len(Fe.BASES) + 1:
        w = sd['idemb.weight']; w2 = w.mean(0, keepdim=True).repeat(len(Fe.BASES) + 1, 1); w2[:nb] = w; sd['idemb.weight'] = w2; nb = len(Fe.BASES) + 1
    d = sd['tok.0.weight'].shape[0]; L = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})
    m = Scorer(nb=nb, d=d, L=L); m.load_state_dict(sd); m.eval()
    return m.to(dev)


@torch.no_grad()
def rate(model, dev, items, lam=C.LAM, chunk=4096):
    """items: list of (raw state, [plan, ...]); returns a list of np arrays (scorer objective per plan)."""
    rows = []   # (item index, encoded state, plan encodings, pos)
    for k, (s, plans) in enumerate(items):
        st = Fe.encode_state(s); act = C._active(s)
        enc = [Fe.encode_cand(st, p) for p in plans]
        pos = [C.prep_positional(s, p, act) for p in plans]
        rows.append((st, enc, pos, bool(s['boss'])))
    out = [None] * len(items)
    # flatten to candidates, run in chunks
    flat = [(k, j) for k, r in enumerate(rows) for j in range(len(r[1]))]
    vals = np.zeros(len(flat), np.float32)
    for a in range(0, len(flat), chunk):
        part = flat[a:a + chunk]
        st_rows = [rows[k][0] for k, _ in part]
        sid = torch.as_tensor(np.stack([r['sid'] for r in st_rows]), dtype=torch.long)
        sf = torch.as_tensor(np.stack([r['sf'] for r in st_rows]))
        mask = torch.as_tensor(np.stack([r['smask'] for r in st_rows]))
        gl = torch.as_tensor(np.stack([r['gl'] for r in st_rows]))
        ecnt = torch.as_tensor(np.log1p(np.stack([r['ecnt'] for r in st_rows])))
        stage = torch.as_tensor([r['stage'] for r in st_rows], dtype=torch.long); boss = torch.as_tensor([r['boss_id'] for r in st_rows], dtype=torch.long)
        e = [rows[k][1][j] for k, j in part]
        tile = torch.as_tensor(np.stack([x[0] for x in e]).astype(np.int64) % (G + 1)); dirs = torch.as_tensor(np.stack([x[1] for x in e]).astype(np.int64))
        front = torch.as_tensor(np.stack([x[2] for x in e]).astype(np.int64)); behind = torch.as_tensor(np.stack([x[3] for x in e]).astype(np.int64))
        geo = torch.as_tensor(np.stack([x[4] for x in e]).astype(np.float32))
        pn, pb = model(*(t.to(dev) for t in (sid, sf, mask, gl, ecnt, stage, boss, tile, dirs, front, behind, geo)))
        pn, pb = pn.float().cpu(), pb.float().cpu()
        pos = torch.tensor([rows[k][2][j] for k, j in part], dtype=torch.float32)
        isb = torch.tensor([rows[k][3] for k, _ in part])
        yn = pn * YS
        obj = torch.where(isb, pb[:, 0] + 0.2 * pb[:, 1], -yn[:, 0] + lam * (yn[:, 1] + yn[:, 2] + pos))
        vals[a:a + len(part)] = obj.numpy()
    o = 0
    for k, r in enumerate(rows):
        n = len(r[1]); out[k] = vals[o:o + n]; o += n
    return out
