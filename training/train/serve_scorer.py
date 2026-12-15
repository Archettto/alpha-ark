# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""HTTP scoring server for the placement scorer (POST JSON {state, cands, pos} → {obj: [...]}).
The state is a placement-data record (pieces, bonds, wave, …); cands are plans [[uid, 'r,c', dir], ...]; pos the
positional prep layers of each candidate (computed by the caller). Objective as in training.
usage: uv run serve_scorer.py <model.pt> [port=8790]
A checkpoint with the terrain input (teremb, 2026-12-15: train/terrain.py, as gen/scorer_ref.py) adds it; one without rates as before.
"""
import sys, json, threading, os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
# every request runs on a new handler thread, which does not inherit torch.set_num_threads: without OMP_NUM_THREADS each
# request ran OpenMP with all cores (2026-12-01: 6 servers next to 14 game workers on 16 threads, ~10x slower)
os.environ.setdefault('OMP_NUM_THREADS', os.environ.get('SCORER_THREADS', '4')); os.environ.setdefault('MKL_NUM_THREADS', os.environ['OMP_NUM_THREADS'])
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import features as Fe

torch.set_num_threads(int(__import__('os').environ.get('SCORER_THREADS', 4)))
G = 19 * 21; T = Fe.T; LAM = float(__import__('os').environ.get('SCORER_LAM', 0.5))   # layer weight of the normal-round objective (−LP + LAM × layers)
YS = torch.tensor([10, 20, 10, 50], dtype=torch.float32)
FS = 8 + len(Fe.BOND) + len(Fe.GKEYS); FG = 8 + 3 * len(Fe.BOND); FE = len(Fe.EKEYS); NB = len(Fe.BASES) + 1

class Scorer(nn.Module):  # same submodules / names as train_scorer.Scorer
    def __init__(s, nb=NB, fs=FS, fg=FG, fe=FE, d=128, L=3, terrain=0):
        super().__init__()
        s.idemb = nn.Embedding(nb, 32); s.temb = nn.Embedding(G + 1, 16); s.demb = nn.Embedding(4, 4)
        s.tok = nn.Sequential(nn.Linear(32 + fs + 16 + 4 + 1 + 7 + 2 * (32 + fs), d), nn.GELU(), nn.Linear(d, d))
        s.glob = nn.Sequential(nn.Linear(fg + fe + 16 + 16, d), nn.GELU(), nn.Linear(d, d))
        s.semb = nn.Embedding(16, 16); s.bemb = nn.Embedding(20, 16)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.05, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L)
        s.head_n = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))
        s.head_b = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))
        s.ter = int(terrain)
        if s.ter:
            import terrain as TR
            s.teremb = nn.Embedding(s.ter, d, padding_idx=0); s.register_buffer('ter_tab', torch.as_tensor(TR.table()), persistent=False)
            assert int(s.ter_tab.max()) < s.ter
    def forward(s, sid, sf, mask, gl, ecnt, stage, boss, tile, dirs, front, behind, geo):
        base = torch.cat([s.idemb(sid), sf], -1)
        def nb(idx):
            ok = (idx >= 0).float().unsqueeze(-1)
            return torch.gather(base, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, base.shape[-1])) * ok
        onb = (tile < G).float().unsqueeze(-1)
        x = s.tok(torch.cat([base, s.temb(tile), s.demb(dirs), onb, geo, nb(front), nb(behind)], -1))
        if s.ter: x = x + s.teremb(s.ter_tab[stage[:, None], tile])
        g = s.glob(torch.cat([gl, ecnt, s.semb(stage), s.bemb(boss)], -1)).unsqueeze(1)
        h = s.enc(torch.cat([g, x], 1), src_key_padding_mask=torch.cat([torch.zeros_like(mask[:, :1]), 1 - mask], 1).bool())
        m = mask.unsqueeze(-1)
        pooled = torch.cat([h[:, 0], (h[:, 1:] * m * onb).sum(1) / (m * onb).sum(1).clamp(min=1)], -1)
        return s.head_n(pooled), s.head_b(pooled)

ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); sd = ck['model']   # our own files; .val.pt holds a numpy scalar
NB = sd['idemb.weight'].shape[0]
if NB < len(Fe.BASES) + 1:   # an older checkpoint (v3b: 152 of 156 ids): ids it never saw get its mean embedding instead of an index error
    # (also another data version's new operators: features.py appends them past the frozen V3_1 index)
    w = sd['idemb.weight']; w2 = w.mean(0, keepdim=True).repeat(len(Fe.BASES) + 1, 1); w2[:NB] = w; sd['idemb.weight'] = w2; NB = len(Fe.BASES) + 1
D_ = sd['tok.0.weight'].shape[0]; L_ = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})   # width / layers from the checkpoint (v4 sizes)
model = Scorer(nb=NB, d=D_, L=L_, terrain=sd['teremb.weight'].shape[0] if 'teremb.weight' in sd else 0); model.load_state_dict(sd); model.eval()
print(f'model d {D_} layers {L_} ids {NB} terrain {model.ter}', flush=True)
lock = threading.Lock()

@torch.no_grad()
def score(req):
    s = req['state']; st = Fe.encode_state(s); n = len(req['cands'])
    enc = [Fe.encode_cand(st, c) for c in req['cands']]
    tile = torch.tensor(np.stack([e[0] for e in enc]).astype(np.int64) % (G + 1)); dirs = torch.tensor(np.stack([e[1] for e in enc]).astype(np.int64))
    front = torch.tensor(np.stack([e[2] for e in enc]).astype(np.int64)); behind = torch.tensor(np.stack([e[3] for e in enc]).astype(np.int64))
    geo = torch.tensor(np.stack([e[4] for e in enc]).astype(np.float32))
    rep = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt).unsqueeze(0).expand(n, *a.shape)
    with lock:
        pn, pb = model(rep(st['sid'], torch.long), rep(st['sf']), rep(st['smask']), rep(st['gl']), rep(np.log1p(st['ecnt'])),
                       torch.full((n,), st['stage'], dtype=torch.long), torch.full((n,), st['boss_id'], dtype=torch.long), tile, dirs, front, behind, geo)
    pos = torch.tensor(req.get('pos') or [0] * n, dtype=torch.float32)
    if s['boss']: obj = pb[:, 0] + 0.2 * pb[:, 1]
    else:
        yn = pn * YS; obj = -yn[:, 0] + LAM * (yn[:, 1] + yn[:, 2] + pos)
    return {'obj': obj.tolist()}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try: out = score(json.loads(body)); code = 200
        except Exception as e: out = {'error': repr(e)}; code = 500
        b = json.dumps(out).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

port = int(sys.argv[2]) if len(sys.argv) > 2 else 8790
print(f'serving {sys.argv[1]} on 127.0.0.1:{port}', flush=True)
ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
