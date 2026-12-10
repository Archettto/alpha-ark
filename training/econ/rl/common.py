"""Shared: load env.mjs rollouts, the MLP (same layout as GarrisonFarm's, so gfexec.mlpForward runs it), JS export."""
import json, os
import numpy as np
import torch, torch.nn as nn

N_ACT = 18
HERE = os.path.dirname(os.path.abspath(__file__))
ECON = os.path.dirname(HERE)
REW = 0.1          # reward scale (scores are ~10–60)
PHI_W = float(os.environ.get('ECON_PHI', 0.5))     # env.mjs records phi = PHI_W × score
COMP = float(os.environ.get('ECON_COMP', 30))      # log compression of scores (0 = off): c·log1p(x/c), keeps the order, tames the tail

def comp(x):
    x = np.asarray(x, np.float32)
    return x if COMP <= 0 else np.sign(x) * COMP * np.log1p(np.abs(x) / COMP)

def game_rewards(g, d):
    """per-step rewards of one game: shaping γΦ′−Φ on the compressed score, + compressed terminal R (all × REW)."""
    s, n = g['start'], g['n']
    phi = PHI_W * comp(d['phi'][s:s + n] / PHI_W) * REW
    r = GAMMA_DEFAULT * np.append(phi[1:], 0.0) - phi; r[-1] += float(comp(g['R'])) * REW
    return r
GAMMA_DEFAULT = 0.997

def load(dir_):
    meta = json.load(open(os.path.join(dir_, 'games.json'), encoding='utf-8'))
    N, D = meta['N'], meta['D']
    rd = lambda f, dt: np.fromfile(os.path.join(dir_, f), dtype=dt)
    d = {'obs': rd('obs.f16', np.float16).reshape(N, D), 'mask': rd('mask.u8', np.uint8).reshape(N, N_ACT).astype(bool),
         'a': rd('a.i16', np.int16).astype(np.int64), 'logp': rd('logp.f32', np.float32), 'value': rd('value.f32', np.float32),
         'round': rd('round.i16', np.int16), 'phi': rd('phi.f32', np.float32)}
    return meta, d

class Net(nn.Module):
    def __init__(self, D, hidden=(512, 256)):
        super().__init__()
        dims = [D, *hidden]
        self.body = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden))])
        self.out = nn.Linear(dims[-1], N_ACT + 1)
        with torch.no_grad(): self.out.weight[:N_ACT].mul_(0.1)
    def forward(self, x):
        for l in self.body: x = torch.relu(l(x))
        y = self.out(x); return y[:, :N_ACT], y[:, N_ACT]

def masked_logits(lg, mask): return lg.masked_fill(~mask, -1e9)

def export(net, path):
    layers, chunks = [], []
    for l in [*net.body, net.out]:
        W = l.weight.detach().float().cpu().numpy(); b = l.bias.detach().float().cpu().numpy()
        layers.append([W.shape[1], W.shape[0]]); chunks += [W.reshape(-1), b]
    tmp = path + '.tmp'; np.concatenate(chunks).astype(np.float32).tofile(tmp)
    json.dump({'layers': layers}, open(path + '.json', 'w')); os.replace(tmp, path)

def returns(meta, d, gamma=0.997):
    """per-step return with shaping γΦ′−Φ and the terminal score (scaled)."""
    ret = np.zeros(meta['N'], np.float32)
    for g in meta['games']:
        s, n = g['start'], g['n']
        if n == 0: continue
        r = game_rewards(g, d)
        acc = 0.0
        for t in range(n - 1, -1, -1): acc = r[t] + gamma * acc; ret[s + t] = acc
    return ret
