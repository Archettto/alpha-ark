"""Candidate-scoring policy for the full-control economy env (../env_full.mjs, ../cands.mjs, JS forward ../policy.mjs).

state s = MLP(obs) → value v(s); every candidate x = [type emb, chess A emb + static, chess B emb + static,
item emb + static, bounty emb, dyn]; logit = c3 · relu(c2 · relu(c1s·s + c1x·x + c1.b) + c2.b) + c3.b.
A step's candidates share one softmax (segment softmax over the ragged candidate lists)."""
import json, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.dirname(HERE)
ECON = os.path.dirname(FULL)
import importlib.util as _ilu   # the data version (ECON_VERSION): econ/version.py, loaded by path
_vs = _ilu.spec_from_file_location('econ_version', os.path.join(ECON, 'version.py')); version = _ilu.module_from_spec(_vs); _vs.loader.exec_module(version)
REW = 0.1
PHI_W = float(os.environ.get('ECON_PHI', 0.5))
COMP = float(os.environ.get('ECON_COMP', 30))
# (2026-11-29) the number of actions must not matter — no per-action discount (it had made every late action
# cost ~0.3 % of the value, so the model ended preps with funds left). A 14-round game is a finite horizon: γ = 1.
GAMMA = float(os.environ.get('ECON_GAMMA', 1.0))
# ECON_REAL_RW=1 (real-battle runs): the terminal reward is ../real_reward.py's (survival + Final Assault + Hidden Core) of
# the game's `real` record, not the env's R
REAL_RW = os.environ.get('ECON_REAL_RW') == '1'
if REAL_RW:
    import sys; sys.path.insert(0, FULL); import real_reward
def game_R(g):
    return real_reward.reward(g.get('real')) if REAL_RW else g['R']

def comp(x):
    x = np.asarray(x, np.float32)
    return x if COMP <= 0 else np.sign(x) * COMP * np.log1p(np.abs(x) / COMP)

def vocab():
    # ECON_VERSION (../../version.py): V3_1 = econ/full/vocab.json; another version econ/versions/<tag>/full/vocab.json
    return json.load(open(version.econ_path('full/vocab.json'), encoding='utf-8'))

# ECON_MORPHFEAT=1 (../cands.mjs MORPH_DYN, 2026-12-02): every candidate carries 44 more dyn features (48 → 92); a net reads
# them once widened by widen_morph.py (zero columns appended to c1x)
DYN_BASE, MORPH_DYN = 48, 44

def load(dir_):
    meta = json.load(open(os.path.join(dir_, 'games.json'), encoding='utf-8'))
    N, K, D, DYN = meta['N'], meta['K'], meta['D'], meta['DYN']
    rd = lambda f, dt: np.fromfile(os.path.join(dir_, f), dtype=dt)
    # the candidate feature width from the file (env_full.mjs writes DYN 48 into games.json whatever cands.DYN is; with
    # ECON_MORPHFEAT=1 cd.f16 is 92 wide)
    nb = os.path.getsize(os.path.join(dir_, 'cd.f16')) // 2
    if K and nb != K * DYN:
        assert nb % K == 0 and nb // K in (DYN_BASE, DYN_BASE + MORPH_DYN), (dir_, nb, K, DYN)
        DYN = meta['DYN'] = nb // K
    d = {'obs': rd('obs.f16', np.float16).reshape(N, D), 'a': rd('a.i16', np.int16).astype(np.int64), 'logp': rd('logp.f32', np.float32),
         'value': rd('value.f32', np.float32), 'round': rd('round.i16', np.int16), 'phi': rd('phi.f32', np.float32), 'kc': rd('kc.i32', np.int32).astype(np.int64),
         'ct': rd('ct.u8', np.uint8).astype(np.int64), 'cA': rd('cA.u16', np.uint16).astype(np.int64), 'cB': rd('cB.u16', np.uint16).astype(np.int64),
         'cI': rd('cI.u16', np.uint16).astype(np.int64), 'cY': rd('cY.u8', np.uint8).astype(np.int64), 'cd': rd('cd.f16', np.float16).reshape(K, DYN)}
    d['off'] = np.concatenate([[0], np.cumsum(d['kc'])[:-1]])
    assert d['kc'].sum() == K, (d['kc'].sum(), K)
    return meta, d

def game_rewards(g, d):
    s, n = g['start'], g['n']
    phi = PHI_W * comp(d['phi'][s:s + n] / PHI_W) * REW if PHI_W > 0 else np.zeros(n, np.float32)   # ECON_PHI=0: no shaping (real battles)
    r = GAMMA * np.append(phi[1:], 0.0) - phi; r[-1] += float(comp(game_R(g))) * REW
    return r

def returns(meta, d):
    ret = np.zeros(meta['N'], np.float32)
    for g in meta['games']:
        s, n = g['start'], g['n']
        if n == 0: continue
        r = game_rewards(g, d); acc = 0.0
        for t in range(n - 1, -1, -1): acc = r[t] + GAMMA * acc; ret[s + t] = acc
    return ret

def n_types(state):
    """candidate types of a checkpoint's state dict: the vocab's 12, or 13 once widened for 选择自编 (widen_diy.py; ECON_DIY=1)"""
    return int(state['embT.weight'].shape[0])

def n_dyn(state, V=None):
    """the dyn width a checkpoint's state dict reads: 48, or 92 once widened for ECON_MORPHFEAT (widen_morph.py)"""
    cs = state['CS'].shape[1] if 'CS' in state else len(V['chessStatic'][0])
    is_ = state['IS'].shape[1] if 'IS' in state else len(V['itemStatic'][0])
    head = state['embT.weight'].shape[1] + 2 * (state['embC.weight'].shape[1] + cs) + state['embI.weight'].shape[1] + is_ + state['embY.weight'].shape[1]
    return int(state['c1x.weight'].shape[1] - head)

class Net(nn.Module):
    def __init__(self, D, V, H=256, H2=128, dT=16, dC=24, dI=16, dY=8, nT=None, dyn=None):
        super().__init__()
        self.s0, self.s1 = nn.Linear(D, 512), nn.Linear(512, 256)
        self.v = nn.Linear(256, 1)
        nT, nC, nI = nT or len(V['types']), len(V['chess']), len(V['items'])
        self.embT, self.embC, self.embI, self.embY = nn.Embedding(nT, dT), nn.Embedding(nC + 1, dC), nn.Embedding(nI + 1, dI), nn.Embedding(V['Y_BUCKETS'], dY)
        cs = torch.tensor(V['chessStatic'], dtype=torch.float32); is_ = torch.tensor(V['itemStatic'], dtype=torch.float32)
        self.register_buffer('CS', torch.cat([torch.zeros(1, cs.shape[1]), cs]))       # row 0 = none
        self.register_buffer('IS', torch.cat([torch.zeros(1, is_.shape[1]), is_]))
        X = dT + 2 * (dC + cs.shape[1]) + dI + is_.shape[1] + dY + (dyn or V['DYN'])   # dyn: n_dyn(checkpoint) (92: widen_morph.py)
        self.c1s, self.c1x = nn.Linear(256, H), nn.Linear(X, H, bias=False)
        self.c2, self.c3 = nn.Linear(H, H2), nn.Linear(H2, 1)
        with torch.no_grad(): self.c3.weight.mul_(0.1)
        self.X = X

    def state(self, obs):
        return F.relu(self.s1(F.relu(self.s0(obs))))

    def cand_x(self, t, A, B, I, Y, dyn):
        zA, zB, zI = (A > 0).float()[:, None], (B > 0).float()[:, None], (I > 0).float()[:, None]
        return torch.cat([self.embT(t), self.embC(A) * zA, self.CS[A], self.embC(B) * zB, self.CS[B], self.embI(I) * zI, self.IS[I], self.embY(Y), dyn], 1)

    def forward(self, obs, seg, t, A, B, I, Y, dyn):
        """obs [n, D]; candidates flattened [k] with seg = step index in 0..n-1 → (logits [k], value [n])"""
        s = self.state(obs)
        h1 = F.relu(self.c1s(s)[seg] + self.c1x(self.cand_x(t, A, B, I, Y, dyn)))
        return self.c3(F.relu(self.c2(h1)))[:, 0], self.v(s)[:, 0]

def seg_logsoftmax(logits, seg, n):
    mx = torch.full((n,), -1e30, device=logits.device).scatter_reduce(0, seg, logits, 'amax', include_self=True)
    z = torch.zeros(n, device=logits.device).index_add(0, seg, torch.exp(logits - mx[seg]))
    return logits - mx[seg] - torch.log(z)[seg]

def batch(d, steps, dev, T):
    """gather a minibatch of steps (numpy index array) and their candidates from on-device tensors T"""
    st = torch.as_tensor(steps, device=dev)
    kc = T['kc'][st]; off = T['off'][st]
    seg = torch.repeat_interleave(torch.arange(len(steps), device=dev), kc)
    first = torch.repeat_interleave(off, kc)
    within = torch.arange(int(kc.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(kc, 0) - kc, kc)
    ci = first + within
    chosen = torch.cumsum(kc, 0) - kc + T['a'][st]                   # chosen candidate's position in the flattened batch
    return st, seg, ci, chosen

def to_device(d, dev):
    T = {k: torch.as_tensor(d[k], device=dev) for k in ('kc', 'off', 'a', 'ct', 'cA', 'cB', 'cI', 'cY')}
    T['obs'] = torch.as_tensor(d['obs'], device=dev)                  # float16 on device, cast per batch
    T['cd'] = torch.as_tensor(d['cd'], device=dev)
    return T

def run(net, T, st, seg, ci):
    return net(T['obs'][st].float(), seg, T['ct'][ci], T['cA'][ci], T['cB'][ci], T['cI'][ci], T['cY'][ci], T['cd'][ci].float())

def export(net, path):
    names = [('s0.w', net.s0.weight), ('s0.b', net.s0.bias), ('s1.w', net.s1.weight), ('s1.b', net.s1.bias), ('v.w', net.v.weight), ('v.b', net.v.bias),
             ('c1s.w', net.c1s.weight), ('c1.b', net.c1s.bias), ('c1x.w', net.c1x.weight), ('c2.w', net.c2.weight), ('c2.b', net.c2.bias), ('c3.w', net.c3.weight), ('c3.b', net.c3.bias),
             ('embT', net.embT.weight), ('embC', net.embC.weight), ('embI', net.embI.weight), ('embY', net.embY.weight)]
    tensors, chunks = [], []
    for name, w in names:
        a = w.detach().float().cpu().numpy(); tensors.append([name, list(a.shape)]); chunks.append(a.reshape(-1))
    tmp = path + '.tmp'; np.concatenate(chunks).astype(np.float32).tofile(tmp)
    json.dump({'tensors': tensors}, open(path + '.json', 'w')); os.replace(tmp, path)
