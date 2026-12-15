"""Offline critic study B/E on ppo_attn.py's ECON_KEEP samples (kNNNN.npz + kNNNN.games.jsonl).

Question: how much better can the value judge a state than the online PPO critic, and what helps — more training, the
rehearsal probe as an input, a bigger net, more data, outcome heads? (Hidden-information inputs and the layer-cap features
need new sh_env exports; not here yet.)

Data: every kNNNN.npz in the keep dir (8 random steps per game of each PPO iteration, SH_PROBE=1). Target: rtg (= the
game's return, REW × comp(R), GAMMA 1, no shaping). Split by game seed: seed % SPLIT == 0 test, == 1 val, else train.
Metric (as DESIGN.md's gate): correlation of the prediction with the target per round bucket; at round 15 also with the
hidden-core share (hc) and the clear (hcl). Also the explained variance overall. Baselines on the same test steps: the
stored PPO value (the online critic when the game was played), the probe alone, and a per-round linear fit of
target ~ [ppo value, probe] on the train split.

Variants (comma list):
  scratch        AttnNet encoder + value head from scratch (d 128, 3 layers)
  scratch_probe  + the probe (symlog(phi), phi > 0) as value-head inputs
  scratch_aux    + outcome heads (win / hid / hcl BCE, fa / hc share MSE) on the same features, weight AUXW each
  init           from INIT (a ppo_attn state, default p1 iteration 98: has not seen these games), all weights trained
  init_probe     init + the probe inputs (new columns start at zero, so epoch 0 = the old critic)
  big_probe      d 256, 6 layers, 8 heads, FFN 1024, + probe, from scratch
  scratch_q / scratch_h   scratch on 1/4 / 1/2 of the train games (data scaling)

usage: critic_study.py <keep dir> <out dir> <variants> [EPOCHS=8]
env: INIT, SPLIT (10), BATCH (1024), LR (3e-4 scratch / 1e-4 init), AUXW (0.25), FILES (glob inside the keep dir, default k*.npz)
"""
import glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet, symlog, pad_emb  # noqa: E402

KD, OUT, VARS = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
INIT = os.environ.get('INIT', 'state_098.pt')
SPLIT, BATCH, AUXW = int(os.environ.get('SPLIT', 10)), int(os.environ.get('BATCH', 1024)), float(os.environ.get('AUXW', 0.25))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, 'log.txt'), 'a')
t0 = time.time()
def P(*a):
    s = f'[{time.time() - t0:6.0f}s] ' + ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

# ---------------------------------------------------------------- data: all files on the device, flat tokens + offsets
files = sorted(glob.glob(os.path.join(KD, os.environ.get('FILES', 'k*.npz'))))
TI, TF, TN, RD, V, PHI, Y, SEED, OC = [], [], [], [], [], [], [], [], []
for f in files:
    z = np.load(f)
    gs = [json.loads(l) for l in open(f.replace('.npz', '.games.jsonl'))]
    seed = np.array([g['seed'] for g in gs], np.int64)
    oc = np.array([[float(bool(g['win'])), float(bool(g['hid'])), float(bool(g['hcl'])), float(g['fa'] or 0), float(g['hc'] or 0)] for g in gs], np.float32)
    gi = z['game']
    TI.append(torch.from_numpy(z['ti']).to(dev)); TF.append(torch.from_numpy(z['tf']).to(dev)); TN.append(z['tn'].astype(np.int64))
    RD.append(z['round']); V.append(z['v']); PHI.append(z['phi']); Y.append(z['rtg']); SEED.append(seed[gi]); OC.append(oc[gi])
    P(f'{os.path.basename(f)}: {len(gi)} steps, {len(gs)} games')
ti, tf = torch.cat(TI), torch.cat(TF); del TI, TF
tn = np.concatenate(TN); RD, V, PHI, Y, SEED, OC = map(np.concatenate, (RD, V, PHI, Y, SEED, OC))
toff = np.concatenate([[0], np.cumsum(tn)[:-1]])
N = len(tn)
te, va = SEED % SPLIT == 0, SEED % SPLIT == 1; tr = ~(te | va)
P(f'{N} steps: train {tr.sum()} val {va.sum()} test {te.sum()}; tokens {ti.shape[0]} on {dev} '
  f'({(ti.numel() * 2 + tf.numel() * 2) / 2**30:.2f} GiB); target mean {Y.mean():.3f} sd {Y.std():.3f}')
G = lambda x: torch.as_tensor(x, device=dev)
tn_d, toff_d = G(tn), G(toff)
phi_d, y_d, oc_d = G(PHI.astype(np.float32)), G(Y.astype(np.float32)), G(OC)

def batch(ix):
    i = G(ix); n = tn_d[i]
    Tm = -(-int(n.max()) // 16) * 16
    ar = torch.arange(Tm, device=dev); tm = ar[None] < n[:, None]
    tix = torch.where(tm, toff_d[i][:, None] + ar[None], torch.zeros_like(tm, dtype=torch.long))
    return ti[tix].long() * tm[..., None], tf[tix].float(), tm, i


class Critic(nn.Module):
    """AttnNet's encoder + value features (global token ⊕ mean unit token ⊕ count) → MLP, + optional probe inputs / outcome heads"""
    def __init__(self, base, probe, aux):
        super().__init__()
        self.base, self.probe, self.aux = base, probe, aux
        d = base.d; old = base.vhead
        self.vhead = nn.Sequential(nn.Linear(2 * d + 1 + 2 * probe, 256), nn.GELU(), nn.Linear(256, 1))
        with torch.no_grad():   # copy the base's value head (the probe columns start at zero)
            self.vhead[0].weight.zero_(); self.vhead[0].weight[:, :2 * d + 1] = old[0].weight; self.vhead[0].bias.copy_(old[0].bias)
            self.vhead[2].load_state_dict(old[2].state_dict())
        base.vhead = None
        if aux: self.ahead = nn.Sequential(nn.Linear(2 * d + 1 + 2 * probe, 256), nn.GELU(), nn.Linear(256, 5))

    def forward(self, t_i, t_f, tm, i):
        h, ty = self.base.encode(t_i, t_f, tm)
        g = h[:, 0]; um = ((ty == 1) & tm).to(h.dtype); n = um.sum(1, keepdim=True)
        x = torch.cat([g, (h * um[..., None]).sum(1) / n.clamp(min=1), n / 10], 1)
        if self.probe:
            p = phi_d[i].to(x.dtype)[:, None]; x = torch.cat([x, symlog(p * 100), (p > 0).to(x.dtype)], 1)
        return self.vhead(x)[:, 0], (self.ahead(x) if self.aux else None)


def make(v):
    probe, aux = 'probe' in v, 'aux' in v
    if v.startswith('init'):
        s = torch.load(INIT, map_location='cpu', weights_only=False); sd = s['net'] if 'net' in s else s.get('model', s)
        base = AttnNet(dyn=sd['ldyn.weight'].shape[1]); base.load_state_dict(pad_emb(dict(sd), base))
    elif v.startswith('big'):
        base = AttnNet(d=256, layers=6, heads=8, ffn=1024)
    else:
        base = AttnNet()
        with torch.no_grad(): base.vhead[2].bias.fill_(float(Y[tr].mean()))
    for k in ('ctemb', 'yemb', 'la', 'lb', 'li', 'ldyn', 'qmlp', 'qln', 'xattn', 'out'): setattr(base, k, None)   # value only
    return Critic(base, probe, aux).to(dev)


def predict(m, ix):
    m.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
        for a in range(0, len(ix), 4096):
            v, _ = m(*batch(ix[a:a + 4096])); out.append(v.float().cpu().numpy())
    m.train(); return np.concatenate(out)


def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float('nan')
BK = [('1-7', lambda r: (r >= 1) & (r <= 7)), ('8-11', lambda r: (r >= 8) & (r <= 11)), ('12-13', lambda r: (r >= 12) & (r <= 13)),
      ('14', lambda r: r == 14), ('15', lambda r: r == 15), ('8+', lambda r: r >= 8), ('all', lambda r: r >= 0)]
ixte = np.where(te)[0]

def metrics(pred, ix=ixte):
    r, y = RD[ix], Y[ix]
    row = {b: round(corr(pred[f(r)], y[f(r)]), 4) for b, f in BK}
    k = r == 15
    row['15_hc'] = round(corr(pred[k], OC[ix][k, 4]), 4); row['15_hcl'] = round(corr(pred[k], OC[ix][k, 2]), 4)
    row['ev'] = round(1 - float(np.var(y - pred)) / float(np.var(y)), 4)
    return row


res_path = os.path.join(OUT, 'results.json')
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
res['data'] = dict(files=[os.path.basename(f) for f in files], steps=int(N), train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()))
# ---------------------------------------------------------------- baselines
res['ppo_value'] = metrics(V[ixte]); res['probe_only'] = metrics(PHI[ixte])
lin = np.zeros(len(ixte), np.float32)   # per-round linear fit target ~ [1, v, phi, phi > 0] on train
for rr_ in np.unique(RD):
    a, b = np.where(tr & (RD == rr_))[0], ixte[RD[ixte] == rr_]
    if len(a) < 10 or len(b) == 0: continue
    X = lambda ix: np.stack([np.ones(len(ix)), V[ix], PHI[ix], (PHI[ix] > 0).astype(np.float64)], 1)
    w, *_ = np.linalg.lstsq(X(a), Y[a], rcond=None); lin[RD[ixte] == rr_] = X(b) @ w
res['lin_ppo_probe'] = metrics(lin)
for k in ('ppo_value', 'probe_only', 'lin_ppo_probe'): P(k, json.dumps(res[k]))
json.dump(res, open(res_path, 'w'), indent=1)

# ---------------------------------------------------------------- variants
for v in VARS:
    torch.manual_seed(0); rng = np.random.default_rng(0)
    m = make(v); npar = sum(p.numel() for p in m.parameters())
    ixtr = np.where(tr)[0]
    if v.endswith('_q') or v.endswith('_h'):   # a fraction of the train games (by seed)
        fr = 4 if v.endswith('_q') else 2
        ixtr = ixtr[(SEED[ixtr] // SPLIT) % fr == 0]
    ixva = np.where(va)[0]
    lr = float(os.environ.get('LR', 1e-4 if v.startswith('init') else 3e-4))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps = EPOCHS * (len(ixtr) // BATCH); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / max(steps, 1), 1))))
    ysd = float(Y[tr].std())
    best, best_ep, hist = None, -1, []
    pv = predict(m, ixva); bl = float(np.mean((pv - Y[ixva]) ** 2)); best = {k: x.detach().clone() for k, x in m.state_dict().items()}
    P(f'{v}: {npar / 1e6:.2f}M params, train {len(ixtr)} steps, lr {lr}; epoch 0 val mse {bl:.5f}')
    for ep in range(1, EPOCHS + 1):
        perm = rng.permutation(ixtr); tl = 0.0; nb = 0
        for a in range(0, len(perm) - BATCH + 1, BATCH):
            ix = perm[a:a + BATCH]; b = batch(ix)
            with torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
                pred, ax = m(*b)
            loss = F.mse_loss(pred.float(), y_d[b[3]]) / ysd ** 2
            if ax is not None:
                o = oc_d[b[3]]; ax = ax.float()
                loss = loss + AUXW * (F.binary_cross_entropy_with_logits(ax[:, :3], o[:, :3]) + F.mse_loss(torch.sigmoid(ax[:, 3:]), o[:, 3:]) * 10)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            tl += float(loss); nb += 1
        pv = predict(m, ixva); vl = float(np.mean((pv - Y[ixva]) ** 2))
        hist.append(dict(ep=ep, train=tl / nb, val_mse=vl, val_corr15=metrics(pv, ixva)['15']))
        if vl < bl: bl, best_ep, best = vl, ep, {k: x.detach().clone() for k, x in m.state_dict().items()}
        P(f'{v} ep {ep}: train {tl / nb:.4f} val mse {vl:.5f} corr15 {hist[-1]["val_corr15"]:.4f}{" *" if best_ep == ep else ""}')
    m.load_state_dict(best)
    res[v] = dict(metrics(predict(m, ixte)), best_epoch=best_ep, params=npar, train_steps=int(len(ixtr)), hist=hist)
    P(v, 'test', json.dumps({k: x for k, x in res[v].items() if k != 'hist'}))
    json.dump(res, open(res_path, 'w'), indent=1)
    del m, opt; torch.cuda.empty_cache()

# ---------------------------------------------------------------- table
cols = ['1-7', '8-11', '12-13', '14', '15', '15_hc', '15_hcl', '8+', 'all', 'ev']
lines = ['| model | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 1)]
for k, r in res.items():
    if k == 'data': continue
    lines.append(f'| {k} | ' + ' | '.join(f'{r.get(c, float("nan")):.3f}' for c in cols) + ' |')
open(os.path.join(OUT, 'table.md'), 'w').write('\n'.join(lines) + '\n')
P('\n' + '\n'.join(lines))
