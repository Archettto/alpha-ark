"""Gradient noise scale of the PPO policy gradient, in games (McCandlish et al. 2018, 'simple' noise scale B = tr(Σ)/|G|²).
Per-game gradients h_i of the policy-gradient loss (advantages as in ppo_full.py: GAE γ=1 λ=0.95, normalised over steps
with >1 candidate), scaled so that the full-batch gradient is their mean. Also the value-loss gradient.
python gns.py <roll_dir> <state.pt>"""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from full_net import load, Net, vocab, batch, to_device, run, seg_logsoftmax, game_rewards, GAMMA
torch.set_num_threads(4)
LAM = 0.95
meta, d = load(sys.argv[1]); N = meta['N']
adv = np.zeros(N, np.float32); ret = np.zeros(N, np.float32)
for g in meta['games']:
    s, n = g['start'], g['n']
    if n == 0: continue
    v = d['value'][s:s + n]; r = game_rewards(g, d); last = 0.0
    for t in range(n - 1, -1, -1):
        vn = v[t + 1] if t + 1 < n else 0.0; delta = r[t] + GAMMA * vn - v[t]; last = delta + GAMMA * LAM * last; adv[s + t] = last
    ret[s:s + n] = adv[s:s + n] + v
multi = d['kc'] > 1
A = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8)
# the JS export the rollout was played with (same weights → exactly on-policy)
spec = json.load(open(sys.argv[2] + '.json'))
net = Net(meta['D'], vocab(), nT=dict(spec['tensors'])['embT'][0], dyn=meta['DYN']); flatw = np.fromfile(sys.argv[2], np.float32); off = 0
KEY = {'s0.w': 's0.weight', 's0.b': 's0.bias', 's1.w': 's1.weight', 's1.b': 's1.bias', 'v.w': 'v.weight', 'v.b': 'v.bias', 'c1s.w': 'c1s.weight', 'c1.b': 'c1s.bias',
       'c1x.w': 'c1x.weight', 'c2.w': 'c2.weight', 'c2.b': 'c2.bias', 'c3.w': 'c3.weight', 'c3.b': 'c3.bias', 'embT': 'embT.weight', 'embC': 'embC.weight', 'embI': 'embI.weight', 'embY': 'embY.weight'}
sd = net.state_dict()
for name, shape in spec['tensors']:
    n = int(np.prod(shape)); sd[KEY[name]] = torch.as_tensor(flatw[off:off + n].reshape(shape)); off += n
net.load_state_dict(sd)
T = to_device(d, 'cpu'); At = torch.as_tensor(A); Rt = torch.as_tensor(ret); M = int(multi.sum())
params = [p for p in net.parameters() if p.requires_grad]
games = [g for g in meta['games'] if g['n'] > 0]; G = len(games)
def flat(): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
acc = {k: [None, 0.0, None, None] for k in ('policy', 'value')}   # sum h, sum |h|², sum over even games, odd games
def add(k, h, i):
    a = acc[k]; a[0] = h.clone() if a[0] is None else a[0] + h; a[1] += (h * h).sum().item()
    j = 2 + (i % 2); a[j] = h.clone() if a[j] is None else a[j] + h
t0 = time.time()
for i, g in enumerate(games):
    steps = np.arange(g['start'], g['start'] + g['n'])
    st, seg, ci, chosen = batch(d, steps, 'cpu', T); n = len(st)
    lg, v = run(net, T, st, seg, ci); la = seg_logsoftmax(lg, seg, n); lp = la[chosen]
    m = (T['kc'][st] > 1).float()
    # full-batch loss = Σ_games s_i / M  →  per-game h_i = ∇ s_i · G / M  (so the full gradient is mean_i h_i)
    pl = -(lp * At[st] * m).sum() * G / M
    net.zero_grad(); pl.backward(retain_graph=True); add('policy', flat(), i)
    vl = ((v - Rt[st]) ** 2).sum() * G / N
    net.zero_grad(); vl.backward(); add('value', flat(), i)
print(f'{G} games, {N} steps ({M} with a choice), per-game gradients in {time.time() - t0:.0f}s')
for name, (sh, sq, se, so) in acc.items():
    Gm = sh / G; g2 = (Gm * Gm).sum().item(); trS = (sq - G * g2) / (G - 1); g2u = g2 - trS / G
    B = trS / g2u if g2u > 0 else float('inf')
    cos = torch.nn.functional.cosine_similarity(se, so, 0).item()
    print(f'{name}: |G|² {g2:.4g} (unbiased {g2u:.4g}), tr(Σ) per game {trS:.4g} → noise scale B ≈ {B:.0f} games; cosine between the even/odd halves ({G // 2} games each) {cos:.3f}')
    for b in (400, 2000, 10000, 40000):
        snr = g2u / (trS / b) if g2u > 0 else 0
        print(f'    batch {b:6d} games: signal/noise {snr:6.2f}, expected cosine of the batch gradient with the true gradient {np.sqrt(snr / (1 + snr)) if snr > 0 else 0:.2f}')
