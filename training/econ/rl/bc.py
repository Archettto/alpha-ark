"""Behaviour cloning of the legacy economy (teacher rollouts of env.mjs) + value head on the shaped return.
python rl/bc.py <data_dir> <out_prefix> [epochs=12]"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from common import load, Net, masked_logits, export, returns
data, out = sys.argv[1], sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 12
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.manual_seed(0)
meta, d = load(data); N, D = meta['N'], meta['D']; ret = returns(meta, d)
cut = meta['games'][int(len(meta['games']) * 0.95)]['start']; tr, va = np.arange(cut), np.arange(cut, N)
obs = torch.from_numpy(d['obs'].astype(np.float32)).to(dev); mask = torch.from_numpy(d['mask']).to(dev); act = torch.from_numpy(d['a']).to(dev); R = torch.from_numpy(ret).to(dev)
net = Net(D).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
print(f'samples {N} dim {D} train {len(tr)} val {len(va)} device {dev}', flush=True)
for ep in range(EP):
    t0 = time.time(); perm = np.random.permutation(tr); tl = 0
    for i in range(0, len(perm), 4096):
        j = torch.from_numpy(perm[i:i + 4096]).to(dev); lg, v = net(obs[j])
        loss = F.cross_entropy(masked_logits(lg, mask[j]), act[j]) + 0.5 * F.mse_loss(v, R[j])
        opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(j)
    sch.step()
    with torch.no_grad():
        j = torch.from_numpy(va).to(dev); lg, v = net(obs[j]); lg = masked_logits(lg, mask[j])
        acc = (lg.argmax(1) == act[j]).float().mean().item(); vl = F.mse_loss(v, R[j]).item()
    print(f'epoch {ep+1}/{EP} loss {tl/len(tr):.4f} val acc {acc:.3f} val vloss {vl:.4f} {time.time()-t0:.0f}s', flush=True)
torch.save({'state': net.state_dict(), 'D': D}, out + '.pt'); export(net, out); print('saved', out)
