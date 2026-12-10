"""Behaviour cloning of the legacy prep (teacher rollouts of ../env_full.mjs) into the candidate-scoring policy, plus the
value head on the shaped return.   python bc_full.py <data_dir> <out_prefix> [epochs=8]"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from full_net import load, Net, vocab, returns, batch, to_device, run, seg_logsoftmax, export
data, out = sys.argv[1], sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; torch.manual_seed(0)
meta, d = load(data); N, D = meta['N'], meta['D']; V = vocab()
ret = torch.as_tensor(returns(meta, d), device=dev)
cut = meta['games'][int(len(meta['games']) * 0.95)]['start']; tr, va = np.arange(cut), np.arange(cut, N)
T = to_device(d, dev)
net = Net(D, V, dyn=meta['DYN']).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
print(f'steps {N} candidates {meta["K"]} dim {D} X {net.X} train {len(tr)} val {len(va)} device {dev}', flush=True)
MB = 2048
for ep in range(EP):
    t0 = time.time(); perm = np.random.permutation(tr); tl = 0
    for i in range(0, len(perm), MB):
        st, seg, ci, chosen = batch(d, perm[i:i + MB], dev, T)
        lg, v = run(net, T, st, seg, ci); lp = seg_logsoftmax(lg, seg, len(st))
        loss = -lp[chosen].mean() + 0.5 * F.mse_loss(v, ret[st])
        opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(st)
    sch.step()
    with torch.no_grad():
        accs, vls = [], []
        for i in range(0, len(va), MB):
            st, seg, ci, chosen = batch(d, va[i:i + MB], dev, T)
            lg, v = run(net, T, st, seg, ci)
            mx = torch.full((len(st),), -1e30, device=dev).scatter_reduce(0, seg, lg, 'amax', include_self=True)
            hit = (lg[chosen] >= mx - 1e-6).float(); accs.append(hit.mean().item() * len(st)); vls.append(F.mse_loss(v, ret[st]).item() * len(st))
    print(f'epoch {ep+1}/{EP} loss {tl/len(tr):.4f} val acc {sum(accs)/len(va):.3f} val vloss {sum(vls)/len(va):.4f} {time.time()-t0:.0f}s', flush=True)
torch.save({'state': net.state_dict(), 'D': D}, out + '.pt'); export(net, out); print('saved', out)
