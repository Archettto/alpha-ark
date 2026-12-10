"""Pick the checkpoint with the best eval median (ECON_PICK_METRIC=mean: the eval mean R, for real-battle runs where most
games score 0 or the full reward) in a PPO run log and export it for the JS env.
python3 pick_best.py <run_dir> <out_prefix>   (run inside rl/'s uv env: needs torch)"""
import sys, os, re, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rl'))
from full_net import Net, n_types, n_dyn, vocab, export
run, out = sys.argv[1], sys.argv[2]
best = None
for l in open(os.path.join(run, 'log.txt'), encoding='utf-8'):
    m = re.search(r'iter (\d+).*(?:greedy|sampled) eval \d+: R ([\d.-]+) median ([\d.-]+)', l)
    if m and os.path.exists(os.path.join(run, f'net_{int(m.group(1)):03d}.pt')):
        it, med = int(m.group(1)), float(m.group(2) if os.environ.get('ECON_PICK_METRIC') == 'mean' else m.group(3))
        if best is None or med > best[1]: best = (it, med)
ck = torch.load(os.path.join(run, f'net_{best[0]:03d}.pt'), map_location='cpu')
V = vocab(); net = Net(ck['D'], V, nT=n_types(ck['state']), dyn=n_dyn(ck['state'], V)); net.load_state_dict(ck['state']); export(net, out)
open(out + '.txt', 'w').write(f"iter {best[0]} greedy median {best[1]}{' (eval mean R)' if os.environ.get('ECON_PICK_METRIC') == 'mean' else ''}\n"); print('best', best, '→', out)
