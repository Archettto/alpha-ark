"""How often a generator's greedy (train_gen's evaluate.generate K=0) equals a dataset's start / best layouts (2026-12-13).
   python greedy_vs_start.py <generator .pt> <build_data dir>   (env as for train_gen; CUDA)
t2g2 on the ECON_GEN_LABEL records of T5 i1029: greedy = start 87.8 %, = best 47.6 % (best = start 54.2 %)."""
import sys, torch, numpy as np
sys.path.insert(0, '.')
from data import GenData
from model import Generator
import evaluate
ck_path, ds = sys.argv[1], sys.argv[2]
dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(0.1)
D = GenData(ds, dev)
ck = torch.load(ck_path, map_location=dev, weights_only=False); c = ck['cfg']
m = Generator(D.info['NB'], D.info['FS'], D.info['FG'], D.info['FE'], d=c['d'], L=c['L'], heads=c['heads'], dh=c['dh'], drop=c['drop'], beta=c['beta'], cond_start=c['cond_start'], terrain=c.get('terrain', 0)).to(dev)
m.load_state_dict(ck['model']); m.eval()
idx = D.split_idx('val', best_only=True)[:2000]
gt, gd, *_ = evaluate.generate(m, D, idx, K=0, dev=dev)
ii = torch.as_tensor(idx, device=dev, dtype=torch.long)
st_, sd_ = D.targets(ii, 'start'); yt, yd = D.targets(ii, 'best')
gt = torch.as_tensor(gt, device=dev); gd = torch.as_tensor(gd, device=dev); f = D.A['kind'][ii].long() == 2
same = lambda a, b, c, d: (((a == b) & (c == d)) | ~f).all(1).float().mean().item()
print(f"{ck_path.split('/')[-1]}: greedy = start {same(gt, st_, gd, sd_):.1%}, = best {same(gt, yt, gd, yd):.1%}, best = start {same(yt, st_, yd, sd_):.1%}; tiles = start {((gt == st_) & f).float().sum().item() / f.float().sum().item():.1%}")
