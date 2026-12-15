# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Pretrain the placement generator by imitation (teacher forcing, any order).
  stage a: the built-in layouts (record `start`) of every training state
  stage b: the teacher's best layouts (record `best`), starting from stage a's best checkpoint
Split by match seed as the scorer (test 0, val 1, train >= 2). Each epoch: val loss + greedy match on a val subset;
every --eval-every epochs and at the end of a stage: v5r ratings on --neval val states (evaluate.offline_eval).
Early stop per stage when the val loss has not improved for --patience epochs. Checkpoints in --out:
gen_<stage>_last.pt, gen_<stage>_best.pt (val loss); log lines with timestamps on stdout; summary in summary.json.
Memory guard: exits cleanly (checkpoint saved) when the process RSS > GEN_MAX_RSS_GB (8) or MemAvailable < 2.5 GB;
touch <out>/STOP to stop after the current epoch.

usage: python train_gen.py --data DIR --out DIR [--stages ab] [--init ckpt] [--epochs-a 40 --epochs-b 60] ...
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import GenData
from model import Generator, geometry, any_order_loss, path_loss, decode, add_terrain
import evaluate, scorer_ref

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--stages', default='ab'); ap.add_argument('--init', default='')
ap.add_argument('--epochs-a', type=int, default=40); ap.add_argument('--epochs-b', type=int, default=60)
ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--lr-b', type=float, default=3e-4)
ap.add_argument('--wd', type=float, default=0.02); ap.add_argument('--warm', type=float, default=0.02)
ap.add_argument('--d', type=int, default=192); ap.add_argument('--L', type=int, default=4); ap.add_argument('--heads', type=int, default=6)
ap.add_argument('--dh', type=int, default=96); ap.add_argument('--beta', type=float, default=1.0); ap.add_argument('--drop', type=float, default=0.05)
ap.add_argument('--cond-start', type=int, default=0)   # variant: the built-in layout as an input (then only stage b makes sense)
ap.add_argument('--patience', type=int, default=5); ap.add_argument('--eval-every', type=int, default=5); ap.add_argument('--neval', type=int, default=2000)
ap.add_argument('--K', type=int, default=16); ap.add_argument('--scorer', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../models/scorer_v5r.pt'))
ap.add_argument('--max-hours', type=float, default=6.0); ap.add_argument('--memfrac', type=float, default=0.5)
ap.add_argument('--dev', default=''); ap.add_argument('--bf16', type=int, default=1); ap.add_argument('--max-steps', type=int, default=0)
ap.add_argument('--loss', default='any', choices=['any', 'path'])   # path: model.path_loss (the greedy decode's prefixes; 2026-12-13)
# --terrain 1 (2026-12-15): the terrain input (model.py; zero at the start, an --init checkpoint without it gets it at zero); 0: the earlier network
ap.add_argument('--terrain', type=int, default=1)
args = ap.parse_args()

E = os.environ
dev = torch.device(args.dev or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
if dev.type == 'cuda': torch.cuda.set_per_process_memory_fraction(args.memfrac)
torch.manual_seed(0); np.random.seed(0)
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
def log(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), f'[{(time.time()-T0)/60:6.1f}m]', *a, flush=True)
def rss_gb():
    try:
        for l in open('/proc/self/status'):
            if l.startswith('VmRSS'): return int(l.split()[1]) / 2 ** 20
    except OSError: pass
    return 0.0
def avail_gb():
    try:
        for l in open('/proc/meminfo'):
            if l.startswith('MemAvailable'): return int(l.split()[1]) / 2 ** 20
    except OSError: pass
    return 99.0
MAXRSS = float(E.get('GEN_MAX_RSS_GB', 8))
class Stop(Exception): pass
def guard():
    if rss_gb() > MAXRSS or avail_gb() < 2.5: raise Stop(f'memory guard: rss {rss_gb():.1f} GB, available {avail_gb():.1f} GB')
    if os.path.exists(f'{args.out}/STOP'): raise Stop('STOP file')
    if (time.time() - T0) / 3600 > args.max_hours: raise Stop(f'time limit {args.max_hours} h')

LOSS = path_loss if args.loss == 'path' else any_order_loss
log(f'device {dev}, args {vars(args)}')
D = GenData(args.data, dev)
log(f'data {D.N} states, P {D.P}, NT {D.NT}, rss {rss_gb():.1f} GB' + (f', GPU {torch.cuda.memory_allocated()/2**30:.2f} GiB' if dev.type == 'cuda' else ''))
import terrain as TR   # train/terrain.py (common, imported by data, puts train/ on the path)
model = Generator(D.info['NB'], D.info['FS'], D.info['FG'], D.info['FE'], d=args.d, L=args.L, heads=args.heads, dh=args.dh, drop=args.drop, beta=args.beta, cond_start=args.cond_start,
                  terrain=TR.N if args.terrain else 0).to(dev)
def load_sd(sd):
    """a checkpoint from before the terrain input: it is added at zero (the same model)"""
    sd = dict(sd)
    if args.terrain: add_terrain(dict(model.cfg, terrain=0), sd, TR.N)
    model.load_state_dict(sd)
if args.init:
    ck = torch.load(args.init, map_location=dev, weights_only=False); load_sd(ck['model']); log(f'init from {args.init} ({ck.get("stage")} epoch {ck.get("epoch")})')
log(f'params {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
scorer = scorer_ref.load_scorer(args.scorer, dev); log(f'scorer {args.scorer}')
amp = (lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16)) if (args.bf16 and dev.type == 'cuda') else (lambda: torch.autocast(device_type='cpu', enabled=False))

val_all = D.split_idx('val', best_only=True)
rs = np.random.RandomState(1)
eval_keys = np.sort(rs.choice(val_all, min(args.neval, len(val_all)), replace=False))
raws = evaluate.load_raw(f'{args.data}/eval_raw.jsonl', eval_keys)
log(f'eval states {len(raws)} (val), rss {rss_gb():.1f} GB')
summary = json.load(open(f'{args.out}/summary.json')) if os.path.exists(f'{args.out}/summary.json') else {}

@torch.no_grad()
def val_loss(idx, target, n=8192):
    model.eval()
    g = torch.Generator(device=dev); g.manual_seed(123)
    idx = idx[:n]; agg = []; w = []
    for a in range(0, len(idx), args.bs):
        ii = torch.as_tensor(idx[a:a + args.bs], device=dev, dtype=torch.long)
        bt = D.batch(ii); geo = geometry(D.tb, bt['frg'], bt['tiles'], bt['route'])
        tt, td = D.targets(ii, target)
        with amp(): loss, m = LOSS(model, bt, tt, td, geo, g)
        agg.append(torch.stack(list(m.values())).float().cpu().numpy()); w.append(len(ii))
    model.train()
    A = np.average(np.array(agg), axis=0, weights=w)
    return dict(loss=float(A[0]), marg=float(A[1]), cond=float(A[2]), acc_tile=float(A[3]), acc_td=float(A[4]), acc_joint=float(A[5]))

@torch.no_grad()
def greedy_match(idx, target, n=4096):
    """GPU-only: greedy layouts vs the target (same slot -> same tile and facing), and vs the built-in"""
    idx = idx[:n]
    gt, gd, *_ = evaluate.generate(model, D, idx, K=0, dev=dev)
    ii = torch.as_tensor(idx, device=dev, dtype=torch.long)
    yt, yd = D.targets(ii, target); st_, sd_ = D.targets(ii, 'start')
    gt = torch.as_tensor(gt, device=dev); gd = torch.as_tensor(gd, device=dev)
    f = D.A['kind'][ii].long() == 2
    same = lambda a, b, c, d: (((a == b) & (c == d)) | ~f).all(1).float().mean().item()
    tile = ((gt == yt) & f).float().sum().item() / f.float().sum().item()
    moved = ((gt != st_) & f).float().sum().item() / f.float().sum().item()
    return dict(exact=same(gt, yt, gd, yd), tile=tile, eq_start=same(gt, st_, gd, sd_), moved=moved)

def save(path, stage, ep, extra=None):
    torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'stage': stage, 'epoch': ep, 'data': args.data, 'P': D.P, 'NT': D.NT, **(extra or {})}, path)

def run_stage(stage):
    target = 'start' if stage == 'a' else 'best'
    tr = D.split_idx('train', best_only=(stage == 'b')); va = D.split_idx('val', best_only=(stage == 'b'))
    rs = np.random.RandomState(7); va = va[rs.permutation(len(va))]
    epochs = args.epochs_a if stage == 'a' else args.epochs_b
    lr = args.lr if stage == 'a' else args.lr_b
    spe = math.ceil(len(tr) / args.bs); total = epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd, betas=(0.9, 0.98))
    warm = max(1, int(args.warm * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    log(f'=== stage {stage}: target {target}, train {len(tr)} val {len(va)} states, {epochs} epochs × {spe} steps, lr {lr}')
    g = torch.Generator(device=dev); g.manual_seed(1000 + ord(stage))
    best, bad, step = 1e9, 0, 0
    hist = summary.setdefault(stage, {'epochs': []})
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(tr); t0 = time.time(); agg = torch.zeros(6, device=dev); nb = 0
        for a in range(0, len(perm) - args.bs + 1, args.bs):      # full batches only (fixed shapes)
            ii = torch.as_tensor(perm[a:a + args.bs], device=dev, dtype=torch.long)
            bt = D.batch(ii); tt, td = D.targets(ii, target)
            with torch.no_grad(): geo = geometry(D.tb, bt['frg'], bt['tiles'], bt['route'])
            with amp(): loss, m = LOSS(model, bt, tt, td, geo, g)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            agg += torch.stack(list(m.values())).float(); nb += 1; step += 1
            if nb % 100 == 0:
                guard()
                if nb % 200 == 0:
                    A = (agg / nb).cpu().numpy(); mem = f', GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB' if dev.type == 'cuda' else ''
                    log(f'  {stage} ep {ep} step {nb}/{spe}: loss {A[0]:.4f} (marg {A[1]:.4f} cond {A[2]:.4f}) acc tile {A[3]:.3f} tile+dir {A[4]:.3f} joint {A[5]:.3f}  '
                        f'{nb/(time.time()-t0):.1f} it/s, lr {sched.get_last_lr()[0]:.2e}, rss {rss_gb():.1f} GB{mem}')
            if args.max_steps and step >= args.max_steps: break
        A = (agg / max(1, nb)).cpu().numpy()
        v = val_loss(va, target); gm = greedy_match(va, target)
        save(f'{args.out}/gen_{stage}_last.pt', stage, ep)
        improved = v['loss'] < best - 1e-4
        if improved: best = v['loss']; bad = 0; save(f'{args.out}/gen_{stage}_best.pt', stage, ep, {'val': v})
        else: bad += 1
        rec = dict(epoch=ep, time=time.strftime('%H:%M:%S'), sec=round(time.time() - t0), train_loss=float(A[0]), **{f'val_{k}': v[k] for k in v}, **{f'greedy_{k}': gm[k] for k in gm})
        log(f'{stage} epoch {ep}: train {A[0]:.4f} | val loss {v["loss"]:.4f} (marg {v["marg"]:.4f} cond {v["cond"]:.4f}) acc tile {v["acc_tile"]:.3f} '
            f'tile+dir {v["acc_td"]:.3f} | greedy: exact {100*gm["exact"]:.1f}% tiles {100*gm["tile"]:.1f}% = built-in {100*gm["eq_start"]:.1f}% moved {100*gm["moved"]:.1f}% '
            f'| {time.time()-t0:.0f}s{" *" if improved else ""}')
        if ep % args.eval_every == 0:
            rec['scorer'] = evaluate.offline_eval(model, D, eval_keys, raws, scorer, dev, K=args.K, log=log, label=f'{stage} ep {ep} val')
        hist['epochs'].append(rec); json.dump(summary, open(f'{args.out}/summary.json', 'w'), indent=1)
        if bad >= args.patience: log(f'stage {stage}: early stop (val loss not better for {args.patience} epochs; best {best:.4f})'); break
        if args.max_steps and step >= args.max_steps: break
        guard()
    # final eval of the stage's best checkpoint
    ck = torch.load(f'{args.out}/gen_{stage}_best.pt', map_location=dev, weights_only=False); load_sd(ck['model'])
    log(f'stage {stage} best: epoch {ck["epoch"]}, val loss {ck["val"]["loss"]:.4f}')
    hist['best_epoch'] = ck['epoch']; hist['best_val'] = ck['val']
    hist['final_eval'] = evaluate.offline_eval(model, D, eval_keys, raws, scorer, dev, K=args.K, log=log, label=f'{stage} best val')
    json.dump(summary, open(f'{args.out}/summary.json', 'w'), indent=1)

try:
    for stage in args.stages:
        if stage == 'b' and 'a' not in args.stages and not args.init and os.path.exists(f'{args.out}/gen_a_best.pt'):
            load_sd(torch.load(f'{args.out}/gen_a_best.pt', map_location=dev, weights_only=False)['model']); log('init from gen_a_best.pt')
        run_stage(stage)
    log('done')
except Stop as e:
    log(f'stopped: {e}')
    save(f'{args.out}/gen_stopped.pt', '?', -1)
    sys.exit(3)
