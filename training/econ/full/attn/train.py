"""Imitation + value training of the attention net (DESIGN.md steps 3-4) on extract.py samples, then the offline gate.

Loss per step: cross-entropy of the student's candidate softmax against the teacher's (E +119's logits; = KL + const) on
steps with more than one candidate, + VW × MSE of the value against the game's standardised terminal reward.
Split by game seed: seed % 10 == 0 test, == 1 val, else train. Gate on test: KL to the teacher, agreement with the
teacher's argmax, and the value's correlation with the reward per round bucket next to the stored PPO value (E +119's
critic) on the same steps.

usage: python train.py <out dir> <npz>[,<npz>...|glob] [EPOCHS=8]
env: BATCH (512), LR (3e-4), VW (0.5), SPLIT (10), DATA_DEV (cuda|cpu: where the samples live), MAXG (cap on games, testing)
"""
import glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet  # noqa: E402

OUT = sys.argv[1]
FILES = sorted(sum([glob.glob(p) for p in sys.argv[2].split(',')], []))
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
BATCH, LR, VW = int(os.environ.get('BATCH', 512)), float(os.environ.get('LR', 3e-4)), float(os.environ.get('VW', 0.5))
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DDEV = torch.device(os.environ.get('DATA_DEV', DEV.type))
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
t0 = time.time()
log = open(os.path.join(OUT, 'log.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

# ---------------------------------------------------------------- data: concatenated flat arrays + offsets
keys_t, keys_k, keys_s = ('ti', 'tf'), ('ct', 'cA', 'cB', 'cI', 'cY', 'cd', 'cp', 'lg'), ('tn', 'kc', 'a', 'value', 'round')
A = {k: [] for k in keys_t + keys_k + keys_s + ('game', 'seed', 'R', 'HC')}
ng = 0
for f in FILES:
    z = np.load(f)
    for k in keys_t + keys_k + keys_s: A[k].append(z[k])
    A['game'].append(z['game'] + ng); ng += len(z['seed'])
    for k in ('seed', 'R', 'HC'): A[k].append(z[k])
    P(f'{os.path.basename(f)}: {len(z["seed"])} games {len(z["tn"])} steps ({time.time() - t0:.0f}s)')
A = {k: np.concatenate(v) for k, v in A.items()}
if os.environ.get('MAXG'):
    keep = A['game'] < int(os.environ['MAXG'])
    # trim to whole steps of the first MAXG games (files are concatenated in order, so it is a prefix)
    ns = int(keep.sum()); nt = int(A['tn'][:ns].astype(np.int64).sum()); nk = int(A['kc'][:ns].sum())
    for k in keys_t: A[k] = A[k][:nt]
    for k in keys_k: A[k] = A[k][:nk]
    for k in keys_s + ('game',): A[k] = A[k][:ns]
    for k in ('seed', 'R', 'HC'): A[k] = A[k][:int(os.environ['MAXG'])]
N = len(A['tn'])
toff = np.concatenate([[0], np.cumsum(A['tn'].astype(np.int64))])
koff = np.concatenate([[0], np.cumsum(A['kc'].astype(np.int64))])
gseed = A['seed'][A['game']]
SPLIT = int(os.environ.get('SPLIT', 10))   # test seed % SPLIT == 0, val == 1 (5: critic_probe.py's split)
split = np.where(gseed % SPLIT == 0, 2, np.where(gseed % SPLIT == 1, 1, 0))
tr, va, te = (np.where(split == k)[0] for k in (0, 1, 2))
mu, sd = float(A['R'][np.unique(A['game'][tr])].mean()), float(A['R'][np.unique(A['game'][tr])].std())
Y = (A['R'][A['game']] - mu) / sd
P(f'steps {N} (train {len(tr)} val {len(va)} test {len(te)}), games {len(A["seed"])}, tokens {toff[-1]}, cands {koff[-1]}, R mean {mu:.2f} sd {sd:.2f}')

T = lambda x, dt=None: torch.from_numpy(np.ascontiguousarray(x if dt is None else x.astype(dt))).to(DDEV)
D = dict(ti=T(A['ti']), tf=T(A['tf']), ct=T(A['ct']), cA=T(A['cA'], np.int16), cB=T(A['cB'], np.int16), cI=T(A['cI'], np.int16),
         cY=T(A['cY']), cd=T(A['cd']), cp=T(A['cp']), lg=T(A['lg']))
toff_t, koff_t, tn_t, kc_t, Y_t = T(toff), T(koff), T(A['tn'], np.int64), T(A['kc'], np.int64), T(Y, np.float32)
dyn = A['cd'].shape[1]
del A['ti'], A['tf'], A['cd']


def batch(ix):
    """padded batch of steps ix (numpy) on DEV"""
    i = torch.from_numpy(ix).to(DDEV)
    tn, kc = tn_t[i], kc_t[i]
    Tm, Km = int(tn.max()), int(kc.max())
    ar_t, ar_k = torch.arange(Tm, device=DDEV), torch.arange(Km, device=DDEV)
    tm = ar_t[None] < tn[:, None]; km = ar_k[None] < kc[:, None]
    tix = torch.where(tm, toff_t[i][:, None] + ar_t[None], torch.zeros_like(tm, dtype=torch.long))
    kix = torch.where(km, koff_t[i][:, None] + ar_k[None], torch.zeros_like(km, dtype=torch.long))
    b = dict(ti=D['ti'][tix], tf=D['tf'][tix].float(), tmask=tm, ct=D['ct'][kix].long(), cA=D['cA'][kix].long(), cB=D['cB'][kix].long(),
             cI=D['cI'][kix].long(), cY=D['cY'][kix].long(), cd=D['cd'][kix].float(), cp=D['cp'][kix].long(), cmask=km,
             lg=D['lg'][kix], y=Y_t[i])
    b['ti'] = b['ti'] * tm[..., None]
    b['cp'] = torch.where(km[..., None], b['cp'], torch.full_like(b['cp'], -1))
    return {k: v.to(DEV, non_blocking=True) for k, v in b.items()}


def losses(m, b):
    lg, v = m(b)
    multi = b['cmask'].sum(1) > 1
    tl = b['lg'].masked_fill(~b['cmask'], -1e9)
    p = torch.softmax(tl, 1)
    ls = torch.log_softmax(lg, 1)
    lt = torch.log_softmax(tl, 1)
    kl = (p * (lt - ls)).masked_fill(~b['cmask'], 0.0).sum(1)
    agree = (lg.argmax(1) == tl.argmax(1)).float()
    pl = (kl * multi).sum() / multi.sum().clamp(min=1)
    vl = ((v - b['y']) ** 2).mean()
    return pl, vl, kl, agree, multi, v


m = AttnNet(dyn=dyn).to(DEV)
P(f'params {sum(p.numel() for p in m.parameters())}, device {DEV}, data on {DDEV}')
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
steps_ep = math.ceil(len(tr) / BATCH); total = steps_ep * EPOCHS; warm = max(1, min(1000, total // 20))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
ck = os.path.join(OUT, 'state.pt')
ep0, best, hist = 0, None, []
if os.path.exists(ck):
    s = torch.load(ck, map_location=DEV, weights_only=False)
    m.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); ep0, best, hist = s['ep'], s['best'], s['hist']
    P(f'resumed at epoch {ep0}')
rng = np.random.default_rng(1234)


@torch.no_grad()
def evaluate(ix, keep=False):
    m.eval(); sp = sv = sa = n = nm = 0.0; V = []
    for a in range(0, len(ix), 1024):
        b = batch(ix[a:a + 1024])
        pl, vl, kl, agree, multi, v = losses(m, b)
        sp += float((kl * multi).sum()); sa += float((agree * multi).sum()); nm += float(multi.sum())
        sv += float(vl) * len(v); n += len(v)
        if keep: V.append(v.float().cpu().numpy())
    m.train()
    return dict(kl=sp / max(nm, 1), agree=sa / max(nm, 1), vmse=sv / n), (np.concatenate(V) if keep else None)


for ep in range(ep0, EPOCHS):
    perm = tr[rng.permutation(len(tr))]
    tl = tv = 0.0; te0 = time.time()
    for j, a in enumerate(range(0, len(perm), BATCH)):
        b = batch(perm[a:a + BATCH])
        pl, vl, *_ = losses(m, b)
        loss = pl + VW * vl
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        tl += float(pl); tv += float(vl)
        if j % 200 == 0: P(f'  ep {ep} it {j}/{steps_ep} kl {float(pl):.4f} vmse {float(vl):.4f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)')
    r, _ = evaluate(va)
    r.update(ep=ep, train_kl=tl / steps_ep, train_vmse=tv / steps_ep, sec=round(time.time() - te0))
    hist.append(r); P(json.dumps(r))
    if best is None or r['vmse'] + r['kl'] < best['vmse'] + best['kl']:
        best = r; torch.save(m.state_dict(), os.path.join(OUT, 'best.pt'))
    torch.save(m.state_dict(), os.path.join(OUT, f'ep{ep}.pt'))
    torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep + 1, best=best, hist=hist), ck)

# ---------------------------------------------------------------- gate on test
m.load_state_dict(torch.load(os.path.join(OUT, 'best.pt'), map_location=DEV))
r, V = evaluate(te, keep=True)
rd = A['round'][te]; yt = A['R'][A['game'][te]]; hc = A['HC'][A['game'][te]]; pv = A['value'][te]
def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float('nan')
B = [('1-7', (rd >= 1) & (rd <= 7)), ('8-11', (rd >= 8) & (rd <= 11)), ('12-13', (rd >= 12) & (rd <= 13)), ('14', rd == 14), ('15', rd == 15), ('8+', rd >= 8), ('all', rd >= 0)]
rows = {}
for name, pred in (('attn', V), ('ppo_value', pv)):
    row = {b: round(corr(pred[k], yt[k]), 3) for b, k in B}
    row['15_hcpart'] = round(corr(pred[rd == 15], hc[rd == 15]), 3)
    rows[name] = row; P(name, json.dumps(row))
res = dict(test=r, best_val=best, hist=hist, corr=rows, n_test=len(te), files=FILES, epochs=EPOCHS, batch=BATCH, lr=LR, vw=VW, R_mu=mu, R_sd=sd, sec=round(time.time() - t0))
json.dump(res, open(os.path.join(OUT, 'result.json'), 'w'), indent=1)
P('test', json.dumps(r), f'done {time.time() - t0:.0f}s')
