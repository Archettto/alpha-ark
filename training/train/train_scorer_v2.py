# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Placement scorer: predicts a candidate layout's battle outcome from the state + layout, trained on teacher data.

normal round: LP lost, battle layers, temp layers, kills       boss round: share, kill, boss-fight layers
objective (what a picker maximises): normal −LP + LAM × (layers + temp + pos); boss share + 0.2 × kill × (1 − t/900) (features.py y[1])
loss = MSE on the outcomes + listwise ranking (KL between softmax of true and predicted objectives within a state)
split by match seed (10 % test, 10 % val). Offline metrics on the test states: within-state Spearman, top-1 match with the
teacher's best, regret of the model's pick vs the best evaluated candidate (and vs the start layout / a random one).

usage: uv run train_scorer.py <feat.npz> <out.pt> [epochs=12]
"""
import sys, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

LAM = 0.5
dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')   # cuda = ROCm on the PC
torch.manual_seed(0); np.random.seed(0)
D = np.load(sys.argv[1]); OUT = sys.argv[2]; EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
s_sid, s_sf, s_mask, s_gl, s_ecnt, s_meta = (D[k] for k in ('s_sid', 's_sf', 's_mask', 's_gl', 's_ecnt', 's_meta'))
c_state, c_tile, c_dir, c_front, c_behind, c_geo, c_y, c_pos = (D[k] for k in ('c_state', 'c_tile', 'c_dir', 'c_front', 'c_behind', 'c_geo', 'c_y', 'c_pos'))
NS, T = s_sid.shape; G = 19 * 21
boss_state = s_meta[:, 2].astype(bool)
# candidate ranges per state (contiguous)
starts = np.searchsorted(c_state, np.arange(NS)); ends = np.searchsorted(c_state, np.arange(NS), side='right')
split = (s_meta[:, 0] * 2654435761 % 2 ** 32) % 10
pa, pb_ = [], []
for st_ in range(NS):
    a0, n = starts[st_], ends[st_] - starts[st_]
    for j in range(1, n - 1, 2): pa.append(a0 + j); pb_.append(a0 + j + 1)
PA = np.array(pa, np.int64); PB = np.array(pb_, np.int64); PST = c_state[PA]
pair_ranges = (np.searchsorted(PST, np.arange(NS)), np.searchsorted(PST, np.arange(NS), side='right'))
tr_idx = np.where(split >= 2)[0]; va_idx = np.where(split == 1)[0]; te_idx = np.where(split == 0)[0]
print(f'same-seed pairs {len(PA)}'); print(f'states {NS} (boss {boss_state.sum()}), candidates {len(c_state)}; train/val/test states {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}; device {dev}')

# targets normalised
YS = np.array([10, 20, 10, 50, 1], np.float32)       # normal: lp, layers, temp, kills
YB = np.array([1, 1, 1, 1, 1], np.float32)           # boss: share, kill, layers/50
def true_obj(y, pos, boss):
    return np.where(boss, y[:, 0] + 0.2 * y[:, 1], -y[:, 0] + LAM * (y[:, 1] + y[:, 2] + pos))

T_ = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
S = dict(sid=T_(s_sid, torch.long), sf=T_(s_sf), mask=T_(s_mask), gl=T_(s_gl), ecnt=T_(np.log1p(s_ecnt)), stage=T_(s_meta[:, 3], torch.long), boss=T_(s_meta[:, 4], torch.long))
# compact dtypes on the device (4.5 M candidates: ~2 GB instead of ~6.5 GB), cast per batch in forward
C = dict(tile=T_((c_tile.astype(np.int32) % (G + 1)).astype(np.int16), torch.int16), dir=T_(c_dir, torch.int8), front=T_(c_front, torch.int8), behind=T_(c_behind, torch.int8), geo=T_(c_geo, torch.float16))
Y = T_(c_y); POS = T_(c_pos); ISB = T_(boss_state[c_state]).bool(); CST = T_(c_state, torch.long)
for k in S: S[k] = S[k].to(dev)
for k in C: C[k] = C[k].to(dev)
Y, POS, ISB, CST = Y.to(dev), POS.to(dev), ISB.to(dev), CST.to(dev)
c_tile_bench = torch.as_tensor(c_tile < 0).to(dev)
del c_tile, c_dir, c_front, c_behind, c_geo   # the host copies (≈2 GB) are on the device now

class Scorer(nn.Module):
    def __init__(s, nb=int(s_sid.max()) + 1, fs=s_sf.shape[2], fg=s_gl.shape[1], fe=s_ecnt.shape[1], d=128):
        super().__init__()
        s.idemb = nn.Embedding(nb, 32); s.temb = nn.Embedding(G + 1, 16); s.demb = nn.Embedding(4, 4)
        s.tok = nn.Sequential(nn.Linear(32 + fs + 16 + 4 + 1 + 7 + 2 * (32 + fs), d), nn.GELU(), nn.Linear(d, d))
        s.glob = nn.Sequential(nn.Linear(fg + fe + 16 + 16, d), nn.GELU(), nn.Linear(d, d))
        s.semb = nn.Embedding(16, 16); s.bemb = nn.Embedding(20, 16)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.05, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, 3)
        s.head_n = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))
        s.head_b = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))
    def forward(s, ci):
        st = CST[ci]
        sid, sf, mask = S['sid'][st], S['sf'][st], S['mask'][st]
        base = torch.cat([s.idemb(sid), sf], -1)                                  # B,T,32+fs
        def nb(idx):
            ok = (idx >= 0).float().unsqueeze(-1)
            g = torch.gather(base, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, base.shape[-1]))
            return g * ok
        onb = (~c_tile_bench[ci]).float().unsqueeze(-1)
        x = torch.cat([base, s.temb(C['tile'][ci].long()), s.demb(C['dir'][ci].long()), onb, C['geo'][ci].float(), nb(C['front'][ci].long()), nb(C['behind'][ci].long())], -1)
        x = s.tok(x)
        g = s.glob(torch.cat([S['gl'][st], S['ecnt'][st], s.semb(S['stage'][st]), s.bemb(S['boss'][st])], -1)).unsqueeze(1)
        h = s.enc(torch.cat([g, x], 1), src_key_padding_mask=torch.cat([torch.zeros_like(mask[:, :1]), 1 - mask], 1).bool())
        m = mask.unsqueeze(-1)
        pooled = torch.cat([h[:, 0], (h[:, 1:] * m * onb).sum(1) / (m * onb).sum(1).clamp(min=1)], -1)
        return s.head_n(pooled), s.head_b(pooled)

def predict_obj(model, ci):
    pn, pb = model(ci)
    yn = pn * torch.tensor(YS[:4], device=dev); yb = pb
    isb = ISB[ci]
    obj = torch.where(isb, yb[:, 0] + 0.2 * yb[:, 1], -yn[:, 0] + LAM * (yn[:, 1] + yn[:, 2] + POS[ci]))
    return pn, pb, obj

def batch_cands(states):
    return torch.as_tensor(np.concatenate([np.arange(starts[s], ends[s]) for s in states]), device=dev)

def tobj_np(idx):
    y = c_y[idx]; return true_obj(y, c_pos[idx], boss_state[c_state[idx]])

def losses(model, states):
    ci = batch_cands(states)
    pn, pb, obj = predict_obj(model, ci)
    y = Y[ci]; isb = ISB[ci]
    ln = F.smooth_l1_loss(pn[~isb], (y[~isb, :4] / torch.tensor(YS[:4], device=dev)), beta=0.1) if (~isb).any() else 0
    lb = F.mse_loss(pb[isb], y[isb, :3]) if isb.any() else 0
    # same-seed pairs inside these states: position of each pair member inside ci
    pidx = np.concatenate([np.arange(pair_ranges[0][s], pair_ranges[1][s]) for s in states]) if len(states) else np.zeros(0, np.int64)
    if len(pidx):
        offs = {}; o = 0
        for s in states: offs[s] = o - starts[s]; o += ends[s] - starts[s]
        A = PA[pidx]; Bb = PB[pidx]; sh = np.array([offs[c_state[x]] for x in A])
        ta, tb = tobj_np(A), tobj_np(Bb); d = ta - tb
        boss_p = boss_state[c_state[A]]
        scale = np.where(boss_p, 0.02, 0.25)
        keep = np.abs(d) > np.where(boss_p, 1e-3, 1e-6)
        if keep.any():
            ia = torch.as_tensor(A[keep] + sh[keep], device=dev); ib = torch.as_tensor(Bb[keep] + sh[keep], device=dev)
            tau = torch.as_tensor(np.where(boss_p[keep], 0.03, 0.5), dtype=torch.float32, device=dev)
            lab = torch.as_tensor((d[keep] > 0).astype(np.float32), device=dev)
            w = torch.as_tensor(np.minimum(1.0, np.abs(d[keep]) / scale[keep]), dtype=torch.float32, device=dev)
            logit = (obj[ia] - obj[ib]) / tau
            rank = (F.binary_cross_entropy_with_logits(logit, lab, reduction='none') * w).sum() / w.sum()
        else: rank = torch.zeros((), device=dev)
    else: rank = torch.zeros((), device=dev)
    return 0.3 * ln + 1.0 * lb + 2.0 * rank, (ln, lb, rank)

@torch.no_grad()
def evaluate(model, states, label):
    model.eval()
    sp, top1, regret_m, regret_s, regret_r, gain_vs_start = [], [], [], [], [], []
    rows = {'normal': [], 'boss': []}
    for k in range(0, len(states), 256):
        ss = states[k:k + 256]
        ci = batch_cands(ss)
        _, _, obj = predict_obj(model, ci)
        obj = obj.cpu().numpy(); cc = ci.cpu().numpy()
        o = 0
        for s in ss:
            n = ends[s] - starts[s]; po = obj[o:o + n]; o += n
            y = c_y[starts[s]:ends[s]]; pos = c_pos[starts[s]:ends[s]]
            to = true_obj(y, pos, np.full(n, boss_state[s]))
            best = to.max(); pick = to[po.argmax()]
            r = (best - pick, best - to[0], best - to.mean(), pick - to[0])
            rk_t = to.argsort().argsort(); rk_p = po.argsort().argsort()
            rho = np.corrcoef(rk_t, rk_p)[0, 1] if n > 2 and to.std() > 0 else np.nan
            rows['boss' if boss_state[s] else 'normal'].append((*r, rho, float(to[po.argmax()] >= best - 1e-9)))
    # same-seed pairwise accuracy (decisive pairs only)
    pidx = np.concatenate([np.arange(pair_ranges[0][s], pair_ranges[1][s]) for s in states])
    A, Bb = PA[pidx], PB[pidx]
    allc = np.unique(np.concatenate([A, Bb]))
    pred = {}
    for k in range(0, len(allc), 20000):
        cc = torch.as_tensor(allc[k:k + 20000], device=dev); _, _, o2 = predict_obj(model, cc)
        for c_, v_ in zip(allc[k:k + 20000], o2.cpu().numpy()): pred[c_] = v_
    d = tobj_np(A) - tobj_np(Bb); bp = boss_state[c_state[A]]
    for kind, msk in (('normal', ~bp), ('boss', bp)):
        dec = msk & (np.abs(d) > np.where(bp, 1e-3, 1e-6))
        if dec.any():
            pa_ = np.array([pred[x] for x in A[dec]]) - np.array([pred[x] for x in Bb[dec]])
            print(f'  [{label}] {kind:6s} same-seed pairs: decisive {dec.sum()}/{msk.sum()}  accuracy {100*np.mean(np.sign(pa_) == np.sign(d[dec])):.1f}%  (|Δ|-weighted {100*np.sum(np.abs(d[dec])*(np.sign(pa_)==np.sign(d[dec])))/np.sum(np.abs(d[dec])):.1f}%)')
    out = {}
    for kind, R in rows.items():
        if not R: continue
        A = np.array(R, np.float64)
        out[kind] = A
        print(f'  [{label}] {kind:6s} n={len(A):5d}  regret: model {A[:,0].mean():.4f}  start {A[:,1].mean():.4f}  random {A[:,2].mean():.4f}  | model−start {A[:,3].mean():+.4f}  top1 {100*A[:,5].mean():.1f}%  spearman {np.nanmean(A[:,4]):.3f}')
    model.train()
    if dev.type == 'mps': torch.mps.empty_cache()
    return out

model = Scorer().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
print(f'params {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
BS = 48
steps_per_epoch = math.ceil(len(tr_idx) / BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=EPOCHS * steps_per_epoch, pct_start=0.1)
t0 = time.time()
best_val = None
for ep in range(EPOCHS):
    perm = np.random.permutation(tr_idx); agg = np.zeros(4); nb = 0
    for k in range(0, len(perm), BS):
        loss, (ln, lb, rk) = losses(model, perm[k:k + BS])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if dev.type == 'mps' and nb % 200 == 199: torch.mps.empty_cache()   # variable batch shapes grow the MPS cache (it reached ~20 GB)
        agg += [float(loss), float(ln), float(lb), float(rk)]; nb += 1
    print(f'epoch {ep+1}/{EPOCHS}  loss {agg[0]/nb:.4f} (reg-n {agg[1]/nb:.4f} reg-b {agg[2]/nb:.4f} rank {agg[3]/nb:.4f})  {time.time()-t0:.0f}s', flush=True)
    if (ep + 1) % 3 == 0 or ep + 1 == EPOCHS:
        v = evaluate(model, va_idx, 'val')
        torch.save({'model': model.state_dict(), 'epoch': ep + 1}, OUT)
print('--- test (held-out matches) ---')
evaluate(model, te_idx, 'test')
econ = s_meta[:, 0] >= 60_000_000                       # placement data v2 (economy-model lineups) seeds start at 6.2e7
hidden = econ & boss_state & (s_meta[:, 1] >= 15)
for name, msk in (('test rule-AI lineups', ~econ), ('test econ lineups', econ), ('test hidden core', hidden)):
    idx = te_idx[msk[te_idx]]
    if len(idx): print(f'--- {name}: {len(idx)} states ---'); evaluate(model, idx, name)
torch.save({'model': model.state_dict(), 'epoch': EPOCHS}, OUT)
print(f'saved {OUT}')
