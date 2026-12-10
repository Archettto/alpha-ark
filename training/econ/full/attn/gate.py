"""Offline gate of an AttnNet checkpoint on the test games (seed % 10 == 0) of extract.py samples: KL to the teacher,
agreement with its argmax, and the value's correlation with the terminal reward per round bucket next to the stored PPO
value on the same steps (the same numbers as train.py's final section, for any epoch's checkpoint).

usage: python gate.py <state .pt> <npz>[,<npz>…|glob] [out.json]
"""
import glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet, pad_emb  # noqa: E402

src = sys.argv[1]
files = sorted(sum([glob.glob(p) for p in sys.argv[2].split(',')], []))
sd = torch.load(src, map_location='cpu', weights_only=False)
if 'model' in sd: sd = sd['model']
m = AttnNet(dyn=sd['ldyn.weight'].shape[1]); m.load_state_dict(pad_emb(dict(sd), m)); m.eval()
kl_s = ag_s = nm = 0.0
V, PV, RD, Y, HC = [], [], [], [], []
with torch.no_grad():
    for f in files:
        z = np.load(f)
        toff = np.concatenate([[0], np.cumsum(z['tn'].astype(np.int64))]); koff = np.concatenate([[0], np.cumsum(z['kc'].astype(np.int64))])
        te = np.where(z['seed'][z['game']] % int(os.environ.get('SPLIT', 10)) == 0)[0]
        for a in range(0, len(te), 512):
            ix = te[a:a + 512]
            tn, kc = z['tn'][ix].astype(np.int64), z['kc'][ix].astype(np.int64)
            Tm, Km = tn.max(), kc.max()
            tm = np.arange(Tm)[None] < tn[:, None]; km = np.arange(Km)[None] < kc[:, None]
            tix = np.where(tm, toff[ix][:, None] + np.arange(Tm)[None], 0); kix = np.where(km, koff[ix][:, None] + np.arange(Km)[None], 0)
            T = lambda x: torch.from_numpy(np.ascontiguousarray(x))
            b = dict(ti=T(z['ti'][tix].astype(np.int64) * tm[..., None]), tf=T(z['tf'][tix].astype(np.float32)), tmask=T(tm),
                     ct=T(z['ct'][kix].astype(np.int64)), cA=T(z['cA'][kix].astype(np.int64)), cB=T(z['cB'][kix].astype(np.int64)),
                     cI=T(z['cI'][kix].astype(np.int64)), cY=T(z['cY'][kix].astype(np.int64)), cd=T(z['cd'][kix].astype(np.float32)),
                     cp=T(np.where(km[..., None], z['cp'][kix], -1).astype(np.int64)), cmask=T(km))
            lg, v = m(b)
            tl = torch.from_numpy(z['lg'][kix]).masked_fill(~b['cmask'], -1e9)
            p, lt, ls = torch.softmax(tl, 1), torch.log_softmax(tl, 1), torch.log_softmax(lg, 1)
            kl = (p * (lt - ls)).masked_fill(~b['cmask'], 0).sum(1)
            multi = b['cmask'].sum(1) > 1
            kl_s += float((kl * multi).sum()); ag_s += float(((lg.argmax(1) == tl.argmax(1)) & multi).sum()); nm += float(multi.sum())
            V.append(v.numpy()); PV.append(z['value'][ix]); RD.append(z['round'][ix]); Y.append(z['R'][z['game'][ix]]); HC.append(z['HC'][z['game'][ix]])
V, PV, RD, Y, HC = map(np.concatenate, (V, PV, RD, Y, HC))
def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float('nan')
B = [('1-7', (RD >= 1) & (RD <= 7)), ('8-11', (RD >= 8) & (RD <= 11)), ('12-13', (RD >= 12) & (RD <= 13)), ('14', RD == 14), ('15', RD == 15), ('8+', RD >= 8), ('all', RD >= 0)]
res = dict(ckpt=src, steps=len(V), kl=kl_s / nm, agree=ag_s / nm, corr={})
for name, pred in (('attn', V), ('ppo_value', PV)):
    row = {b: round(corr(pred[k], Y[k]), 3) for b, k in B}
    row['15_hcpart'] = round(corr(pred[RD == 15], HC[RD == 15]), 3)
    res['corr'][name] = row
print(json.dumps(res), flush=True)
if len(sys.argv) > 3: json.dump(res, open(sys.argv[3], 'w'), indent=1)
