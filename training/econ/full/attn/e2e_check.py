"""End-to-end check of the Rust attention net inside sh_env: a run played by an exported AttnNet with SH_TOK=1 records
the tokens and the logits / value the Rust forward produced; PyTorch recomputes them from the recorded tokens.

usage: python e2e_check.py <run dir> <state .pt> [N=2000]
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet, pad_emb  # noqa: E402
from tokens import Run  # noqa: E402

d, src = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
sd = torch.load(src, map_location='cpu', weights_only=False)
sd = sd.get('model', sd.get('net', sd))   # train.py state / ppo_attn.py net_NNN.pt or state.pt / a bare state dict
m = AttnNet(dyn=sd['ldyn.weight'].shape[1]); m.load_state_dict(pad_emb(dict(sd), m)); m.eval()
r = Run(d, obs=False)
DYN = json.load(open(os.path.join(d, 'games.json')))['DYN']
cd = np.memmap(os.path.join(d, 'cd.f16'), dtype=np.float16, mode='r', shape=(r.K, DYN))
cY = np.fromfile(os.path.join(d, 'cY.u8'), np.uint8)
multi = np.where(r.kc > 1)[0]
steps = np.sort(np.random.default_rng(0).choice(multi, min(N, len(multi)), replace=False))
dl = dv = 0.0; agree = 0
with torch.no_grad():
    for s in steps:
        ti, tf, cp, lg = r.step(s)
        k0, k1 = r.koff[s], r.koff[s + 1]
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x))[None]
        b = dict(ti=T(ti.astype(np.int64)), tf=T(tf), tmask=torch.ones(1, len(ti), dtype=torch.bool), ct=T(r.ct[k0:k1].astype(np.int64)),
                 cA=T(r.cA[k0:k1].astype(np.int64)), cB=T(r.cB[k0:k1].astype(np.int64)), cI=T(r.cI[k0:k1].astype(np.int64)), cY=T(cY[k0:k1].astype(np.int64)),
                 cd=T(np.asarray(cd[k0:k1], np.float32)), cp=T(cp.astype(np.int64)), cmask=torch.ones(1, k1 - k0, dtype=torch.bool))
        pl, pv = m(b)
        dl = max(dl, float(np.abs(pl[0].numpy() - lg).max())); dv = max(dv, abs(float(pv[0]) - float(r.value[s])))
        agree += int(np.argmax(pl[0].numpy()) == np.argmax(lg))
print(json.dumps(dict(steps=len(steps), max_dlogit=dl, max_dvalue=dv, argmax_agree=agree / max(1, len(steps)))))
