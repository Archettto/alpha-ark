"""Parity of the GPU forward server (infer_server.py) with the Rust CPU forward: from a run played with ECON_INFER_SOCK and
SH_TOK=1 (its lg.f32 / value.f32 are the server's), N random multi-candidate steps → the reference lines of
`sh_env attn-check <net> <lines>`, which recomputes them on the CPU and prints the largest |Δlogit| and |Δvalue|.

usage: python infer_check.py <run dir> <out .jsonl> [N=2000]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokens import Run  # noqa: E402

d, outp = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
r = Run(d, obs=False)
DYN = json.load(open(os.path.join(d, 'games.json')))['DYN']
cd = np.memmap(os.path.join(d, 'cd.f16'), dtype=np.float16, mode='r', shape=(r.K, DYN))
cY = np.fromfile(os.path.join(d, 'cY.u8'), np.uint8)
multi = np.where(r.kc > 1)[0]
steps = np.sort(np.random.default_rng(0).choice(multi, min(N, len(multi)), replace=False))
with open(outp, 'w') as f:
    for s in steps:
        ti, tf, cp, lg = r.step(s)
        k0, k1 = r.koff[s], r.koff[s + 1]
        cands = [[int(r.ct[k]), int(r.cA[k]), int(r.cB[k]), int(r.cI[k]), int(cY[k])] + [float(x) for x in cd[k]] for k in range(k0, k1)]
        f.write(json.dumps(dict(ti=ti.ravel().tolist(), tf=[float(x) for x in tf.ravel()], ptr=cp.tolist(), cands=cands,
                                lg=[float(x) for x in lg], v=float(r.value[s]))) + '\n')
print(json.dumps(dict(steps=len(steps), out=outp)))
