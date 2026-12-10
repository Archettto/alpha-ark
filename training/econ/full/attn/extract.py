"""Compact imitation / value samples from an SH_TOK=1 run (attention net step 2, DESIGN.md).

Per game up to K steps (uniform over its decisions, seeded by the game's seed); per step its tokens, its candidates
(type, ids, dyn features, pointers, the teacher's logits), the action taken, logp, the stored PPO value, round, and the
game's terminal reward (real_reward, linear time bonus 0.5 / 0.5) and hidden-core part. Writes <out>.npz and, with
--clean, deletes the run's large per-step files.

usage: python extract.py <run dir> <out.npz> [K=24] [R0=0] [--clean]   (R0: only decisions in rounds >= R0)
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(ECON_REAL_TB_MODE='linear', ECON_REAL_TB_FA='0.5', ECON_REAL_TB_HC='0.5')
sys.path.insert(0, os.path.dirname(HERE))
import real_reward as rr  # noqa: E402
from tokens import Run  # noqa: E402

BIG = ('obs.f16', 'cd.f16', 'cA.u16', 'cB.u16', 'cI.u16', 'cY.u8', 'ct.u8', 'ti.i16', 'tf.f16', 'cp.i16', 'lg.f32')


def extract(d, out, K=24, R0=0):
    r = Run(d, obs=False)
    DYN = json.load(open(os.path.join(d, 'games.json')))['DYN']
    cd = np.memmap(os.path.join(d, 'cd.f16'), dtype=np.float16, mode='r', shape=(r.K, DYN))
    cY = np.fromfile(os.path.join(d, 'cY.u8'), np.uint8)
    phi = np.fromfile(os.path.join(d, 'phi.f32'), np.float32)
    steps, gidx, seeds, R, HC = [], [], [], [], []
    for g in r.games:
        rl = g.get('real')
        if g.get('err') or not rl or g['n'] == 0: continue
        s0, n = g['start'], g['n']
        rng = np.random.default_rng(g['seed'])
        el = np.arange(s0, s0 + n)
        if R0 > 0: el = el[r.round[el] >= R0]
        if len(el) == 0: continue
        ch = el if len(el) <= K else np.sort(rng.choice(el, K, replace=False))
        steps.append(ch); gidx.append(np.full(len(ch), len(seeds)))
        seeds.append(g['seed']); R.append(rr.reward(rl)); HC.append(rl['hc'] + (0.5 * (rl.get('hcRem') or 0.0) if rl.get('hcl') else 0.0))
    st = np.concatenate(steps)
    tsel = np.concatenate([np.arange(r.toff[s], r.toff[s + 1]) for s in st])
    ksel = np.concatenate([np.arange(r.koff[s], r.koff[s + 1]) for s in st])
    np.savez(out,
             tn=r.tn[st].astype(np.uint8), ti=np.asarray(r.ti[tsel]), tf=np.asarray(r.tf[tsel]),
             kc=r.kc[st].astype(np.int32), ct=r.ct[ksel], cA=r.cA[ksel], cB=r.cB[ksel], cI=r.cI[ksel], cY=cY[ksel],
             cd=np.asarray(cd[ksel]), cp=np.asarray(r.cp[ksel]), lg=r.lg[ksel],
             a=r.a[st], logp=r.logp[st], value=r.value[st], round=r.round[st], phi=phi[st], game=np.concatenate(gidx).astype(np.int32),
             seed=np.array(seeds, np.int64), R=np.array(R, np.float32), HC=np.array(HC, np.float32))
    return len(seeds), len(st), len(tsel), len(ksel)


if __name__ == '__main__':
    d, out = sys.argv[1], sys.argv[2]
    num = [int(a) for a in sys.argv[3:] if a.isdigit()]
    K = num[0] if num else 24
    R0 = num[1] if len(num) > 1 else 0
    ng, ns, nt, nk = extract(d, out, K, R0)
    print(json.dumps(dict(out=out, games=ng, steps=ns, tokens=nt, cands=nk, mb=round(os.path.getsize(out) / 2**20, 1))), flush=True)
    if '--clean' in sys.argv:
        for f in BIG:
            p = os.path.join(d, f)
            if os.path.exists(p): os.remove(p)
