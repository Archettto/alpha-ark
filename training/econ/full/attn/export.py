"""Export an AttnNet state dict for stronghold-rs (src/econ/attn.rs): <net> (f32 LE, tensors in spec order) + <net>.json
{"kind": "attn", d, heads, layers, dyn, off, chess_off, item_off, tensors}. With --check <npz> [N], also <net>.check.jsonl:
N steps of that sample file with PyTorch's logits and value, for `sh_env attn-check <net> <net>.check.jsonl`.

usage: python export.py <state .pt> <net path> [--check <samples.npz> [N=300]]
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet, pad_emb  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location='cpu', weights_only=False)
sd = sd.get('model', sd.get('net', sd))   # train.py state / ppo_attn.py net_NNN.pt or state.pt / a bare state dict
L = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})
d = sd['emb.weight'].shape[1]
ffn = sd['enc.layers.0.linear1.weight'].shape[0]
dyn = sd['ldyn.weight'].shape[1]
heads = int(os.environ.get('HEADS', 4))
m = AttnNet(d=d, layers=L, heads=heads, ffn=ffn, dyn=dyn)
m.load_state_dict(pad_emb(dict(sd), m)); m.eval()
tensors, buf = [], []
for k, v in m.state_dict().items():
    if k == 'off': continue
    tensors.append([k, list(v.shape)]); buf.append(v.detach().float().numpy().ravel())
np.concatenate(buf).astype('<f4').tofile(dst)
spec = dict(kind='attn', d=d, heads=heads, layers=L, ffn=ffn, dyn=dyn, off=m.off.tolist(), chess_off=m.sec_off['chess'], item_off=m.sec_off['item'], tensors=tensors)
json.dump(spec, open(dst + '.json', 'w'))
print(f'{dst}: {sum(int(np.prod(s)) for _, s in tensors)} params, d {d} layers {L} heads {heads} ffn {ffn} dyn {dyn}')

if '--check' in sys.argv:
    i = sys.argv.index('--check')
    z = np.load(sys.argv[i + 1])
    N = int(sys.argv[i + 2]) if len(sys.argv) > i + 2 else 300
    toff = np.concatenate([[0], np.cumsum(z['tn'].astype(np.int64))])
    koff = np.concatenate([[0], np.cumsum(z['kc'].astype(np.int64))])
    rng = np.random.default_rng(0)
    steps = np.sort(rng.choice(len(z['tn']), min(N, len(z['tn'])), replace=False))
    with open(dst + '.check.jsonl', 'w') as f, torch.no_grad():
        for s in steps:
            t0, t1, k0, k1 = toff[s], toff[s + 1], koff[s], koff[s + 1]
            ti = z['ti'][t0:t1].astype(np.int64); tf = z['tf'][t0:t1].astype(np.float32)
            c = {k: z[k][k0:k1].astype(np.int64) for k in ('ct', 'cA', 'cB', 'cI', 'cY')}
            cd = z['cd'][k0:k1].astype(np.float32); cp = z['cp'][k0:k1].astype(np.int64)
            T = lambda x: torch.from_numpy(x)[None]
            b = dict(ti=T(ti), tf=T(tf), tmask=torch.ones(1, len(ti), dtype=torch.bool), ct=T(c['ct']), cA=T(c['cA']), cB=T(c['cB']), cI=T(c['cI']),
                     cY=T(c['cY']), cd=T(cd), cp=T(cp), cmask=torch.ones(1, k1 - k0, dtype=torch.bool))
            lg, v = m(b)
            cands = [[int(c['ct'][j]), int(c['cA'][j]), int(c['cB'][j]), int(c['cI'][j]), int(c['cY'][j])] + [float(x) for x in cd[j]] for j in range(k1 - k0)]
            f.write(json.dumps(dict(ti=ti.ravel().tolist(), tf=[float(x) for x in tf.ravel()], ptr=cp.tolist(), cands=cands,
                                    lg=[float(x) for x in lg[0]], v=float(v[0]))) + '\n')
    print(f'{dst}.check.jsonl: {len(steps)} steps')
