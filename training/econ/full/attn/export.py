"""Export an AttnNet state dict for stronghold-rs (src/econ/attn.rs): <net> (f32 LE, tensors in spec order) + <net>.json
{"kind": "attn", d, heads, layers, dyn, off, chess_off, item_off, tensors} (+ "team": {n, units, ui, f} for a net with the 联合模拟 teammate
pathway, model.py team=True; TEAM=1 adds it, zero-initialised, to a net without it; "pool": 1 likewise for SH_POOL_FEAT's pool_emb, POOL=1).
With --check <npz> [N], also <net>.check.jsonl:
N steps of that sample file with PyTorch's logits and value, for `sh_env attn-check <net> <net>.check.jsonl`.

usage: python export.py <state .pt> <net path> [--check <samples.npz> [N=300]]
       python export.py <state .pt> <net path> --check-run <SH_TOK run dir> [N=300]   (the run's own steps, with tmu / tmf on a
       co-op run: the reference lines carry them)
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AttnNet, pad_emb, pad_team, TM_N, TM_UNITS, TM_UI, TM_F, LAYF  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location='cpu', weights_only=False)
sd = sd.get('model', sd.get('net', sd))   # train.py state / ppo_attn.py net_NNN.pt or state.pt / a bare state dict
L = len({k.split('.')[2] for k in sd if k.startswith('enc.layers.')})
d = sd['emb.weight'].shape[1]
ffn = sd['enc.layers.0.linear1.weight'].shape[0]
dyn = sd['ldyn.weight'].shape[1]
heads = int(os.environ.get('HEADS', 4))
team = 'tm_proj.weight' in sd or os.environ.get('TEAM') == '1'
pool = 'pool_emb.weight' in sd or os.environ.get('POOL') == '1'   # SH_POOL_FEAT's pool_emb (model.py pool=True; POOL=1 adds it at zero)
swap = 'swp.weight' in sd or os.environ.get('SWAP') == '1'   # ECON_SWAP's swp / swa / swb / swp_b0 (model.py swap=True; SWAP=1 adds them, and lay, at their init)
lay = 'lay.weight' in sd or os.environ.get('LAY') == '1' or swap   # ECON_LAYOUT_CHOICE's lay / lay_b0 (model.py lay=True; LAY=1 adds them at their init)
m = AttnNet(d=d, layers=L, heads=heads, ffn=ffn, dyn=dyn, team=team, pool=pool, lay=lay, swap=swap)
m.load_state_dict(pad_team(pad_emb(dict(sd), m), m)); m.eval()
if lay and os.environ.get('LAY_RAND') == '1':   # the Rust / PyTorch parity test of the layout input: random lay weights and lay_b0 (never for play)
    g_ = torch.Generator().manual_seed(int(os.environ.get('LAY_SEED', 0)))
    with torch.no_grad():
        m.lay.weight.copy_(torch.randn(m.lay.weight.shape, generator=g_) * 0.3); m.lay.bias.copy_(torch.randn(m.lay.bias.shape, generator=g_) * 0.3); m.lay_b0.b.fill_(0.7)
if swap and os.environ.get('SWAP_RAND') == '1':   # the same for the swap input
    g_ = torch.Generator().manual_seed(int(os.environ.get('LAY_SEED', 0)) + 1)
    with torch.no_grad():
        for p in (m.swp.weight, m.swp.bias, m.swa.weight, m.swb.weight): p.copy_(torch.randn(p.shape, generator=g_) * 0.3)
        m.swp_b0.b.fill_(0.7)
tensors, buf = [], []
for k, v in m.state_dict().items():
    if k == 'off': continue
    tensors.append([k, list(v.shape)]); buf.append(v.detach().float().numpy().ravel())
np.concatenate(buf).astype('<f4').tofile(dst)
spec = dict(kind='attn', d=d, heads=heads, layers=L, ffn=ffn, dyn=dyn, off=m.off.tolist(), chess_off=m.sec_off['chess'], item_off=m.sec_off['item'], tensors=tensors)
if team: spec['team'] = dict(n=TM_N, units=TM_UNITS, ui=TM_UI, f=TM_F)
if pool: spec['pool'] = 1
if lay: spec['lay'] = LAYF
if swap: spec['swap'] = 1
json.dump(spec, open(dst + '.json', 'w'))
print(f'{dst}: {sum(int(np.prod(s)) for _, s in tensors)} params, d {d} layers {L} heads {heads} ffn {ffn} dyn {dyn} team {team} pool {pool} lay {lay} swap {swap}')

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

if '--check-run' in sys.argv:   # reference lines from a run's own steps (a co-op run: with the team input)
    from tokens import Run
    i = sys.argv.index('--check-run'); rd = sys.argv[i + 1]
    N = int(sys.argv[i + 2]) if len(sys.argv) > i + 2 else 300
    r = Run(rd, obs=False)
    DYN = json.load(open(os.path.join(rd, 'games.json')))['DYN']
    cd_all = np.memmap(os.path.join(rd, 'cd.f16'), dtype=np.float16, mode='r', shape=(r.K, DYN))
    cY_all = np.fromfile(os.path.join(rd, 'cY.u8'), np.uint8)
    multi = np.nonzero(r.kc > 1)[0]
    if os.environ.get('CHECK_LAY') == '1' and r.islay is not None: multi = np.nonzero(r.islay & (r.kc > 1))[0]   # the layout (and swap) steps only
    if os.environ.get('CHECK_LAY') == 'swap' and r.islay is not None: multi = np.nonzero(r.islay & (r.kc > 1) & (r.ct[np.minimum(r.koff[:-1], r.K - 1)] == 15))[0]   # the swap steps only
    rng = np.random.default_rng(0)
    steps = np.sort(rng.choice(multi, min(N, len(multi)), replace=False))
    with open(dst + '.check.jsonl', 'w') as f, torch.no_grad():
        for s in steps:
            ti, tf, cp, _ = r.step(s); k0, k1 = r.koff[s], r.koff[s + 1]
            ti = ti.astype(np.int64); tf = tf.astype(np.float32)
            c = dict(ct=r.ct[k0:k1], cA=r.cA[k0:k1], cB=r.cB[k0:k1], cI=r.cI[k0:k1], cY=cY_all[k0:k1])
            c = {k: v.astype(np.int64) for k, v in c.items()}
            cd = np.asarray(cd_all[k0:k1], np.float32); cp = cp.astype(np.int64)
            T = lambda x: torch.from_numpy(np.ascontiguousarray(x))[None]
            b = dict(ti=T(ti), tf=T(tf), tmask=torch.ones(1, len(ti), dtype=torch.bool), ct=T(c['ct']), cA=T(c['cA']), cB=T(c['cB']), cI=T(c['cI']),
                     cY=T(c['cY']), cd=T(cd), cp=T(cp), cmask=torch.ones(1, k1 - k0, dtype=torch.bool))
            line = {}
            if r.tmu is not None:
                tmu = np.asarray(r.tmu[s], np.int64); tmf = np.asarray(r.tmf[s], np.float32)
                b.update(tmu=T(tmu), tmf=T(tmf)); line.update(tmu=tmu.ravel().tolist(), tmf=[float(x) for x in tmf.ravel()])
            if r.tp is not None:   # SH_POOL_FEAT: the pool-copies input per token
                tp = np.asarray(r.tp[r.toff[s]:r.toff[s + 1]], np.float32); b.update(tp=T(tp)); line.update(tp=[float(x) for x in tp])
            if r.ly is not None and r.islay[s]:   # ECON_LAYOUT_CHOICE: the layout candidates' features (every candidate of the step)
                ly = np.asarray(r.ly[r.lyoff[s]:r.lyoff[s + 1]], np.float32)
                b.update(ly=torch.from_numpy(ly), lyk=torch.arange(k1 - k0)); line.update(ly=[float(x) for x in ly.ravel()])
            lg, v = m(b)
            cands = [[int(c['ct'][j]), int(c['cA'][j]), int(c['cB'][j]), int(c['cI'][j]), int(c['cY'][j])] + [float(x) for x in cd[j]] for j in range(k1 - k0)]
            line.update(ti=ti.ravel().tolist(), tf=[float(x) for x in tf.ravel()], ptr=cp.tolist(), cands=cands, lg=[float(x) for x in lg[0]], v=float(v[0]),
                        lg_run=[float(x) for x in r.lg[k0:k1]])
            f.write(json.dumps(line) + '\n')
    print(f'{dst}.check.jsonl: {len(steps)} steps of {rd} (team input: {r.tmu is not None}, pool input: {r.tp is not None}, layout steps: {int(sum(bool(r.islay[s]) for s in steps)) if r.islay is not None else 0})')
