"""PPO on the battle-free economy env. python rl/ppo.py <init.pt> <run_dir> [iters=80] [games=400] [jobs=10]
reward: shaping γΦ′−Φ (Φ = 0.5 × score of the last finished prep, recorded by env.mjs) + terminal score(R14) − late penalties,
both through the log compression c·log1p(x/c) of common.comp (ECON_COMP, default 30).
GAE γ 0.997 λ 0.95, clip 0.2, entropy 0.005, value 0.5, KL(BC‖π) 0.005. Greedy eval on fixed seeds every 10 iters."""
import sys, os, json, time, subprocess, numpy as np, torch, torch.nn.functional as F
from common import load, Net, masked_logits, export, ECON, REW, game_rewards, COMP
init, run = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 80; GAMES = int(sys.argv[4]) if len(sys.argv) > 4 else 400; JOBS = sys.argv[5] if len(sys.argv) > 5 else '10'
GAMMA, LAM, CLIP, ENT, VF, KLC = 0.997, 0.95, 0.2, 0.005, 0.5, 0.005
EPOCHS, MB, LR = 3, 4096, 1e-4
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
os.makedirs(run, exist_ok=True)
ck = torch.load(init, map_location=dev); D = ck['D']
net, ref = Net(D).to(dev), Net(D).to(dev); net.load_state_dict(ck['state']); ref.load_state_dict(ck['state'])
for p in ref.parameters(): p.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5); start = 0
sp = os.path.join(run, 'state.pt')
if os.path.exists(sp): s = torch.load(sp, map_location=dev); net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['iter'] + 1
log = open(os.path.join(run, 'log.txt'), 'a', encoding='utf-8'); netp = os.path.join(run, 'cur')

def collect(out, games, seed0, greedy, mode='policy'):
    r = subprocess.run(['node', os.path.join(ECON, 'env.mjs'), out, mode, str(games), str(seed0), netp, '1' if greedy else '0', JOBS], cwd=ECON, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])

def adv_ret(meta, d):
    N = meta['N']; adv = np.zeros(N, np.float32); ret = np.zeros(N, np.float32)
    for g in meta['games']:
        s, n = g['start'], g['n']
        if n == 0: continue
        v = d['value'][s:s + n]; r = game_rewards(g, d)
        last = 0.0
        for t in range(n - 1, -1, -1):
            vn = v[t + 1] if t + 1 < n else 0.0; delta = r[t] + GAMMA * vn - v[t]; last = delta + GAMMA * LAM * last; adv[s + t] = last
        ret[s:s + n] = adv[s:s + n] + v
    return adv, ret

for it in range(start, ITERS):
    t0 = time.time(); export(net, netp)
    info = collect(os.path.join(run, 'roll'), GAMES, 60_000_000 + it * 10_000, False)
    meta, d = load(os.path.join(run, 'roll')); adv, ret = adv_ret(meta, d); N = meta['N']
    obs = torch.from_numpy(d['obs'].astype(np.float32)).to(dev); mask = torch.from_numpy(d['mask']).to(dev); act = torch.from_numpy(d['a']).to(dev)
    oldlp = torch.from_numpy(d['logp']).to(dev); A = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).to(dev); Rt = torch.from_numpy(ret).to(dev)
    st = dict(pl=0, vl=0, ent=0, kl=0, klbc=0, clip=0, n=0)
    for ep in range(EPOCHS):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, MB):
            j = perm[i:i + MB]; lg, v = net(obs[j]); lg = masked_logits(lg, mask[j]); la = F.log_softmax(lg, 1)
            lp = la.gather(1, act[j][:, None])[:, 0]; ratio = torch.exp(lp - oldlp[j])
            pl = -torch.min(ratio * A[j], ratio.clamp(1 - CLIP, 1 + CLIP) * A[j]).mean(); vl = F.mse_loss(v, Rt[j])
            ent = -(la.exp() * la.clamp(min=-30)).sum(1).mean()
            with torch.no_grad(): rl, _ = ref(obs[j]); rlp = F.log_softmax(masked_logits(rl, mask[j]), 1)
            klbc = (rlp.exp() * (rlp.clamp(min=-30) - la.clamp(min=-30))).sum(1).mean()
            loss = pl + VF * vl - ENT * ent + KLC * klbc
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            with torch.no_grad(): st['kl'] += (oldlp[j] - lp).mean().item(); st['clip'] += ((ratio - 1).abs() > CLIP).float().mean().item()
            st['pl'] += pl.item(); st['vl'] += vl.item(); st['ent'] += ent.item(); st['klbc'] += klbc.item(); st['n'] += 1
    k = st['n']
    line = f"iter {it} games {info['games']} err {info['errors']} R {info['R']:.2f} dmg {info['dmg']:.2f} surv {info['surv']:.2f} steps {N} pl {st['pl']/k:.4f} vl {st['vl']/k:.3f} ent {st['ent']/k:.3f} kl {st['kl']/k:.4f} klBC {st['klbc']/k:.3f} clip {st['clip']/k:.3f} {time.time()-t0:.0f}s"
    if it % 10 == 9 or it == ITERS - 1:
        export(net, netp); ev = collect(os.path.join(run, 'eval'), 200, 9_200_000, True)
        Rs = sorted(x['R'] for x in json.load(open(os.path.join(run, 'eval', 'games.json')))['games'] if not x.get('err'))
        line += f" | greedy eval 200: R {ev['R']:.2f} median {Rs[len(Rs) // 2]:.2f} dmg {ev['dmg']:.2f} surv {ev['surv']:.2f}"
        torch.save({'state': net.state_dict(), 'D': D}, os.path.join(run, f'net_{it:03d}.pt'))
    print(line, flush=True); log.write(line + '\n'); log.flush()
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'iter': it}, sp)
export(net, netp)
