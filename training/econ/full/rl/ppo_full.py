"""PPO for the full-control economy env.  python ppo_full.py <init.pt> <run_dir> [iters=150] [games=400] [jobs=10]
reward: γΦ′−Φ shaping on the compressed per-prep score + compressed terminal score (full_net.game_rewards); GAE γ = full_net.GAMMA
(1 since 2026-11-29: no per-action discount) λ 0.95; ECON_VWARM first iterations train the value head only (fine-tuning
from a checkpoint trained with another γ); ECON_KLC the KL weight to the init policy;
clip 0.2, entropy 0.005, value 0.5, KL(init‖π) 0.005; greedy eval on 200 fixed seeds every 10 iterations (mean / median)."""
import sys, os, json, time, subprocess, numpy as np, torch, torch.nn.functional as F
from full_net import load, Net, n_types, n_dyn, vocab, batch, to_device, run, seg_logsoftmax, export, game_rewards, FULL, GAMMA, REAL_RW
init, runp = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 150; GAMES = int(sys.argv[4]) if len(sys.argv) > 4 else 400; JOBS = sys.argv[5] if len(sys.argv) > 5 else '10'
LAM, CLIP, ENT, VF = 0.95, 0.2, 0.005, 0.5
ENT = float(os.environ.get('ECON_ENT', ENT))   # entropy weight override (2026-12-03: 0.001 was the best run, E)
KLC = float(os.environ.get('ECON_KLC', 0.005)); VWARM = int(os.environ.get('ECON_VWARM', 0))
EPOCHS, MB = 3, 2048
LR = float(os.environ.get('ECON_LR', 1e-4))
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
HARDBAN = os.environ.get('ECON_TRAIN_HARDBAN', '')   # hard-ban curriculum: fraction of training games with 精准 + 奥术 greyed (rollouts only, never the greedy eval)
# ECON_SH_ENV=<path to sh_env>: play the rollouts with the Rust port of env_full.mjs (stronghold-rs; same arguments, same output files,
# identical results to env_full.mjs with ECON_FASTFWD=1, ~7× faster per game)
SH_ENV = os.environ.get('ECON_SH_ENV', '')
EVAL_GAMES = int(os.environ.get('ECON_EVAL_GAMES', 1000))   # 2026-11-30: 1000-game evals (200 were too noisy to pick checkpoints)
# ECON_EVAL_GREEDY=0: evaluate by sampling (fixed ECON_SALT stream; 2026-11-30: PPO optimises the sampled policy, greedy
# evaluation had picked the wrong checkpoints); ECON_REAL=1 runs (real battles) log the death / Final Assault / Hidden Core rates
EVAL_GREEDY = os.environ.get('ECON_EVAL_GREEDY', '1') == '1'
# (+ " tb <mean time bonus>" when real_reward.py's time bonus is on — the R / median already include it — and " tbMissing <n>"
# when cleared fights carry no kill time: an env that does not record it pays no bonus)
def real_str(i):
    if 'dead' not in i: return ''
    s = f" dead {i['dead']:.3f} fa {i['faWin']:.3f} hid {i['hidden']:.3f} hc {i['hcClear']:.3f}"
    if i.get('tb') is not None: s += f" tb {i['tb']:.3f}" + (f" tbMissing {i['tbMissing']}" if i.get('tbMissing') else '')
    return s
# ECON_EVAL_STATS=1 (2026-12-02: build / bond shares, layers, pick rates at every evaluation, plotted after training):
# after each eval, ../eval_stats.py <run>/eval <iteration> appends one compact JSON line to <run>/eval_stats.jsonl
# (plot_eval_stats.py draws it). Runs in a subprocess with a timeout; any failure prints one line and training goes on.
EVAL_STATS = os.environ.get('ECON_EVAL_STATS', '0') == '1'
def eval_stats(d, it):
    try:
        r = subprocess.run([sys.executable, os.path.join(FULL, 'eval_stats.py'), d, str(it)], cwd=FULL, capture_output=True, text=True, timeout=300)
        ln = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ''
        if not ln.startswith('{'): raise RuntimeError(f'exit {r.returncode}: {r.stderr.strip()[-300:]}')
        with open(os.path.join(runp, 'eval_stats.jsonl'), 'a', encoding='utf-8') as f: f.write(ln + '\n')
    except Exception as e:
        print(f'eval_stats failed (iteration {it}): {str(e)[:300]}'.replace('\n', ' '), flush=True)
os.makedirs(runp, exist_ok=True); V = vocab()
ck = torch.load(init, map_location=dev); D = ck['D']
nT = n_types(ck['state'])   # 13: widened for 选择自编 (widen_diy.py, ECON_DIY=1)
NDYN = n_dyn(ck['state'], V)   # 92: widened for ECON_MORPHFEAT=1 (widen_morph.py)
net, ref = Net(D, V, nT=nT, dyn=NDYN).to(dev), Net(D, V, nT=nT, dyn=NDYN).to(dev); net.load_state_dict(ck['state']); ref.load_state_dict(ck['state'])
for p in ref.parameters(): p.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5); start = 0
sp = os.path.join(runp, 'state.pt')
if os.path.exists(sp): s = torch.load(sp, map_location=dev); net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['iter'] + 1
log = open(os.path.join(runp, 'log.txt'), 'a', encoding='utf-8'); netp = os.path.join(runp, 'cur')

def collect(out, games, seed0, greedy, train=True):
    env = {k: v for k, v in os.environ.items() if k not in ('ECON_HARDBAN', 'ECON_DYNBAN')}
    if os.environ.get('ECON_TRAIN_DYNBAN') and train: env['ECON_DYNBAN'] = os.environ['ECON_TRAIN_DYNBAN']   # dynamic bans (sh_env ECON_DYNBAN + ECON_DYNBAN_FILE), rollouts only (2026-12-03)
    if HARDBAN and train: env['ECON_HARDBAN'] = HARDBAN   # rollouts only (a sampled eval is not greedy either)
    cmd = [SH_ENV] if SH_ENV else ['node', os.path.join(FULL, 'env_full.mjs')]
    r = subprocess.run(cmd + [out, 'policy', str(games), str(seed0), netp, '1' if greedy else '0', JOBS], cwd=FULL, capture_output=True, text=True, env=env)
    if r.returncode != 0: raise RuntimeError(r.stderr[-2000:])
    info = json.loads(r.stdout.strip().splitlines()[-1])
    if REAL_RW:   # log the reward PPO trains on (real_reward.py), not the env's R
        import real_reward
        info.update(real_reward.summary(json.load(open(os.path.join(out, 'games.json'), encoding='utf-8'))['games']))
    return info

def adv_ret(meta, d):
    N = meta['N']; adv = np.zeros(N, np.float32); ret = np.zeros(N, np.float32)
    for g in meta['games']:
        s, n = g['start'], g['n']
        if n == 0: continue
        v = d['value'][s:s + n]; r = game_rewards(g, d); last = 0.0
        for t in range(n - 1, -1, -1):
            vn = v[t + 1] if t + 1 < n else 0.0; delta = r[t] + GAMMA * vn - v[t]; last = delta + GAMMA * LAM * last; adv[s + t] = last
        ret[s:s + n] = adv[s:s + n] + v
    return adv, ret

for it in range(start, ITERS):
    t0 = time.time(); export(net, netp)
    info = collect(os.path.join(runp, 'roll'), GAMES, 70_000_000 + it * 10_000, False)
    t_roll = time.time() - t0
    meta, d = load(os.path.join(runp, 'roll')); adv, ret = adv_ret(meta, d); N = meta['N']
    if N == 0: raise RuntimeError(f"the rollout recorded no steps ({info}): see the env's stderr (a net / ECON_MORPHFEAT mismatch stops every worker)")
    if d['cd'].shape[1] != NDYN: raise RuntimeError(f"the rollout's candidates carry {d['cd'].shape[1]} dyn features, the net reads {NDYN}: ECON_MORPHFEAT=1 goes with a net widened by widen_morph.py (and the env must support it: the Rust env does not yet)")
    t_upd0 = time.time()
    T = to_device(d, dev)
    multi = np.where(d['kc'] > 1)[0]                                  # forced steps (one candidate) carry no gradient
    A = torch.as_tensor((adv - adv[multi].mean()) / (adv[multi].std() + 1e-8), device=dev); Rt = torch.as_tensor(ret, device=dev); oldlp = torch.as_tensor(d['logp'], device=dev)
    # the reference policy is fixed: its log-probs for every candidate are computed once per iteration (same values as per minibatch)
    RLP = torch.empty(int(d['kc'].sum()), device=dev)
    with torch.no_grad():
        for i in range(0, N, MB):
            st, seg, ci, chosen = batch(d, np.arange(i, min(N, i + MB)), dev, T); rl, _ = run(ref, T, st, seg, ci); RLP[ci] = seg_logsoftmax(rl, seg, len(st))
    acc = torch.zeros(6, device=dev); nmb = 0        # pl vl ent kl klbc clip, summed on the device (one sync per iteration)
    for ep in range(EPOCHS):
        perm = np.random.permutation(N)
        for i in range(0, N, MB):
            st, seg, ci, chosen = batch(d, perm[i:i + MB], dev, T); n = len(st)
            lg, v = run(net, T, st, seg, ci); la = seg_logsoftmax(lg, seg, n); lp = la[chosen]
            ratio = torch.exp(lp - oldlp[st]); m = (T['kc'][st] > 1).float()
            pl = -(torch.min(ratio * A[st], ratio.clamp(1 - CLIP, 1 + CLIP) * A[st]) * m).sum() / m.sum().clamp(min=1)
            vl = F.mse_loss(v, Rt[st])
            pe = torch.exp(la); ent = -torch.zeros(n, device=dev).index_add(0, seg, pe * la).mean()
            rlp = RLP[ci]
            klbc = torch.zeros(n, device=dev).index_add(0, seg, torch.exp(rlp) * (rlp - la)).mean()
            loss = (pl - ENT * ent + KLC * klbc if it >= VWARM else 1.0 * klbc) + VF * vl   # warm-up: the shared trunk follows the value loss, a strong KL to the init keeps the policy in place
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            with torch.no_grad():
                ms = m.sum().clamp(min=1)
                acc += torch.stack([pl.detach(), vl.detach(), ent.detach(), ((oldlp[st] - lp) * m).sum() / ms, klbc.detach(), (((ratio - 1).abs() > CLIP).float() * m).sum() / ms])
            nmb += 1
    st_ = dict(zip(('pl', 'vl', 'ent', 'kl', 'klbc', 'clip'), acc.tolist())); k = nmb
    line = f"iter {it} games {info['games']} err {info['errors']} R {info['R']:.2f} median {info['median']:.2f} dmg {info['dmg']:.2f} steps {N} pl {st_['pl']/k:.4f} vl {st_['vl']/k:.3f} ent {st_['ent']/k:.3f} kl {st_['kl']/k:.4f} klBC {st_['klbc']/k:.3f} clip {st_['clip']/k:.3f} {time.time()-t0:.0f}s roll {t_roll:.0f}s upd {time.time()-t_upd0:.0f}s"
    if it % 10 == 9 or it == ITERS - 1:
        export(net, netp); ev = collect(os.path.join(runp, 'eval'), EVAL_GAMES, 9_200_000, EVAL_GREEDY, train=False)
        line += f" | {'greedy' if EVAL_GREEDY else 'sampled'} eval {EVAL_GAMES}: R {ev['R']:.2f} median {ev['median']:.2f} dmg {ev['dmg']:.2f}{real_str(ev)}"
        torch.save({'state': net.state_dict(), 'D': D}, os.path.join(runp, f'net_{it:03d}.pt'))
        if EVAL_STATS: eval_stats(os.path.join(runp, 'eval'), it)
        if os.environ.get('ECON_EVAL_HOOK'):   # a command run after each eval with <eval dir> <iteration> (2026-12-03: e.g. slices + a dynamic-ban controller)
            hr = subprocess.run(os.environ['ECON_EVAL_HOOK'].split() + [os.path.join(runp, 'eval'), str(it)], capture_output=True, text=True)
            print(f'hook (iteration {it}): ' + (hr.stdout.strip().splitlines() or [''])[-1][:300] + (f' rc {hr.returncode} ' + hr.stderr[-300:] if hr.returncode else ''), file=log, flush=True)
    if 'dead' in info: line = line.replace(f" | ", real_str(info) + " | ", 1) if ' | ' in line else line + real_str(info)
    print(line, flush=True); log.write(line + '\n'); log.flush()
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'iter': it}, sp)
    # hand the iteration's device arrays back (2026-12-01, a 16 GB GPU under WSL: the rollout grows as games get longer, the caching allocator kept
    # every generation and VRAM reached 14 of 16 GB; real2 then hung in a GPU wait under WSL (dxg make_resident ENOMEM))
    del T, A, Rt, oldlp, RLP
    if dev == 'cuda': torch.cuda.empty_cache()
export(net, netp)
