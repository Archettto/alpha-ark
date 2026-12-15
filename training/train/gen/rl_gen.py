# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Stage 2 of the placement generator: RL on real battles (the Rust layout evaluator, stronghold-rs `sh_env serve`).

Per iteration:
  - B states from the evaluator's pool (economy-policy games, the teacher's sampling: normal rounds by --pn, every
    leader round); the pool is refilled --refill states at a time (the seed cursor moves on), used states are dropped;
  - per state K layouts sampled from the generator (temperature 1, the evaluator's legality: summon range rules as
    online.py), plus the built-in layout as a reference; all of them battled on the same --seeds fresh seeds;
  - advantage A = v − mean of the state's valid samples (the teacher objective v, mean over the seeds), divided by a
    running std per round type (normal / leader: very different scales), clipped to ±--adv-clip;
  - leader rounds (--leader-obj linear, the default since 2026-12-02: leader kills came right at the time limit,
    weight 0.5 as the economy's time bonus): v = share + --leader-w (0.5) × kill × max(0, 1 − t / 120), t the kill time in
    seconds of the in-game clock (the evaluator's sec / timeScale) and 120 the round's countdown (simdata game.bossRules;
    common.leader_objective), recomputed here from the evaluator's per-seed results; --leader-obj inverse: share + w × kill ×
    min(1, --leader-t0 (15) / t); --leader-obj old keeps the evaluator's v (share + 0.2 × kill × max(0, 1 − sec / 900)).
    A run resumed with another objective than its cur.pt's resets the leader advantage scale and the best held-out score
    (best.pt is then rewritten at the next held-out);
  - loss per sequence = Σ_steps −min(r·A, clip(r, 1±ε)·A) + β·KL(π ‖ π_pretrained) − c·H (c only while the policy's
    per-step entropy is below --ent-floor); r = π/π_behaviour per step (1 on-policy; with --overlap 1 the update uses
    the previous batch while this one is battled, one update stale).
Held-out: --hold-mix + --hold-boss fixed states (fixed seeds, kept in the pool), every --hold-every iterations the greedy
generator vs the built-in layout on --hold-seeds shared seeds (paired Δv ± SE per round type); best.pt by the
held-out score (Δv / std of the built-in v over the held-out states, per type, averaged over all held-out states).
Every evaluated (state, plan, results) goes to records/rec_*.jsonl.gz in the pdata format (state + start + match +
cands [{plan, res, pos, v, n, src, lp}] + best + seeds): future scorer training data.
Robust: evaluator timeouts / exits -> restart (held-out states rebuilt and checked, the batch skipped), the pool cap is
respected, a memory guard (process RSS, MemAvailable), STOP file, --max-hours; --resume continues from cur.pt.

usage: python rl_gen.py --sh-env BIN --net NET --init CKPT --out DIR [--threads 12] [--B 64] [--K 16] ...
env: ECON_VERSION, SP_REPO, SH_SIMDATA, SH_TABLES as for the evaluator

2026-12-05 options (placement plan step T2; all off by default = the loop above):
- **States like the economy's own games**: --real 1 --gen 1 [--diy 1] [--lowlp 0] [--greedy-states 1] (sh_env serve `states`
  options). The games are played out with real battles; the in-process generator (ECON_GEN_RS) lays out every round; the
  state is taken after its layout, so `start` is the generator's greedy layout. --diy needs ECON_DIY=1 and its data in
  the env; --lowlp 0 keeps the FA's real LP.
- **--prep-end 1**: each plan's battles start after the prep end, as the env's fights do (serve eval `prepEnd`: the
  休整期结束时 traits, some positional, add layers there).
- **--leader-lam λ [--leader-lam-temp λt]**: Final Assault states (leader, not hidden) add λ × the fight's permanent layer
  gains (res[3]) and λt (default λ) × its temporary ones (res[4]) to v. Those layers carry into the Hidden Core; λ comes
  from sh_env fachain / fachain_report.py.
- **--leader-frac f**: each batch takes round(f · B) leader states when the queue has them. The supply's own mix follows
  --pn (≈ 2 leader states per game vs pn × 13 normal ones: pn ≈ 0.15 gives about half), and a normal backlog beyond 4 B is
  dropped.
- **--leader-K / --leader-seeds**: samples and battle seeds per leader state. A batch then runs as a normal group and a
  leader group, each weighted by its share of the batch's states.
- **--bc-coef c [--bc-kind leader|all]**: imitate each state's best sample by real battles (highest v, when it beats the
  start). The loss gets −c · log π(that sequence), unclipped, next to the PPO term.
"""
import os, sys, json, time, math, gzip, argparse, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import online as O
import policy as PL
from evalsrv import Evaluator, Timeout, Dead

ap = argparse.ArgumentParser()
ap.add_argument('--sh-env', required=True); ap.add_argument('--net', required=True)
ap.add_argument('--init', required=True); ap.add_argument('--out', required=True); ap.add_argument('--resume', type=int, default=0)
ap.add_argument('--threads', type=int, default=12); ap.add_argument('--cap', type=int, default=3000); ap.add_argument('--nice', type=int, default=0)
ap.add_argument('--t-eval', type=float, default=300); ap.add_argument('--t-states', type=float, default=900)
ap.add_argument('--B', type=int, default=64); ap.add_argument('--K', type=int, default=16); ap.add_argument('--seeds', type=int, default=4)
ap.add_argument('--pn', type=float, default=0.4); ap.add_argument('--hardban', type=float, default=0.3); ap.add_argument('--boss', default='all')
ap.add_argument('--refill', type=int, default=512); ap.add_argument('--seed0', type=int, default=980_000_000)
ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--wd', type=float, default=0.0); ap.add_argument('--gclip', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=0.05); ap.add_argument('--kl-target', type=float, default=0.0)   # > 0: adapt β toward this KL per layout
ap.add_argument('--ent-floor', type=float, default=1.0); ap.add_argument('--ent-coef', type=float, default=0.02)
ap.add_argument('--clip', type=float, default=0.2); ap.add_argument('--adv-clip', type=float, default=5.0); ap.add_argument('--adv-ema', type=float, default=0.99)
ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--overlap', type=int, default=1); ap.add_argument('--rows', type=int, default=768)
ap.add_argument('--hold-mix', type=int, default=192); ap.add_argument('--hold-boss', type=int, default=64); ap.add_argument('--hold-seed0', type=int, default=975_000_000)
ap.add_argument('--hold-seeds', type=int, default=16); ap.add_argument('--hold-every', type=int, default=100)
ap.add_argument('--save-every', type=int, default=25); ap.add_argument('--keep-every', type=int, default=500)
ap.add_argument('--records', type=int, default=1); ap.add_argument('--shard-its', type=int, default=200)
ap.add_argument('--max-hours', type=float, default=8.0); ap.add_argument('--max-its', type=int, default=0)
ap.add_argument('--max-eval-mb', type=float, default=7000); ap.add_argument('--max-rss-gb', type=float, default=8.0); ap.add_argument('--min-avail-gb', type=float, default=2.0)
ap.add_argument('--dev', default=''); ap.add_argument('--memfrac', type=float, default=0.4); ap.add_argument('--bf16', type=int, default=1)   # GPU only
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--leader-obj', choices=('linear', 'inverse', 'old'), default='linear'); ap.add_argument('--leader-w', type=float, default=0.5)
ap.add_argument('--leader-t0', type=float, default=15.0)
ap.add_argument('--real', type=int, default=0); ap.add_argument('--gen', type=int, default=0); ap.add_argument('--diy', type=int, default=0)
ap.add_argument('--lowlp', type=float, default=-1.0); ap.add_argument('--greedy-states', type=int, default=0); ap.add_argument('--prep-end', type=int, default=0)
ap.add_argument('--leader-lam', type=float, default=0.0); ap.add_argument('--leader-lam-temp', type=float, default=None)
ap.add_argument('--leader-frac', type=float, default=0.0); ap.add_argument('--leader-K', type=int, default=0); ap.add_argument('--leader-seeds', type=int, default=0)
ap.add_argument('--bc-coef', type=float, default=0.0); ap.add_argument('--bc-kind', choices=('leader', 'all'), default='leader')
args = ap.parse_args()

E = os.environ
os.makedirs(args.out, exist_ok=True); os.makedirs(f'{args.out}/records', exist_ok=True)
T0 = time.time()
_lk = threading.Lock()
def log(*a):
    with _lk: print(time.strftime('%Y-%m-%d %H:%M:%S'), f'[{(time.time()-T0)/60:6.1f}m]', *a, flush=True)
def rss_gb(pid='self'):
    try:
        for l in open(f'/proc/{pid}/status'):
            if l.startswith('VmRSS'): return int(l.split()[1]) / 2 ** 20
    except OSError: pass
    return 0.0
def avail_gb():
    try:
        for l in open('/proc/meminfo'):
            if l.startswith('MemAvailable'): return int(l.split()[1]) / 2 ** 20
    except OSError: pass
    return 99.0
class Stop(Exception): pass

dev = torch.device(args.dev or ('cuda' if torch.cuda.is_available() else 'cpu'))
if dev.type == 'cuda': torch.cuda.set_per_process_memory_fraction(args.memfrac)
amp = (lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16)) if (args.bf16 and dev.type == 'cuda') else None
torch.manual_seed(args.seed); rng = np.random.RandomState(args.seed)
log(f'device {dev}; ECON_VERSION {E.get("ECON_VERSION")}; args {vars(args)}')

# ---- the leader objective (--leader-obj): the countdowns from the evaluator's own battle data (SH_SIMDATA, its default path) ----
OBJ = {'old': 'old', 'linear': f'linear{args.leader_w:g}', 'inverse': f'inverse{args.leader_w:g}t{args.leader_t0:g}'}[args.leader_obj]
LAM, LAM_T = args.leader_lam, (args.leader_lam if args.leader_lam_temp is None else args.leader_lam_temp)
if LAM or LAM_T: OBJ += f'+fa{LAM:g}/{LAM_T:g}'
if (LAM or LAM_T) and args.leader_obj == 'old': raise SystemExit('--leader-lam needs --leader-obj linear / inverse')
BOSS_RULES = None
if args.leader_obj != 'old':
    _sd = E.get('SH_SIMDATA', 'scratch/simdata.json')
    try: BOSS_RULES = json.load(open(_sd, encoding='utf-8'))['game']['bossRules']
    except (OSError, KeyError, ValueError) as e: raise SystemExit(f'--leader-obj {args.leader_obj} needs the evaluator\'s simdata (SH_SIMDATA={_sd}): {e}')
    _shape = 'max(0, 1 − t / countdown)' if args.leader_obj == 'linear' else f'min(1, {args.leader_t0:g} / t)'
    log(f'leader objective: share + {args.leader_w:g} × kill × {_shape}, t = sec / timeScale (in-game s); countdown, timeScale '
        + ', '.join(f'R{r} {C.leader_clock(r, BOSS_RULES)}' for r in sorted(int(x) for x in (BOSS_RULES.get('levelTime') or {}))))
else:
    log('leader objective: the evaluator\'s v (share + 0.2 × kill × max(0, 1 − sec / 900))')

def relabel(states, reps):
    """--leader-obj linear / inverse: the leader states' v recomputed from the per-seed results (in place; old: the
    evaluator's v)"""
    if BOSS_RULES is None: return reps
    def lay(x, s):   # --leader-lam: a Final Assault's permanent (res[3]) and temporary (res[4]) layer gains, mean over seeds
        if not (LAM or LAM_T) or s.get('hidden'): return 0.0
        return float(np.mean([LAM * y[3] + LAM_T * y[4] for y in x]))
    for s, r in zip(states, reps):
        if r is None or 'error' in r or not s['boss']: continue
        r['v'] = [C.leader_objective(x, s['round'], BOSS_RULES, args.leader_obj, args.leader_w, args.leader_t0) + lay(x, s) if e is None else v
                  for x, e, v in zip(r['res'], r['err'], r['v'])]
    return reps

# ---- models ----
model, ck0 = O.load_gen(args.init, dev)
ref, _ = O.load_gen(args.init, dev)
for p in ref.parameters(): p.requires_grad_(False)
TB = dict(n=-1, tb=None)
def tables():
    """range tables, rebuilt when a 自选 piece brought a range grid not seen before (online.EXTRA_RG, registered by O.feats
    as states arrive; serve_gen.tables). Rows are only appended, so a batch sampled with an older table replays the same with
    a newer one. Built once at the start, a 自选 range first seen mid-run indexed past the table: T2 (2026-12-05) died at
    it 738 on a CUDA gather assert."""
    if TB['n'] != len(O.EXTRA_RG): TB['tb'] = O.range_tables(dev); TB['n'] = len(O.EXTRA_RG)
    return TB['tb']
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
ST = dict(it=0, cursor=args.seed0, beta=args.beta, adv_std={'normal': None, 'leader': None}, best_hold=-1e9, hold_hist=[], states=0, battles=0, restarts=0, obj=OBJ)
if args.resume and os.path.exists(f'{args.out}/cur.pt'):
    ck = torch.load(f'{args.out}/cur.pt', map_location=dev, weights_only=False)
    if 'teremb.weight' in ck['model']: model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    else:   # a cur.pt from before the tile-type input (2026-12-15): the input at zero, Adam's moments rebuilt (one more parameter)
        model.load_state_dict(dict(ck['model'], **{'teremb.weight': torch.zeros_like(model.teremb.weight)})); log('cur.pt without the tile-type input: added at zero, optimizer state reset')
    ST.update(ck['st'])
    rng.set_state(ck['rng']); torch.set_rng_state(ck['torch_rng'].cpu())   # map_location moved it to the GPU
    log(f'resumed from cur.pt: iteration {ST["it"]}, seed cursor {ST["cursor"]}')
    _prev = ck['st'].get('obj', 'old')   # a cur.pt from before 2026-12-02 has no tag: the old objective
    if _prev != OBJ:
        log(f'leader objective changed ({_prev} → {OBJ}): leader advantage scale and best held-out score reset')
        ST['adv_std']['leader'] = None; ST['best_hold'] = -1e9; ST['obj'] = OBJ
log(f'generator {args.init}: {ck0["cfg"]} ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)')

def save(path, extra=None):
    cfg = dict(model.cfg); cfg['NB'] = model.idemb.weight.shape[0]
    torch.save({'model': model.state_dict(), 'cfg': cfg, 'stage': 'rl', 'epoch': ST['it'], 'opt': opt.state_dict(), 'st': ST, 'init': args.init,
                'rng': rng.get_state(), 'torch_rng': torch.get_rng_state(), 'args': vars(args), **(extra or {})}, path + '.tmp')
    os.replace(path + '.tmp', path)

# ---- evaluator (one server thread does every call: no locks) ----
env = dict(E)
STATES_X = {k: v for k, v in (('real', bool(args.real)), ('gen', bool(args.gen)), ('diy', bool(args.diy)), ('greedy', bool(args.greedy_states))) if v}
if args.lowlp >= 0: STATES_X['lowlp'] = args.lowlp
EVAL_X = {'prepEnd': True} if args.prep_end else {}
ev = Evaluator(args.sh_env, args.threads, cap=args.cap, env=env, log=log, stderr_path=f'{args.out}/serve.err', nice=args.nice, t_eval=args.t_eval, t_states=args.t_states,
               eval_extra=EVAL_X, states_extra=STATES_X)
log(f'evaluator requests: states {STATES_X or "teacher games"}, eval {EVAL_X or "prep-end capture"}')
srv = ThreadPoolExecutor(max_workers=1, thread_name_prefix='srv')
SRV_ERR = (Timeout, Dead, RuntimeError, BrokenPipeError, OSError, ValueError)

HOLD = dict(ids=[], states=[], feats=[], sig=None, base=None)
hold_seeds = [int(x) for x in np.random.RandomState(7_000_001).randint(1, 2 ** 31 - 1, args.hold_seeds)]

def sig_of(states):
    return hashlib.md5(json.dumps(states, sort_keys=True).encode()).hexdigest()

def _build_hold():
    """(server thread) the held-out states: fixed seed ranges, so the same states after a restart (checked)"""
    got = []
    for n, s0, pn in ((args.hold_mix, args.hold_seed0, args.pn), (args.hold_boss, args.hold_seed0 + 1_000_000, 0.0)):
        if n: got += ev.states(n, s0, args.net, hardban=args.hardban, pn=pn, boss='all')[0]
    ids, states, feats = [], [], []
    for i, s in got:
        f, _ = O.feats(s)
        if f is None: continue
        ids.append(i); states.append(s); feats.append(f)
    sg = sig_of(states)
    if HOLD['sig'] is not None and sg != HOLD['sig']: log(f'WARNING: held-out states differ after the restart ({sg} vs {HOLD["sig"]})')
    # built-in layout on the held-out seeds (deterministic: computed again after a restart)
    rep = relabel(states, ev.eval_many([(i, [s['start']], hold_seeds) for i, s in zip(ids, states)]))
    keep = [k for k, r in enumerate(rep) if 'error' not in r and r['err'][0] is None]
    if len(keep) < len(ids): log(f'held-out: built-in layout rejected in {len(ids) - len(keep)} states (left out)')
    base = np.array([rep[k]['v'][0] for k in keep], np.float64)
    HOLD.update(ids=[ids[k] for k in keep], states=[states[k] for k in keep], feats=[feats[k] for k in keep], sig=sg, base=base)
    return len(ids)

def _restart(why):
    ST['restarts'] += 1
    for k in range(5):
        try:
            ev.restart(why); _build_hold(); return True
        except SRV_ERR as e:
            log(f'restart attempt {k + 1} failed: {e}'); time.sleep(10 * (k + 1))
    raise Stop('evaluator does not come back')

def on_srv(fn, *a):
    """run fn on the server thread; an evaluator failure restarts it and returns None"""
    def run():
        try: return fn(*a)
        except SRV_ERR as e:
            log(f'evaluator failure in {fn.__name__}: {type(e).__name__}: {e}'); _restart(f'{type(e).__name__}: {e}'); return None
    return srv.submit(run)

def _refill(n, cursor):
    got, done = ev.states(n, cursor, args.net, hardban=args.hardban, pn=args.pn, boss=args.boss)
    return got, done

def _eval(reqs):
    return ev.eval_many(reqs)

def _drop(ids):
    ev.drop(ids); return ev.held

def _info():
    return ev.info()

n = on_srv(_build_hold).result()
if not n: raise SystemExit('no held-out states')
hb = np.array([bool(s['boss']) for s in HOLD['states']])
HOLD['scale'] = {k: float(np.std(HOLD['base'][m]) or 1.0) for k, m in (('normal', ~hb), ('leader', hb)) if m.any()}
log(f'held-out: {len(HOLD["ids"])} states ({int((~hb).sum())} normal, {int(hb.sum())} leader), {args.hold_seeds} seeds, built-in mean v '
    f'normal {HOLD["base"][~hb].mean():.3f} leader {HOLD["base"][hb].mean() if hb.any() else float("nan"):.3f}; scale {HOLD["scale"]}')

# ---- training-state supply ----
QUEUE = []          # (id, state, feats)
pending_fill = None

def _start_fill():
    global pending_fill
    want = min(args.refill, args.cap - ev.held - 2 * args.B)   # room for the in-flight batches
    if want < args.B: return False
    pending_fill = on_srv(_refill, want, ST['cursor'])
    return True

def _take_fill():
    global pending_fill
    r = pending_fill.result(); pending_fill = None
    if r is None: return                                          # restarted
    got, done = r
    ST['cursor'] = int(done['next_seed'])
    bad = []
    for i, s in got:
        f, why = O.feats(s)
        if f is None: bad.append(i); continue
        QUEUE.append((i, s, f))
    if bad: on_srv(_drop, bad)

def supply(nmin, nlead=0):
    """keep at least nmin usable states queued (nlead of them leader states, --leader-frac); the next --refill states are
    asked for ahead of time; with a leader target, a normal backlog beyond 4 B is dropped so the pool cap leaves room"""
    QUEUE[:] = [q for q in QUEUE if q[0][0] == ev.gen]
    nl = lambda: sum(1 for q in QUEUE if q[1]['boss'])
    if pending_fill is not None and pending_fill.done(): _take_fill()
    if pending_fill is None and (len(QUEUE) < nmin + 2 * args.B or nl() < nlead + args.B): _start_fill()
    tries = 0
    while len(QUEUE) < nmin or nl() < nlead:
        if nlead and nl() < nlead:
            norm = [q for q in QUEUE if not q[1]['boss']]
            if len(norm) > 4 * args.B:
                extra = norm[:len(norm) - 4 * args.B]; gone = set(id(q) for q in extra)
                QUEUE[:] = [q for q in QUEUE if id(q) not in gone]; on_srv(_drop, [q[0] for q in extra])
        if pending_fill is None and not _start_fill():
            if len(QUEUE) >= nmin: break                                  # pool cap: this batch with fewer leader states
            raise Stop(f'pool cap: {ev.held} held, cap {args.cap}')
        _take_fill(); tries += 1
        QUEUE[:] = [q for q in QUEUE if q[0][0] == ev.gen]
        if tries >= 20 and len(QUEUE) >= nmin: break

# ---- records ----
rec_f = None; rec_shard = None
def write_records(batch, res, it):
    global rec_f, rec_shard
    if not args.records: return
    shard = it // args.shard_its
    if shard != rec_shard:
        if rec_f: rec_f.close()
        rec_f = gzip.open(f'{args.out}/records/rec_{shard * args.shard_its:07d}.jsonl.gz', 'at'); rec_shard = shard
    for b, (sid, s, f) in enumerate(batch):
        r = res[b]
        if r is None: continue
        cands = []
        for u, (plan, src, cnt, lp) in enumerate(r['uplans']):
            if r['err'][u] is not None: cands.append({'plan': plan, 'err': r['err'][u], 'n': cnt, 'src': src}); continue
            cands.append({'plan': plan, 'res': r['res'][u], 'pos': r['pos'][u], 'v': r['v'][u], 'n': cnt, 'src': src, 'lp': lp})
        ok = [c for c in cands if 'v' in c]
        best = max(ok, key=lambda c: c['v'])['plan'] if ok else s['start']
        line = dict(s); line.update(cands=cands, best=best, seeds=r['seeds'], it=it, net=os.path.basename(args.net), ver=E.get('ECON_VERSION'), vobj=OBJ)
        rec_f.write(json.dumps(line, separators=(',', ':')) + '\n')
    rec_f.flush()

# ---- one batch: sample, battle, learn ----
def sample(batch, mode='sample', K=None):
    K = K or args.K
    F = [f for _, _, f in batch]; S = [s for _, s, _ in batch]
    Bt = O.Batch(F, dev, rep=K)
    g = torch.Generator(device=dev); g.manual_seed(int(rng.randint(2 ** 31)))
    ct, cd, lp, ai, atd, lps, ent, ok = PL.decode(model, Bt, tables(), mode, gen=g, amp=amp)
    ctn, cdn, okn = ct.cpu().numpy(), cd.cpu().numpy(), ok.cpu().numpy()
    plans = [[O.plan_of(S[b], F[b]['kind'], Bt.tiles_np[b * K + k], ctn[b * K + k], cdn[b * K + k]) if okn[b * K + k] else None for k in range(K)] for b in range(len(batch))]
    nsteps = (ai >= 0).sum(1).clamp(min=1)
    return dict(Bt=Bt, plans=plans, ai=ai, atd=atd, lps=lps, lp=lp.cpu().numpy(), ent_step=float((ent / nsteps).mean()), K=K)

def requests(batch, plans, lp, seeds_of):
    """unique plans per state (built-in first) → eval requests + the map back to the samples"""
    reqs, meta = [], []
    for b, (sid, s, f) in enumerate(batch):
        u = {C.plan_sig(s['start']): [s['start'], 'start', 0, None]}
        idx = []
        for k, p in enumerate(plans[b]):
            if p is None: idx.append(-1); continue
            g = C.plan_sig(p)
            if g not in u: u[g] = [p, 'gen', 0, float(lp[b * len(plans[b]) + k])]
            u[g][2] += 1; idx.append(list(u).index(g))
        reqs.append((sid, [x[0] for x in u.values()], seeds_of[b])); meta.append((list(u.values()), idx))
    return reqs, meta

def collect(batch, smp, reps, meta, seeds_of):
    """eval replies → per state result dict, sample values [B, K] (nan = invalid)"""
    K = smp['K']
    V = np.full((len(batch), K), np.nan); V0 = np.full(len(batch), np.nan); res = []
    reps = relabel([s for _, s, _ in batch], reps)
    nerr = 0; bms = wms = 0.0
    for b, r in enumerate(reps):
        if r is None or 'error' in r: res.append(None); continue
        bms += sum(sum(x) for x in r['ms'] if x); wms += r['wall_ms']
        up, idx = meta[b]
        r = dict(r); r['uplans'] = [tuple(x) for x in up]; r['seeds'] = seeds_of[b]
        res.append(r)
        if r['err'][0] is None: V0[b] = r['v'][0]
        for k, u in enumerate(idx):
            if u < 0: continue
            if r['err'][u] is None: V[b, k] = r['v'][u]
            else: nerr += 1
    smp['busy'] = bms / max(1.0, wms * args.threads)   # share of the evaluator's worker time spent in battles
    return res, V, V0, nerr

def advantages(batch, V):
    isb = np.array([bool(s['boss']) for _, s, _ in batch])
    A = np.zeros_like(V)
    for b in range(len(batch)):
        ok = ~np.isnan(V[b])
        if ok.sum() >= 2: A[b, ok] = (V[b, ok] - V[b, ok].mean()) * ok.sum() / (ok.sum() - 1)   # = v − leave-one-out mean
    for kind, m in (('normal', ~isb), ('leader', isb)):
        if not m.any(): continue
        a = A[m][~np.isnan(V[m])]
        if len(a) < 2: continue
        sd = float(a.std())
        old = ST['adv_std'][kind]
        ST['adv_std'][kind] = sd if old is None else args.adv_ema * old + (1 - args.adv_ema) * sd
        A[m] = A[m] / max(ST['adv_std'][kind], 1e-6)
    return np.clip(np.nan_to_num(A), -args.adv_clip, args.adv_clip)

SPLIT = args.leader_frac > 0 or (args.leader_K and args.leader_K != args.K) or (args.leader_seeds and args.leader_seeds != args.seeds)
LK, LS = args.leader_K or args.K, args.leader_seeds or args.seeds
NL = int(round(args.B * args.leader_frac)) if args.leader_frac > 0 else 0

def take():
    """the next batch as groups [{batch, K, S}]: one mixed group (the loop before 2026-12-05), or with --leader-frac /
    --leader-K / --leader-seeds a normal and a leader group (round(f · B) leader states when queued)"""
    if not SPLIT:
        b = QUEUE[:args.B]; del QUEUE[:args.B]; return [dict(batch=b, K=args.K, S=args.seeds)]
    lead = [q for q in QUEUE if q[1]['boss']]; norm = [q for q in QUEUE if not q[1]['boss']]
    nl = min(NL, len(lead)) if NL else sum(1 for q in QUEUE[:args.B] if q[1]['boss'])
    nn = min(args.B - nl, len(norm))
    if nl + nn < args.B: nl = min(len(lead), args.B - nn)
    L, N = lead[:nl], norm[:nn]
    chosen = set(id(q) for q in L + N); QUEUE[:] = [q for q in QUEUE if id(q) not in chosen]
    return [g for g in (dict(batch=N, K=args.K, S=args.seeds), dict(batch=L, K=LK, S=LS)) if g['batch']]

def bc_weights(gr):
    """--bc-coef: weight c on each state's best sample by real battles (when it beats the start), [B, K]; None when off"""
    if args.bc_coef <= 0: return None
    V, V0 = gr['V'], gr['V0']
    W = np.zeros_like(V)
    for b, (_, s, _) in enumerate(gr['batch']):
        if args.bc_kind == 'leader' and not s['boss']: continue
        if not (~np.isnan(V[b])).any(): continue
        k = int(np.nanargmax(V[b]))
        if np.isnan(V0[b]) or V[b, k] > V0[b] + 1e-9: W[b, k] = args.bc_coef
    return W

def update(groups):
    """one step over the batch's groups: each group's replay is a mean over its sequences, weighted by its share of the
    batch's states (one group: the loop before 2026-12-05)"""
    tot = sum(len(g['batch']) for g in groups)
    ent_step = sum(g['smp']['ent_step'] * len(g['batch']) for g in groups) / tot
    ent_coef = args.ent_coef if ent_step < args.ent_floor else 0.0
    out = {}
    for ep in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        outs = []
        for g in groups:
            smp = g['smp']; Bt = smp['Bt']
            adv = torch.as_tensor(g['A'].reshape(-1), dtype=torch.float32, device=dev)
            bc = None if g.get('bc') is None else torch.as_tensor(g['bc'].reshape(-1), dtype=torch.float32, device=dev)
            outs.append(PL.replay(model, ref, Bt, tables(), smp['ai'], smp['atd'], smp['lps'], adv, beta=ST['beta'], ent_coef=ent_coef, clip=args.clip, rows=args.rows,
                                  n_seq=Bt.B * tot / len(g['batch']), amp=amp, bc=bc))
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.gclip))
        opt.step()
        rows = sum(o['n_rows'] for o in outs)
        out = {k: sum(o[k] for o in outs) for k in ('pg', 'kl', 'ent', 'bc')}
        out.update(ratio_dev=sum(o['ratio_dev'] * o['n_rows'] for o in outs) / max(1, rows), clipfrac=sum(o['clipfrac'] * o['n_rows'] for o in outs) / max(1, rows), n_rows=rows)
        out['gnorm'] = gn
    out['ent_step'] = ent_step
    if args.kl_target > 0:
        if out['kl'] > 1.5 * args.kl_target: ST['beta'] = min(10.0, ST['beta'] * 1.5)
        elif out['kl'] < args.kl_target / 1.5: ST['beta'] = max(1e-4, ST['beta'] / 1.5)
    out['ent_coef'] = ent_coef
    return out

def held_out(it):
    """greedy generator vs built-in on the held-out states and seeds (paired)"""
    t0 = time.time()
    batch = [(i, s, f) for i, s, f in zip(HOLD['ids'], HOLD['states'], HOLD['feats'])]
    plans = []
    for a in range(0, len(batch), 128):
        plans += [p[0] for p in sample(batch[a:a + 128], 'greedy', K=1)['plans']]
    fut = on_srv(_eval, [(i, [p or s['start']], hold_seeds) for (i, s, _), p in zip(batch, plans)])
    reps = fut.result()
    if reps is None or any('error' in r for r in reps) or len(reps) != len(HOLD['base']): log('held-out: evaluator restarted, skipped'); return None
    reps = relabel([s for _, s, _ in batch], reps)
    hb = np.array([bool(s['boss']) for _, s, _ in batch])
    v = np.array([r['v'][0] if ('error' not in r and r['err'][0] is None) else np.nan for r in reps], np.float64)
    nerr = int(np.isnan(v).sum()); v = np.where(np.isnan(v), HOLD['base'], v)   # an illegal plan counts as the built-in
    d = v - HOLD['base']
    out = dict(it=it, time=time.strftime('%H:%M:%S'), obj=OBJ, err=nerr, changed=float(np.mean([p is not None and C.plan_sig(p) != C.plan_sig(s['start']) for p, (_, s, _) in zip(plans, batch)])))
    score = 0.0
    for kind, m in (('normal', ~hb), ('leader', hb)):
        if not m.any(): continue
        dd = d[m]; out[kind] = dict(n=int(m.sum()), d=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd))), better=float(np.mean(dd > 1e-9)), worse=float(np.mean(dd < -1e-9)))
        score += float((dd / HOLD['scale'][kind]).sum())
    out['score'] = score / len(d)
    log(f'held-out it {it}: ' + '; '.join(f'{k} Δv {out[k]["d"]:+.4f} ± {out[k]["se"]:.4f} (better {100*out[k]["better"]:.0f}% worse {100*out[k]["worse"]:.0f}%, n {out[k]["n"]})'
                                         for k in ('normal', 'leader') if k in out) + f'; changed {100*out["changed"]:.0f}%, illegal {nerr}; score {out["score"]:+.4f}; {time.time()-t0:.0f} s')
    with open(f'{args.out}/hold.jsonl', 'a') as fh: fh.write(json.dumps(out) + '\n')
    return out

def guard():
    if rss_gb() > args.max_rss_gb or avail_gb() < args.min_avail_gb: raise Stop(f'memory guard: rss {rss_gb():.1f} GB, available {avail_gb():.1f} GB')
    if os.path.exists(f'{args.out}/STOP'): raise Stop('STOP file')
    if (time.time() - T0) / 3600 > args.max_hours: raise Stop(f'time limit {args.max_hours} h')
    if args.max_its and ST['it'] >= args.max_its: raise Stop(f'{args.max_its} iterations')

# ---- main loop ----
hist_f = open(f'{args.out}/hist.jsonl', 'a')
if ST['it'] == 0 and not ST['hold_hist']:
    h = held_out(0)
    if h: ST['hold_hist'].append(h); ST['best_hold'] = h['score']; save(f'{args.out}/best.pt', {'hold': h})
prev = None      # (batch, smp, fut, meta, seeds_of, t_sent)
agg = {}; t_last = time.time(); n_last = 0; b_last = 0; info = {}; info_fut = None
try:
    while True:
        guard()
        t0 = time.time()
        supply(args.B, NL)
        groups = take()
        reqs = []
        for gr in groups:
            gr['smp'] = sample(gr['batch'], K=gr['K'])
            gr['seeds'] = [[int(x) for x in rng.randint(1, 2 ** 31 - 1, gr['S'])] for _ in gr['batch']]
            rq, gr['meta'] = requests(gr['batch'], gr['smp']['plans'], gr['smp']['lp'], gr['seeds'])
            gr['n'] = len(rq); reqs += rq
        t_s = time.time() - t0
        fut = on_srv(_eval, reqs)
        cur = (groups, fut, time.time())
        for job in ([prev] if args.overlap and prev else []) + ([] if args.overlap else [cur]):
            jgroups, jfut, jt = job
            reps = jfut.result()
            t_e = time.time() - jt
            on_srv(_drop, [i for gr in jgroups for i, _, _ in gr['batch']])
            if reps is None: log(f'it {ST["it"]}: batch lost (evaluator restart)'); continue
            k0 = 0; nerr = 0
            for gr in jgroups:
                gr['res'], gr['V'], gr['V0'], ne = collect(gr['batch'], gr['smp'], reps[k0:k0 + gr['n']], gr['meta'], gr['seeds']); k0 += gr['n']; nerr += ne
            if all(r is None for gr in jgroups for r in gr['res']): log(f'it {ST["it"]}: batch lost (its states died with the evaluator)'); continue
            for gr in jgroups: gr['A'] = advantages(gr['batch'], gr['V']); gr['bc'] = bc_weights(gr)
            t1 = time.time()
            u = update(jgroups)
            t_u = time.time() - t1
            for gr in jgroups: write_records(gr['batch'], gr['res'], ST['it'])
            ST['it'] += 1; it = ST['it']
            nb = sum(len(r['seeds']) * sum(1 for e in r['err'] if e is None) for gr in jgroups for r in gr['res'] if r)
            nst = sum(len(gr['batch']) for gr in jgroups)
            ST['states'] += nst; ST['battles'] += nb
            busy = float(np.nanmean([gr['smp'].get('busy', np.nan) for gr in jgroups]))
            rec = dict(it=it, time=time.strftime('%H:%M:%S'), states=nst, battles=nb, illegal=nerr, invalid=int(sum(np.isnan(gr['V']).sum() for gr in jgroups)), beta=ST['beta'], **u,
                       t_sample=t_s, t_eval=t_e, t_update=t_u, busy=busy, adv_std=dict(ST['adv_std']), groups=[dict(n=len(gr['batch']), K=gr['K'], S=gr['S']) for gr in jgroups])
            for kind in ('normal', 'leader'):
                dd, best, uq, n = [], [], [], 0
                for gr in jgroups:
                    m = np.array([bool(s['boss']) == (kind == 'leader') for _, s, _ in gr['batch']])
                    if not m.any(): continue
                    n += int(m.sum())
                    ok = ~np.isnan(gr['V0'][m])
                    d = gr['V'][m][ok] - gr['V0'][m][ok][:, None]
                    if len(d) and not np.isnan(d).all(): dd.append(d[~np.isnan(d)]); best += list(np.nanmax(d, 1)[~np.isnan(np.nanmax(d, 1))])
                    uq += [len(meta_[0]) - 1 for meta_, mm in zip(gr['meta'], m) if mm]
                if not dd: continue
                rec[kind] = dict(n=n, smean=float(np.mean(np.concatenate(dd))), sbest=float(np.mean(best)), uniq=float(np.mean(uq)))
            hist_f.write(json.dumps(rec) + '\n'); hist_f.flush()
            for k, v in (('kl', u['kl']), ('ent', u['ent_step']), ('pg', u['pg']), ('busy', busy)): agg.setdefault(k, []).append(v)
            for kind in ('normal', 'leader'):
                if kind in rec: agg.setdefault(kind, []).append(rec[kind]['smean']); agg.setdefault(kind + '_best', []).append(rec[kind]['sbest'])
            if info_fut is not None and info_fut.done(): info = info_fut.result() or {}; info_fut = None
            if it % 10 == 0:
                if info_fut is None: info_fut = on_srv(_info)                 # read next time (never waits on the battles)
                if args.max_eval_mb and (info.get('rss_mb') or 0) > args.max_eval_mb:
                    log(f'evaluator RSS {info["rss_mb"]} MB > {args.max_eval_mb}: restart'); on_srv(_restart, 'evaluator RSS'); info = {}
                dt = time.time() - t_last; ns = ST['states'] - n_last; nbt = ST['battles'] - b_last
                log(f'it {it}: sample − built-in: normal {np.mean(agg.get("normal", [np.nan])):+.3f} (best of K {np.mean(agg.get("normal_best", [np.nan])):+.3f}), '
                    f'leader {np.mean(agg.get("leader", [np.nan])):+.4f} (best {np.mean(agg.get("leader_best", [np.nan])):+.4f}) | ent/step {np.mean(agg["ent"]):.3f} KL {np.mean(agg["kl"]):.3f} '
                    f'β {ST["beta"]:.3g} pg {np.mean(agg["pg"]):+.4f} gnorm {u["gnorm"]:.2f} clipfrac {u["clipfrac"]:.3f} | {ns/dt:.1f} states/s, {nbt/dt:.0f} battles/s '
                    f'(sample {t_s:.1f}s eval {t_e:.1f}s update {t_u:.1f}s, workers busy {100*np.nanmean(agg["busy"]):.0f}%) | illegal {nerr} | pool {info.get("pool")} rss {rss_gb():.1f} GB, evaluator {info.get("rss_mb")} MB, '
                    f'avail {avail_gb():.1f} GB' + (f', GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB' if dev.type == 'cuda' else ''))
                agg = {}; t_last = time.time(); n_last = ST['states']; b_last = ST['battles']
            if it % args.hold_every == 0:
                h = held_out(it)
                if h:
                    ST['hold_hist'].append(h)
                    if h['score'] > ST['best_hold']: ST['best_hold'] = h['score']; save(f'{args.out}/best.pt', {'hold': h}); log(f'best.pt <- it {it}')
            if it % args.save_every == 0: save(f'{args.out}/cur.pt')
            if it % args.keep_every == 0: save(f'{args.out}/it_{it:06d}.pt')
        if args.overlap: prev = cur
except Stop as e:
    log(f'stopped: {e}')
except KeyboardInterrupt:
    log('interrupted')
finally:
    try: save(f'{args.out}/cur.pt')
    except Exception as e: log(f'save failed: {e}')
    if rec_f: rec_f.close()
    hist_f.close()
    try: srv.shutdown(wait=False, cancel_futures=True)
    except Exception: pass
    ev.close()
    log(f'done: {ST["it"]} iterations, {ST["states"]} states, {ST["battles"]} battles, {ST["restarts"]} evaluator restarts')
