"""PPO for the attention net (DESIGN.md step 6): rl/ppo_full.py's loop with AttnNet on the SH_TOK tokens.

  python ppo_attn.py [--mode single_20|multi_abyss] <init .pt (train.py best.pt / a state.pt)> <run dir> [iters=150] [games=3000] [jobs=44]
  python ppo_attn.py --mode multi_abyss --coop-nets <init .pt> <run dir> [iters] [games] [jobs]   (one net per strategy, below)

--mode (or ECON_MODE=mode_<…>; default: the environment's, else single_20) picks the game mode the rollouts play. multi_abyss = 联合模拟
终极模拟 (engine/src/coop.rs): four seats played by the net, each seat's steps a trajectory of its own with its own reward (real_reward.py: 30 × its Hidden Core damage share), so a
rollout of GAMES matches holds 4 × GAMES trajectories; the co-op settings (SH_BOSSRULES, the 终极模拟 enemy buffs) come from env.sh
when it is sourced with the mode set (export ECON_MODE=mode_multi_abyss; source env.sh), or are filled in here.

--coop-nets (with --mode multi_abyss; 2026-12-16): one net per strategy, the four trained at once. Each band (复奏 band_bonus,
小贾斯汀 band_fund, 阿米娅 band_amiya, 华法琳 band_takecare) has its own net, optimizer, frozen reference (KL) and value-head rescale, all
starting from <init> with the 联合模拟 teammate pathway added at zero (model.py team=True: the seat sees its teammates' operators,
bonds / layers, LP, shop level, band, deploy count as of the last round start / end snapshot). Each iteration exports the four
(<run>/<band>/cur), plays GAMES co-op matches with ECON_COOP_NETS pointing each seat at its band's net (the seats take the four
bands), and updates every band's net by PPO on the trajectories of its own seats only (advantages normalised per band). The
reward of a seat is real_reward.py's co-op reward: ECON_COOP_RW_SCALE (30) × its own share of the Hidden Core pool's HP
(real.coop.hcDmg). Saved per band: <run>/<band>/state.pt, cur (+ .json), net_NNN.pt at the evaluations, log.txt (one line per
iteration); <run>/log.txt gets the match line and every band's line. ECON_CMD_CAND=1: 小贾斯汀's net gets the command
candidate's type row 13 as a copy of REFRESH (rl/widen_cmd.py's rule) at a fresh start — only that band ever sees the candidate.
Not with ECON_OVERLAP, data parallel, ECON_VPROBE, ECON_REF_CACHE, ECON_KEEP, ECON_INFER, ECON_COMPILE*.

Each iteration: export the net (export.py format) → sh_env plays GAMES sampled games with it and SH_TOK=1 → GAE (γ = 1,
λ 0.95; rewards full_net.game_rewards: real_reward terminal, optional γΦ′−Φ shaping) → EPOCHS passes of clipped PPO over
minibatches of steps (entropy ECON_ENT, KL to the initial net ECON_KLC computed per minibatch, value MSE). The imitation net's
value head predicts the standardised reward (train.py R_mu / R_sd); it is rescaled once at the start to PPO's units
(REW × reward, full_net.REW) — pass R_mu / R_sd by env (ECON_ATTN_RMU / ECON_ATTN_RSD) or a result.json next to the init.
Env as ppo_full.py (ECON_SH_ENV, ECON_LR, ECON_ENT, ECON_KLC, ECON_VWARM, ECON_EVAL_GAMES, ECON_EVAL_GREEDY, ECON_EVAL_HOOK)
plus ECON_UPD_FRAC (share of a rollout's steps used per update epoch, default 1; < 1 for CPU-only updates), ECON_MB (512).

Speed options (2026-12-05; all off by default = the original loop):
  ECON_GPU_ROLL=1  the whole rollout goes to device memory once and the minibatches are gathered there (the same batches as the
                   CPU gather; a 3000-game rollout is ~8.7 GiB);
  ECON_BF16=1      forward / backward under bf16 autocast (weights, optimizer, log-softmax and losses stay fp32);
  ECON_OVERLAP=1   the next rollout starts before this update, with the pre-update net (one update stale: PPO's ratio uses the
                   rollout's own behaviour logp), so an iteration takes ~max(rollout, update); rollouts alternate between
                   roll0 / roll1 and cur0 / cur1; at an evaluation the pending rollout finishes first, so only one sh_env runs
                   at a time (memory) and the evaluation has the CPU to itself.
  ECON_EVAL_EVERY  iterations between evaluations (default 10).
  ECON_REF_CACHE=1 the reference net's log-softmax over all candidates once per rollout, in big no-grad batches, instead of a
                   second forward per minibatch (the reference does not change during an update).
  ECON_BUCKET=1    pad each minibatch's token / candidate counts up to multiples of 16 / 32 (masked: the same losses), so few
                   distinct shapes occur (CUDA graphs);
  ECON_COMPILE=<mode>  torch.compile the net (dynamic shapes): 'default' or 'reduce-overhead' (CUDA graphs; with ECON_BUCKET=1).
                   Needs a Python with its headers (a uv-managed one, not Ubuntu's system python3.12).
  ECON_ENV_CPUS=<list>  run sh_env under taskset -c <list> (e.g. every core but the one the update process is pinned to).
  ECON_COMPILE_LOSS=1  torch.compile the whole minibatch loss (forward, log-softmax, PPO / value / entropy / KL terms and their
                   backward) in ECON_COMPILE's mode, in place of compiling the net alone: the loss's ~40 small kernels fuse.
  ECON_FUSED_ADAM=1  Adam's fused CUDA kernel (one launch per step instead of the multi-tensor loop); a state saved without it
                   loads (its step counters move to the device).
  ECON_BENCH=<rollout dir>  no training: the update's minibatches on that saved rollout (roll0 / roll1 of a run), timed after
                   a warm-up (ECON_BENCH_N minibatches, default 200; ECON_PROF=1 adds a torch.profiler table); writes nothing.
  Data parallel (12-07): run under torchrun (ppo.sh DP=<n>: python -m torch.distributed.run --standalone --nproc_per_node n): every
                   rank holds the net and its own copy of the rollout and takes 1/n of each minibatch; the gradients are averaged
                   (one all-reduce of a flat buffer per step), so the minibatch stays MB and the update ~n× faster (it is GPU-bound:
                   time ∝ samples). Rank 0 alone plays the rollouts, evaluates, logs and saves; it tells the others each iteration's
                   rollout and sends them its weights then (they stay in step anyway: the same averaged gradients).
  ECON_ROLL_RM=1   a rollout's array files are deleted once every rank has it in memory (games.json stays): ~36 GB per
                   10k-game rollout no longer sits on the disk between iterations.
  <run>/stop       if this file exists at the end of an iteration (after state.pt is saved), it is removed and the run ends
                   there (exit 0; the pending rollout is dropped): a clean point to change resources and resume.
  SH_MAP_FEAT=1    (12-15, read by sh_env) the map inputs (DESIGN.md): a state.pt from before loads with zero rows for the new
                   embedding sections (emb and its Adam moments padded); zero the new fproj columns 55–63 at the resume with an
                   ECON_ZERO_IN part '…;fproj:55,56,57,58,59,60,61,62,63@<resume iteration>' (see ECON_ZERO_IN below).
  ECON_INFER=1     the rollouts' forward on the GPU (E3, 12-06): infer_server.py runs beside the trainer (<run>/infer.sock, log
                   <run>/infer.log; restarted if it died) and sh_env sends it its decisions in batches (stronghold-rs ECON_INFER_SOCK),
                   so the CPUs only play the games. ECON_INFER_GPU = the server's physical GPU (default: the trainer's);
                   ECON_INFER_JOBS = rollout threads then (default JOBS; more than the CPUs, since a thread waits on the GPU);
                   ECON_INFER_EVAL=1 the evaluations too (default: they keep the CPU forward, comparable with earlier runs).
Data for the offline critic study (critic_study.py, B/E):
  ECON_KEEP=k      k random steps per game of every rollout → ECON_KEEP_DIR (default <run>/keep)/kNNNN.npz: their tokens
                   (ti, tf, tn), round, the behaviour net's value, phi (the probe with SH_PROBE=1 and ECON_PHI=0) and the
                   return to go (γ = 1); kNNNN.games.jsonl: each game's seed and outcome. Needs ECON_GPU_ROLL=1.
Value input (step T3, from B/E 2026-12-05: the probe is the one input that helps, best as a per-round linear term):
  ECON_VPROBE=1    value = the net's value + a[round]·phi + c[round]·[phi > 0] (phi = the probe: SH_PROBE=1, ECON_PHI=0). The
                   term lives outside the exported net (sh_env's value.f32 stays the net's own); it is added to the rollout's
                   values before GAE and to the value in the loss. a, c start from a per-round least-squares fit of
                   (Monte-Carlo return − value) on the first rollout, then learn with their own Adam (ECON_VPROBE_LR, 1e-4);
                   saved in state.pt. Every iteration's line gets ev (explained variance of the Monte-Carlo returns by the values used).
"""
import json, os, signal, subprocess, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'rl'))
from infer_transport import endpoint  # noqa: E402
from model import AttnNet, pad_emb, pad_adam, pad_team, TM_N, TM_UNITS, TM_UI, TM_F  # noqa: E402
from tokens import Run  # noqa: E402
from full_net import game_rewards, game_R, comp, GAMMA, REW, REAL_RW, FULL, PHI_W  # noqa: E402
import full_net  # noqa: E402

# --mode: the game mode of the rollouts (sh_env reads ECON_MODE)
if '--mode' in sys.argv:
    _i = sys.argv.index('--mode'); _m = sys.argv[_i + 1]; del sys.argv[_i:_i + 2]
    os.environ['ECON_MODE'] = _m if _m.startswith('mode_') else f'mode_{_m}'
# --coop-nets: one net per strategy in the co-op mode (below)
COOP_NETS = '--coop-nets' in sys.argv
if COOP_NETS: sys.argv.remove('--coop-nets')
COOP_BANDS = ['band_bonus', 'band_fund', 'band_amiya', 'band_takecare']
MODE = os.environ.get('ECON_MODE') or 'mode_single_20'
if MODE not in ('mode_single_20', 'mode_multi_abyss'): sys.exit(f'ppo_attn: mode {MODE} is not ported (single_20, multi_abyss)')
if COOP_NETS and not MODE.startswith('mode_multi_'): sys.exit('ppo_attn: --coop-nets needs the co-op mode (--mode multi_abyss)')
if MODE.startswith('mode_multi_'):
    _root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
    os.environ.setdefault('SH_BOSSRULES', os.path.join(_root, 'data', f'bossrules_{MODE}.json'))
    _b = os.environ.get('SH_ENEMY_BUFFS', '')
    if _b.endswith('enemy_buffs_single20.json'): os.environ['SH_ENEMY_BUFFS'] = _b.replace('enemy_buffs_single20.json', f"enemy_buffs_{MODE[len('mode_'):]}.json")
    if os.environ.get('ECON_REAL') != '1': sys.exit('ppo_attn: the co-op mode needs ECON_REAL=1 (source env.sh)')
init, runp = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 150; GAMES = int(sys.argv[4]) if len(sys.argv) > 4 else 3000; JOBS = sys.argv[5] if len(sys.argv) > 5 else '44'
LAM, CLIP, VF = 0.95, 0.2, 0.5
ENT = float(os.environ.get('ECON_ENT', 0.001)); KLC = float(os.environ.get('ECON_KLC', 0.002)); VWARM = int(os.environ.get('ECON_VWARM', 0))
LR = float(os.environ.get('ECON_LR', 3e-5)); EPOCHS = int(os.environ.get('ECON_EPOCHS', 3)); MB = int(os.environ.get('ECON_MB', 512))
UPD_FRAC = float(os.environ.get('ECON_UPD_FRAC', 1.0))
SH_ENV = os.environ['ECON_SH_ENV']
EVAL_GAMES = int(os.environ.get('ECON_EVAL_GAMES', 1000)); EVAL_GREEDY = os.environ.get('ECON_EVAL_GREEDY', '1') == '1'
EVAL_EVERY = int(os.environ.get('ECON_EVAL_EVERY', 10))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
WORLD, RANK = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0)); MAIN = RANK == 0
if WORLD > 1:   # torchrun: one process per training GPU
    import datetime, builtins
    import torch.distributed as dist
    dev = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))); torch.cuda.set_device(dev)
    dist.init_process_group('nccl', timeout=datetime.timedelta(hours=6), device_id=dev)
    if not MAIN: builtins.print = lambda *a, **k: None   # rank 0 reports
GPU_ROLL = os.environ.get('ECON_GPU_ROLL', '0') == '1' and dev.type == 'cuda'
BF16 = os.environ.get('ECON_BF16', '0') == '1' and dev.type == 'cuda'
OVERLAP = os.environ.get('ECON_OVERLAP', '0') == '1'
REF_CACHE = os.environ.get('ECON_REF_CACHE', '0') == '1'
BUCKET = os.environ.get('ECON_BUCKET', '0') == '1'; COMPILE = os.environ.get('ECON_COMPILE', '')
ENV_CPUS = os.environ.get('ECON_ENV_CPUS', '')
VPROBE = os.environ.get('ECON_VPROBE', '0') == '1'; VPROBE_LR = float(os.environ.get('ECON_VPROBE_LR', 1e-4))
COMPILE_LOSS = os.environ.get('ECON_COMPILE_LOSS', '0') == '1'; FUSED_ADAM = os.environ.get('ECON_FUSED_ADAM', '0') == '1' and dev.type == 'cuda'
BENCH = os.environ.get('ECON_BENCH', ''); BENCH_N = int(os.environ.get('ECON_BENCH_N', 200)); BENCH_WARM = int(os.environ.get('ECON_BENCH_WARM', 60)); PROF = os.environ.get('ECON_PROF', '0') == '1'
INFER = os.environ.get('ECON_INFER', '0') == '1'; INFER_GPU = os.environ.get('ECON_INFER_GPU', '')
INFER_JOBS = os.environ.get('ECON_INFER_JOBS') or JOBS; INFER_EVAL = os.environ.get('ECON_INFER_EVAL', '0') == '1'
ROLL_RM = os.environ.get('ECON_ROLL_RM', '0') == '1'
# ECON_ROLL_TMP=<dir> (or 1 = /dev/shm/ppo_<run name>, RAM-backed tmpfs): every per-iteration file — the rollouts (roll*), the evaluation
# (eval) and the exported current nets (cur) — lives there instead of the run dir, so the SSD sees only the logs and the checkpoints;
# with ECON_ROLL_RM=1 the rollout's arrays leave the tmpfs as soon as they are loaded. ECON_SAVE_EVERY=<n> (default 1): state.pt
# every n iterations (and at a stop / the last iteration)
_rt = os.environ.get('ECON_ROLL_TMP', '')
ROLL_BASE = (f"/dev/shm/ppo_{os.path.basename(os.path.normpath(runp))}" if _rt == '1' else _rt) or runp
os.makedirs(ROLL_BASE, exist_ok=True)
SAVE_EVERY = max(1, int(os.environ.get('ECON_SAVE_EVERY', 1)))
def tmpd(name): return os.path.join(ROLL_BASE, name)
KEEP = int(os.environ.get('ECON_KEEP', 0)); KEEP_DIR = os.environ.get('ECON_KEEP_DIR') or os.path.join(os.path.abspath(sys.argv[2]), 'keep')
os.makedirs(runp, exist_ok=True)
log = open(os.path.join(runp, 'log.txt') if MAIN else os.devnull, 'a', encoding='utf-8'); netp = tmpd('cur')
PROG, _prog = os.path.join(runp, 'progress.json'), {'t_last': 0.0}


def prog(force=True, **kw):
    """<run>/progress.json for a live dashboard: the iteration, its phase (wait / load / prep / ppo / evalwait / eval /
    save) and when they began, the update's pass and minibatch count; rank 0 only, at most once a second unless force"""
    if not MAIN: return
    now = time.time()
    if not force and now - _prog['t_last'] < 1.0: return
    _prog.update(kw); _prog['t_last'] = now
    try:
        with open(PROG + '.tmp', 'w') as f: json.dump({k: v for k, v in _prog.items() if k != 't_last'} | {'t': now}, f)
        os.replace(PROG + '.tmp', PROG)
    except OSError: pass


def export(m, path):
    """export.py's format: weights f32 LE in state-dict order + spec"""
    tensors, buf = [], []
    for k, v in m.state_dict().items():
        tensors.append([k, list(v.shape)]); buf.append(v.detach().float().cpu().numpy().ravel())
    np.concatenate(buf).astype('<f4').tofile(path + '.tmp')
    spec = dict(kind='attn', d=m.d, heads=m.xattn.num_heads, layers=len(m.enc.layers), ffn=m.enc.layers[0].linear1.out_features, dyn=m.dyn,
                off=m.off.tolist(), chess_off=m.sec_off['chess'], item_off=m.sec_off['item'], tensors=tensors)
    if getattr(m, 'team', False): spec['team'] = dict(n=TM_N, units=TM_UNITS, ui=TM_UI, f=TM_F)
    json.dump(spec, open(path + '.json.tmp', 'w'))
    os.replace(path + '.tmp', path); os.replace(path + '.json.tmp', path + '.json')


def load_init(team=False):
    """the init net (team: with the 联合模拟 teammate pathway, added at zero when the init has none)"""
    s = torch.load(init, map_location='cpu', weights_only=False)
    sd = s['net'] if 'net' in s else s.get('model', s)
    m = AttnNet(dyn=sd['ldyn.weight'].shape[1], team=team); m.load_state_dict(pad_team(pad_emb(dict(sd), m), m))
    if 'net' not in s:   # an imitation checkpoint: value head standardised → PPO units (REW × reward)
        rj = os.path.join(os.path.dirname(init), 'result.json')
        mu = float(os.environ.get('ECON_ATTN_RMU') or json.load(open(rj))['R_mu']); sd_ = float(os.environ.get('ECON_ATTN_RSD') or json.load(open(rj))['R_sd'])
        with torch.no_grad():
            last = m.vhead[2]; last.weight.mul_(REW * sd_); last.bias.mul_(sd_).add_(mu).mul_(REW)
        print(f'value head rescaled: R mu {mu:.3f} sd {sd_:.3f} × REW {REW}', flush=True)
    return m


net = load_init().to(dev); ref = load_init().to(dev)
for p in ref.parameters(): p.requires_grad_(False)
ref.eval()
opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5, **({'fused': True} if FUSED_ADAM else {})); start = 0


def fused_fix(o):
    """ECON_FUSED_ADAM after load_state_dict: the loaded groups say how the saved run stepped; fused wants its step counters on the
    device"""
    if not FUSED_ADAM: return
    for g in o.param_groups: g['fused'] = True; g['foreach'] = False
    for st in o.state.values():
        if 'step' in st: st['step'] = st['step'].to(device=dev, dtype=torch.float32)


class VProbe(torch.nn.Module):
    """ECON_VPROBE: the per-round probe term of the value (a[round]·phi + c[round]·[phi > 0])"""
    def __init__(self, nr=24):
        super().__init__(); self.a = torch.nn.Parameter(torch.zeros(nr)); self.c = torch.nn.Parameter(torch.zeros(nr)); self.fitted = False

    def forward(self, rd, phi):
        r = rd.long().clamp(0, self.a.numel() - 1); return self.a[r] * phi + self.c[r] * (phi > 0).to(phi.dtype)

    def fit(self, rd, phi, y):
        """least squares of y on [phi, phi > 0] per round (numpy; rounds with < 50 steps keep 0)"""
        with torch.no_grad():
            for r in np.unique(rd):
                k = rd == r
                if k.sum() < 50 or r >= self.a.numel(): continue
                X = np.stack([phi[k], (phi[k] > 0).astype(np.float64)], 1)
                w, *_ = np.linalg.lstsq(X, y[k], rcond=None); self.a[int(r)] = float(w[0]); self.c[int(r)] = float(w[1])
        self.fitted = True


vprobe = VProbe().to(dev) if VPROBE else None
vopt = torch.optim.Adam(vprobe.parameters(), lr=VPROBE_LR) if VPROBE else None
sp = os.path.join(runp, 'state.pt')
if os.path.exists(sp):
    s = torch.load(sp, map_location=dev, weights_only=False)
    # a run saved before the last sections ('hcboss' 12-06, 'stage' 12-15): its emb table and Adam moments get the zero rows too
    ne = net.emb.weight.shape[0]; ie = [i for i, p in enumerate(net.parameters()) if p is net.emb.weight][0]
    if s['net']['emb.weight'].shape[0] < ne:
        print(f"state.pt: emb {s['net']['emb.weight'].shape[0]} rows → {ne} (zero rows for the new sections; Adam moments likewise)", flush=True)
        s['net'] = pad_emb(dict(s['net']), net); pad_adam(s['opt'], ie, ne)
    net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); fused_fix(opt); start = s['iter'] + 1
    if VPROBE and 'vprobe' in s: vprobe.load_state_dict(s['vprobe']); vopt.load_state_dict(s['vopt']); vprobe.fitted = True

# ECON_ZERO_IN=<module>:<col>,…;… (2026-12-12, the new inputs ECON_OFFER_FEAT / ECON_MERGE_FEAT, spec as attn/zero_inputs.py, e.g.
# "fproj:30,31,54,135"): zero the input weights of columns the nets never saw non-zero, so switching the inputs on leaves both
# policies as they were. The frozen reference net every launch; the trained net only when the run starts at ECON_ZERO_AT (the
# iteration the inputs come in — a later resume keeps what it has learned since).
# A part may carry its own iteration, <module>:<col>,…@<iteration> (2026-12-15, SH_MAP_FEAT's unit columns fproj:55–63 coming in
# later than the 12-12 inputs): that part is zeroed in the net when the run starts at that iteration, the parts without one at
# ECON_ZERO_AT; e.g. T5 "fproj:30,31,54,135;fproj:55,56,57,58,59,60,61,62,63@1330" with ECON_ZERO_AT=1022 zeroes only 55–63 in
# the net at a resume from iteration 1330 (all of them in the reference, every launch). SH_MAP_FEAT's int columns need no
# zeroing: their embedding sections ('stage', 'tilecnt') start as the zero rows pad_emb appends.
ZERO_IN = os.environ.get('ECON_ZERO_IN', ''); ZERO_AT = int(os.environ.get('ECON_ZERO_AT', '-1'))
def zero_parts():
    """ECON_ZERO_IN → [(module, columns, iteration the net is zeroed at)]"""
    out = []
    for part in filter(None, (p.strip() for p in ZERO_IN.split(';'))):
        spec, at = part.split('@') if '@' in part else (part, ZERO_AT)
        name, cols = spec.split(':'); out.append((name, [int(c) for c in cols.split(',')], int(at)))
    return out
def zero_in(m, at=None):
    """zero the parts' columns in m (at: only the parts whose iteration is at); → the parts zeroed"""
    done = []
    with torch.no_grad():
        for name, cols, it in zero_parts():
            if at is not None and it != at: continue
            w = getattr(m, name).weight
            for c in cols: w[:, c] = 0
            done.append(f"{name}:{','.join(map(str, cols))}")
    return done
if ZERO_IN:
    zero_in(ref); zn = zero_in(net, at=start)
    print(f"ECON_ZERO_IN {ZERO_IN}: zeroed in the reference; in the net at iteration {start}: {';'.join(zn) or 'none'} (ECON_ZERO_AT {ZERO_AT})", flush=True)


if WORLD > 1:   # every rank's gradients live in one flat buffer (backward accumulates into it; one all-reduce per step)
    dp_params = list(net.parameters()) + (list(vprobe.parameters()) if VPROBE else [])
    gbuf = torch.zeros(sum(q.numel() for q in dp_params), device=dev); _o = 0
    for q in dp_params: q.grad = gbuf[_o:_o + q.numel()].view_as(q); _o += q.numel()
    pbuf = torch.zeros_like(gbuf)


def dp_cmd(x=(0, 0)):
    """rank 0 → the others: (iteration, rollout dir: 0 / 1 = roll0 / roll1, 2 = roll), or iteration −1 = stop"""
    t = torch.tensor(list(x), dtype=torch.long, device=dev); dist.broadcast(t, 0); return t.tolist()


def dp_weights():
    """rank 0's net (and probe term) to every rank, in place (compiled graphs keep their tensors)"""
    with torch.no_grad():
        _o = 0
        for q in dp_params: pbuf[_o:_o + q.numel()].copy_(q.reshape(-1)); _o += q.numel()
        dist.broadcast(pbuf, 0); _o = 0
        for q in dp_params: q.copy_(pbuf[_o:_o + q.numel()].view_as(q)); _o += q.numel()


def my_part(j, n_all):
    """this rank's share [lo, hi) of the minibatch starting at j (all of it with one rank); ok = every rank has a step"""
    n = min(MB, n_all - j)
    return j + n * RANK // WORLD, j + n * (RANK + 1) // WORLD, n >= WORLD


def real_str(i):
    if 'dead' not in i: return ''
    s = f" dead {i['dead']:.3f} fa {i['faWin']:.3f} hid {i['hidden']:.3f} hc {i['hcClear']:.3f}"
    if i.get('tb') is not None: s += f" tb {i['tb']:.3f}"
    return s


infer_sock, infer_p = os.path.join(runp, 'infer.sock'), None


def infer_up():
    """ECON_INFER: the GPU forward server running ((re)started when it is not); returns its socket"""
    global infer_p
    if infer_p is not None and infer_p.poll() is None: return endpoint(infer_sock)
    if infer_p is not None: print(f'infer_server exited {infer_p.returncode}: restarting', flush=True)
    env = dict(os.environ, **({'CUDA_VISIBLE_DEVICES': INFER_GPU} if INFER_GPU else {}))
    if os.path.exists(infer_sock): os.remove(infer_sock)
    lf = open(os.path.join(runp, 'infer.log'), 'a')
    infer_p = subprocess.Popen([sys.executable, os.path.join(HERE, 'infer_server.py'), infer_sock], stdout=lf, stderr=subprocess.STDOUT, env=env)
    lf.close()
    for _ in range(1200):
        if os.path.exists(infer_sock): return endpoint(infer_sock)
        if infer_p.poll() is not None: raise RuntimeError(f'infer_server exited {infer_p.returncode} (see {runp}/infer.log)')
        time.sleep(0.1)
    raise RuntimeError('infer_server: no socket after 120 s')


def start_collect(out, games, seed0, greedy, net_path, extra=None):
    """sh_env in the background; stdout / stderr go to files beside the run dir (a pipe left unread while the update runs would
    block it); extra: more environment (--coop-nets: ECON_COOP_NETS)"""
    env = dict(os.environ, SH_TOK='1', **(extra or {})); is_eval = os.path.basename(out) == 'eval'; jobs = JOBS
    if is_eval:   # ECON_TRAIN_ONLY=<VAR>,…: training-only curricula (SH_BAN_W …), off for the evals
        for k in os.environ.get('ECON_TRAIN_ONLY', '').split(','):
            if k.strip(): env.pop(k.strip(), None)
    if INFER and (INFER_EVAL or not is_eval): env['ECON_INFER_SOCK'] = infer_up(); jobs = INFER_JOBS
    if ROLL_RM and is_eval: env['SH_TOK'] = '0'; env['SH_LITE'] = '1'   # the evaluation reads games.json only: no token / obs / dyn files
    fo, fe = open(out + '.stdout', 'w'), open(out + '.stderr', 'w')
    p = subprocess.Popen((['taskset', '-c', ENV_CPUS] if ENV_CPUS else []) + [SH_ENV, out, 'policy', str(games), str(seed0), net_path, '1' if greedy else '0', str(jobs)], cwd=FULL,
                         stdout=fo, stderr=fe, env=env)
    fo.close(); fe.close()
    return p, out, time.time()


def finish_collect(h):
    p, out, t = h
    rc = p.wait()
    if rc != 0: raise RuntimeError(open(out + '.stderr').read()[-2000:])
    info = json.loads(open(out + '.stdout').read().strip().splitlines()[-1]); info['_sec'] = time.time() - t
    if REAL_RW:
        import real_reward
        info.update(real_reward.summary(json.load(open(os.path.join(out, 'games.json'), encoding='utf-8'))['games']))
    if ROLL_RM and os.path.basename(out) == 'eval':   # ECON_ROLL_RM: the evaluation's (small) arrays too
        for f in os.listdir(out):
            if f.rsplit('.', 1)[-1] in ('f16', 'i16', 'u16', 'u8', 'i32', 'f32'): os.remove(os.path.join(out, f))
    for f in ('obs.f16',):   # the flat observation is not read here
        q = os.path.join(out, f)
        if os.path.exists(q): os.remove(q)
    return info


def collect(out, games, seed0, greedy, net_path=netp, extra=None):
    return finish_collect(start_collect(out, games, seed0, greedy, net_path, extra))


def dev_file(path, dt, shape, chunk=1 << 28):
    """a raw array file → a device tensor, read ~256 MB at a time with plain reads (a memory map would keep every page it
    touched in the process's resident memory)"""
    out = torch.empty(shape, dtype=torch.from_numpy(np.zeros(1, dt)).dtype, device=dev)
    row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    rows = max(1, chunk // (row * np.dtype(dt).itemsize)); flat = out.view(-1)
    with open(path, 'rb') as f:
        for s in range(0, shape[0], rows):
            n = min(rows, shape[0] - s)
            flat[s * row:(s + n) * row].copy_(torch.from_numpy(np.fromfile(f, dt, n * row)))
    return out


class Roll:
    """one rollout's arrays as torch tensors (CPU, or the device with gpu=True) + offsets, and padded minibatches on the device"""
    def __init__(self, d, gpu=False):
        r = Run(d, obs=False)
        DYN = json.load(open(os.path.join(d, 'games.json')))['DYN']
        self.meta = json.load(open(os.path.join(d, 'games.json')))
        self.N = r.N
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        G = (lambda x: T(x).to(dev)) if gpu else T
        if gpu:   # the large arrays go straight from the files to the device in chunks (host memory stays ~ the small arrays)
            self.ti, self.tf, self.cp = (dev_file(x.filename, x.dtype, x.shape) for x in (r.ti, r.tf, r.cp))
            self.cd = dev_file(os.path.join(d, 'cd.f16'), np.float16, (r.K, DYN))
        else:
            self.ti, self.tf, self.cp = T(np.asarray(r.ti)), T(np.asarray(r.tf)), T(np.asarray(r.cp))
            self.cd = T(np.fromfile(os.path.join(d, 'cd.f16'), np.float16).reshape(r.K, DYN))
        self.ct, self.cA, self.cB, self.cI = G(r.ct), G(r.cA.astype(np.int16)), G(r.cB.astype(np.int16)), G(r.cI.astype(np.int16))
        self.cY = G(np.fromfile(os.path.join(d, 'cY.u8'), np.uint8))
        self.toff, self.koff = G(r.toff), G(r.koff)
        self.tn, self.kc = G(r.tn), G(r.kc)
        self.a = G(r.a.astype(np.int64)); self.logp = G(r.logp); self.value = r.value
        self.phi = np.fromfile(os.path.join(d, 'phi.f32'), np.float32)
        self.kc_np = r.kc; self.tn_np = r.tn; self.round = r.round
        # 联合模拟: the teammate input per step (tok.json "team"), else None
        self.tmu = self.tmf = None
        if r.tmu is not None:
            if gpu: self.tmu, self.tmf = dev_file(r.tmu.filename, np.int16, r.tmu.shape), dev_file(r.tmf.filename, np.float16, r.tmf.shape)
            else: self.tmu, self.tmf = T(np.asarray(r.tmu)), T(np.asarray(r.tmf))
        self.D = self.ti.device

    def batch(self, ix, ix_np=None):
        """ix: step indices (a device tensor or an array); ix_np: the same on the host, so the padded sizes come from the host
        copies (no device → host sync per minibatch: the CPU keeps queueing work while the GPU runs)"""
        i = torch.as_tensor(ix, device=self.D)
        tn, kc = self.tn[i], self.kc[i]
        if ix_np is not None: Tm, Km = int(self.tn_np[ix_np].max()), int(self.kc_np[ix_np].max())
        else: Tm, Km = int(tn.max()), int(kc.max())
        if BUCKET: Tm, Km = -(-Tm // 16) * 16, -(-Km // 32) * 32
        ar_t, ar_k = torch.arange(Tm, device=self.D), torch.arange(Km, device=self.D)
        tm = ar_t[None] < tn[:, None]; km = ar_k[None] < kc[:, None]
        tix = torch.where(tm, self.toff[i][:, None] + ar_t[None], torch.zeros_like(tm, dtype=torch.long))
        kix = torch.where(km, self.koff[i][:, None] + ar_k[None], torch.zeros_like(km, dtype=torch.long))
        b = dict(ti=self.ti[tix] * tm[..., None], tf=self.tf[tix].float(), tmask=tm, ct=self.ct[kix].long(), cA=self.cA[kix].long(),
                 cB=self.cB[kix].long(), cI=self.cI[kix].long(), cY=self.cY[kix].long(), cd=self.cd[kix].float(),
                 cp=torch.where(km[..., None], self.cp[kix].long(), torch.full((len(ix), Km, 2), -1, dtype=torch.long, device=self.D)), cmask=km,
                 _kix=kix)   # the candidates' flat indices (ECON_REF_CACHE); AttnNet reads only its own keys
        if self.tmu is not None: b['tmu'] = self.tmu[i].long(); b['tmf'] = self.tmf[i].float()
        return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def paths(g):
    """the game's paths of steps, (step indices, the match's reward along it, weight), and its trunk length. Without SH_HC_BRANCH
    one path (the game). With it (games.json `br`, stronghold-rs env.rs): the trunk + the game's own hidden core (weight w0) and
    the trunk + each extra branch (its steps follow the game's; its `real` is the whole match's as if that had been the hidden
    core); weights sum to 1"""
    s, n = g['start'], g['n']
    b = g.get('br')
    if not b: return [(np.arange(s, s + n), game_R(g), 1.0)], n
    nT = b['nT']; trunk = np.arange(s, s + nT)
    out = [(np.arange(s, s + n), game_R(g), float(b['w0']))]
    for x in b['x']:
        out.append((np.concatenate([trunk, np.arange(x['start'], x['start'] + x['n'])]), full_net.real_reward.reward(x['real']), float(x['w'])))
    return out, nT


def path_r(phi, Rm):
    """full_net.game_rewards along one path: the shaping γΦ′ − Φ (ECON_PHI) and the match's reward at its last step"""
    sh = PHI_W * comp(phi / PHI_W) * REW if PHI_W > 0 else np.zeros(len(phi), np.float32)
    r = GAMMA * np.append(sh[1:], 0.0) - sh; r[-1] += float(comp(Rm)) * REW
    return r


def tree(R, per_path):
    """per_path(ix, r) → a per-step array along a path; the result over all steps: a branch's own steps from its path, the trunk's
    the weighted sum over the game's paths (GAE and returns are linear in the rewards and values along a path, so this is the
    tree's recursion with the branches' weights)"""
    out = np.zeros(R.N, np.float32)
    for g in R.meta['games']:
        if g['n'] == 0: continue
        ps, nT = paths(g)
        if len(ps) == 1:
            ix, Rm, _ = ps[0]; out[ix] = per_path(ix, path_r(R.phi[ix], Rm)); continue
        acc = np.zeros(nT, np.float64)
        for ix, Rm, w in ps:
            y = per_path(ix, path_r(R.phi[ix], Rm))
            acc += w * y[:nT]; out[ix[nT:]] = y[nT:]
        out[ps[0][0][:nT]] = acc
    return out


def mc_ret_loop(R):
    """mc_ret path by path in Python (the original; ECON_GAE_CHECK compares)"""
    return tree(R, lambda ix, r: np.cumsum(r[::-1])[::-1])


def adv_ret_loop(R, values):
    """adv_ret step by step in Python (the original; ECON_GAE_CHECK compares)"""
    def gae(ix, r):
        v = values[ix]; n = len(ix); a = np.zeros(n, np.float64); last = 0.0
        for t in range(n - 1, -1, -1):
            vn = v[t + 1] if t + 1 < n else 0.0; delta = r[t] + GAMMA * vn - v[t]; last = delta + GAMMA * LAM * last; a[t] = last
        return a
    adv = tree(R, gae)
    return adv, adv + values


def path_table(R):
    """every path of every game (paths()), flat; cached on R. Per position: its step (idx), path (pid), place in the path (pos);
    per path: start, length, comp(match reward) as path_r rounds it, weight, trunk length (−1: the game's only path)"""
    pt = getattr(R, '_pt', None)
    if pt is not None: return pt
    ixs, cR, w, nT = [], [], [], []
    for g in R.meta['games']:
        if g['n'] == 0: continue
        ps, nt = paths(g)
        for ix, Rm, wt in ps:
            ixs.append(ix); cR.append(float(comp(Rm))); w.append(wt); nT.append(nt if len(ps) > 1 else -1)
    plen = np.array([len(x) for x in ixs], np.int64); start = np.cumsum(plen) - plen
    idx = np.concatenate(ixs) if ixs else np.zeros(0, np.int64)
    pid = np.repeat(np.arange(len(plen)), plen); pos = np.arange(len(idx)) - start[pid]
    R._pt = pt = dict(idx=idx, pid=pid, pos=pos, plen=plen, start=start, cR=np.array(cR), w=np.array(w), nT=np.array(nT), nxt=pos + 1 < plen[pid])
    return pt


def path_rewards(R, pt):
    """path_r of every path at once (flat): the shaping γΦ′ − Φ and the match's reward at each path's last step"""
    idx, nxt = pt['idx'], pt['nxt']
    sh = PHI_W * comp(R.phi[idx] / PHI_W) * REW if PHI_W > 0 else np.zeros(len(idx), np.float32)
    shn = np.zeros(len(idx), np.float64); j = np.nonzero(nxt)[0]; shn[j] = sh[j + 1]
    r = GAMMA * shn - sh
    ok = pt['plen'] > 0; r[(pt['start'] + pt['plen'] - 1)[ok]] += pt['cR'][ok] * REW
    return r


def path_scan(pt, x, coef):
    """per path y[t] = x[t] + coef · y[t + 1] backwards (0 past the end), every path at once: flat in, flat out (float64)"""
    P, L = len(pt['plen']), int(pt['plen'].max()) if len(pt['plen']) else 0
    M = np.zeros((L, P)); M[pt['pos'], pt['pid']] = x; last = np.zeros(P)
    for t in range(L - 1, -1, -1):
        last = M[t] + coef * last; M[t] = last
    return M[pt['pos'], pt['pid']]


def tree_flat(R, pt, y):
    """tree() from every path's values at once: a branch's own steps (and a one-path game's) from its path, the trunk's the
    weighted sum over the game's paths (summed in path order, as tree())"""
    out = np.zeros(R.N, np.float32)
    nTp = pt['nT'][pt['pid']]; trunk = (nTp >= 0) & (pt['pos'] < nTp); d = ~trunk
    out[pt['idx'][d]] = y[d]
    if trunk.any():
        ti = pt['idx'][trunk]; acc = np.bincount(ti, weights=pt['w'][pt['pid'][trunk]] * y[trunk], minlength=R.N)
        tk = np.unique(ti); out[tk] = acc[tk]
    return out


def mc_ret(R):
    """the Monte-Carlo return of every step (γ = 1; the trunk's: the weighted mean over its paths); all paths at once"""
    pt = path_table(R)
    return tree_flat(R, pt, path_scan(pt, path_rewards(R, pt), 1.0))


def adv_ret(R, values):
    """GAE (γ, λ) advantages and returns of every step, all paths at once (the same arithmetic as adv_ret_loop)"""
    pt = path_table(R); idx = pt['idx']
    v = values[idx]; vn = np.zeros(len(idx), v.dtype); j = np.nonzero(pt['nxt'])[0]; vn[j] = v[j + 1]
    adv = tree_flat(R, pt, path_scan(pt, path_rewards(R, pt) + GAMMA * vn - v, GAMMA * LAM))
    return adv, adv + values


def core_str(R):
    """SH_CORE_CHOICE=probe (stronghold-rs env.rs): the net's value of both core groups at the match start, the game played on group 0
    (a random half of the cores). coreL = share of games whose preferred group keeps 莱塔尼亚; coreGain = mean R of the games whose
    group 0 the net preferred − of those it did not (an estimate of what picking by the net is worth, in R units); dv = mean |Δvalue|"""
    c = [(g['real']['core'], game_R(g)) for g in R.meta['games'] if (g.get('real') or {}).get('core')]
    if not c: return ''
    pref = np.array([1 if x['v'][1] > x['v'][0] else 0 for x, _ in c]); Rg = np.array([r for _, r in c])
    keepL = np.mean([1.0 if 'lethaniaShip' in x['groups'][p] else 0.0 for (x, _), p in zip(c, pref)])
    gain = (Rg[pref == 0].mean() - Rg[pref == 1].mean()) if (pref == 0).any() and (pref == 1).any() else float('nan')
    return f" coreL {keepL:.3f} coreGain {gain:+.2f} dv {np.mean([abs(x['v'][1] - x['v'][0]) for x, _ in c]):.3f}"


def branch_str(R):
    """SH_HC_BRANCH: the weighted Hidden Core clear over the branched games and the clear rate per hidden core over every path
    that reached it (brW, then per boss)"""
    W, per = [], {}
    for g in R.meta['games']:
        b = g.get('br')
        if not b: continue
        rs = [(b['hc0'], float(b['w0']), g.get('real') or {})] + [(x['hc'], float(x['w']), x['real'] or {}) for x in b['x']]
        W.append(sum(w * (1.0 if r.get('hcl') else 0.0) for _, w, r in rs))
        for h, _, r in rs: per.setdefault(h, []).append(1.0 if r.get('hcl') else 0.0)
    if not W: return ''
    names = {'boss_15': 'cocoon', 'boss_16': 'fin'}
    return f" brW {np.mean(W):.3f} n {len(W)} " + ' '.join(f"{names.get(h, h)} {np.mean(v):.3f}" for h, v in sorted(per.items(), key=lambda t: (t[0] not in names, t[0])))


def ref_logp(R):
    """ECON_REF_CACHE: the reference net's log-softmax over every step's candidates, flat over the rollout's candidates"""
    out = torch.zeros(R.ct.shape[0], device=dev)
    with torch.no_grad():
        for j in range(0, R.N, 4096):
            ix = np.arange(j, min(j + 4096, R.N)); b = R.batch(ix, ix)
            with amp(): rlg, _ = ref(b)
            km = b['cmask']; out[b['_kix'][km]] = torch.log_softmax(rlg.float(), 1)[km]
    return out


def keep(it, R, mc):
    """ECON_KEEP: k random steps per game for the offline critic study (from the device copy: no host-side memory map)"""
    os.makedirs(KEEP_DIR, exist_ok=True)
    kr = np.random.default_rng(1_000_003 * (it + 1)); sel, tgt, gid = [], [], []
    for gi, g in enumerate(R.meta['games']):
        s, n = g['start'], g['n']
        if n == 0: continue
        t = np.sort(kr.choice(n, size=min(KEEP, n), replace=False))
        sel.append(s + t); tgt.append(mc[s + t].astype(np.float32)); gid.append(np.full(len(t), gi, np.int32))
    ix = np.concatenate(sel); ixt = torch.as_tensor(ix, device=R.D)
    tn = R.tn[ixt]; off = R.toff[ixt]
    rows = torch.repeat_interleave(off, tn) + (torch.arange(int(tn.sum()), device=R.D) - torch.repeat_interleave(torch.cumsum(tn, 0) - tn, tn))
    np.savez(os.path.join(KEEP_DIR, f'k{it:04d}.npz'), ti=R.ti[rows].cpu().numpy(), tf=R.tf[rows].cpu().numpy(), tn=tn.cpu().numpy().astype(np.int16),
             round=R.round[ix], v=R.value[ix], phi=R.phi[ix], rtg=np.concatenate(tgt), game=np.concatenate(gid))
    with open(os.path.join(KEEP_DIR, f'k{it:04d}.games.jsonl'), 'w') as f:
        for gi, g in enumerate(R.meta['games']):
            rl = g.get('real') or {}
            f.write(json.dumps({'gi': gi, 'seed': g.get('seed'), **{k: rl.get(k) for k in ('win', 'hid', 'hcl', 'fa', 'hc', 'hidSum', 'dead', 'round', 'probe', 'faSec', 'hcSec')}}) + '\n')


def launch(it):
    """ECON_OVERLAP: iteration it's rollout with the net as it is now"""
    k = it % 2; npth = os.path.join(runp, f'cur{k}'); export(net, npth)
    return start_collect(tmpd(f'roll{k}'), GAMES, 70_000_000 + it * 10_000, False, npth)


amp = lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=BF16)
CMODE = None if COMPILE in ('', 'default') else COMPILE
fnet = torch.compile(net, dynamic=True, mode=CMODE) if COMPILE and not COMPILE_LOSS else net   # the training forward


def explained_variance_text(returns, values):
    """A fixed start can give every rollout the same return. EV is then undefined."""
    var = float(np.var(returns, dtype=np.float64))
    if var <= 1e-12: return 'n/a'
    return f'{1 - float(np.var(returns - values, dtype=np.float64)) / var:.3f}'


def prep(R):
    """a rollout's values (+ ECON_VPROBE's term), normalised GAE advantages, returns, Monte-Carlo returns and their explained
    variance, the reference's log-softmax cache (ECON_REF_CACHE)"""
    values = R.value; rd_t = ph_t = None
    if VPROBE:
        if not vprobe.fitted:
            if not np.any(R.phi): print('ECON_VPROBE: phi is all zero (SH_PROBE=1 and ECON_PHI=0?)', flush=True)
            vprobe.fit(np.asarray(R.round), R.phi.astype(np.float64), (mc_ret(R) - R.value).astype(np.float64))
            print('vprobe fit: a ' + ' '.join(f'{x:.3f}' for x in vprobe.a.tolist()[:17]) + ' | c ' + ' '.join(f'{x:.3f}' for x in vprobe.c.tolist()[:17]), flush=True)
        rd_t = torch.as_tensor(np.asarray(R.round), device=dev); ph_t = torch.as_tensor(R.phi, device=dev)
        with torch.no_grad(): values = R.value + vprobe(rd_t, ph_t).cpu().numpy()
    adv, ret = adv_ret(R, values)
    mc = mc_ret(R); ev_ = explained_variance_text(mc, values)   # of the Monte-Carlo returns (as the B/E study)
    multi_np = R.kc_np > 1
    A = torch.from_numpy((adv - adv[multi_np].mean()) / (adv[multi_np].std() + 1e-8)).to(dev); Rt = torch.from_numpy(ret).to(dev)
    return dict(values=values, adv=adv, A=A, Rt=Rt, rd_t=rd_t, ph_t=ph_t, mc=mc, ev=ev_, RLA=ref_logp(R) if REF_CACHE else None)


def mb_terms(b, ai, blogp, Ab, Rtb, rla, vpb, warm):
    """one minibatch's loss and its logged terms (pl, vl, ent, kl, klbc, clip); ECON_COMPILE_LOSS compiles this whole"""
    with amp(): lg, v = fnet(b)
    la = torch.log_softmax(lg.float(), 1); v = v.float()
    if vpb is not None: v = v + vpb
    cm = b['cmask']; lp = la.gather(1, ai[:, None])[:, 0]
    m = (cm.sum(1) > 1).float(); ms = m.sum().clamp(min=1)
    ratio = torch.exp(lp - blogp)
    pl = -(torch.min(ratio * Ab, ratio.clamp(1 - CLIP, 1 + CLIP) * Ab) * m).sum() / ms
    vl = ((v - Rtb) ** 2).mean()
    ent = -(torch.exp(la) * cm * la.masked_fill(~cm, 0)).sum(1).mean()
    klbc = (torch.exp(rla) * (rla - la)).masked_fill(~cm, 0).sum(1).mean()
    loss = (pl - ENT * ent + KLC * klbc if warm else 1.0 * klbc) + VF * vl
    st = torch.stack([pl, vl, ent, ((blogp - lp) * m).sum() / ms, klbc, (((ratio - 1).abs() > CLIP).float() * m).sum() / ms]).detach()
    return loss, st


mb_fn = torch.compile(mb_terms, dynamic=True, mode=CMODE) if COMPILE_LOSS else mb_terms


def upd_mb(R, c, ixr, ix, ixd, warm, acc):
    """one PPO step on the steps ixr (device; ix the same on the host, ixd on the trainer's device); the logged terms add to acc"""
    b = R.batch(ixr, ix)
    if c['RLA'] is not None: rla = c['RLA'][b['_kix']].masked_fill(~b['cmask'], -1e9)
    else:
        with torch.no_grad(), amp(): rlg, _ = ref(b)
        rla = torch.log_softmax(rlg.float(), 1)
    if WORLD > 1: gbuf.zero_()
    else:
        opt.zero_grad(set_to_none=True)
        if VPROBE: vopt.zero_grad(set_to_none=True)
    vpb = vprobe(c['rd_t'][ixd], c['ph_t'][ixd]) if VPROBE else None
    loss, st = mb_fn(b, R.a[ixr].to(dev), R.logp[ixr].to(dev), c['A'][ixd], c['Rt'][ixd], rla, vpb, warm)
    loss.backward()
    if WORLD > 1: dist.all_reduce(gbuf, op=dist.ReduceOp.AVG)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
    if VPROBE: vopt.step()
    acc += st.double()   # summed on the device: no host sync per minibatch


def coop_stats(it, kind, games):
    """<run>/coop_stats.jsonl (training/econ/full/attn/coop_watch.py): one line per co-op rollout / evaluation — the team outcome
    rates per match (Final Assault won, Hidden Core reached / cleared), per band the mean own Hidden Core damage (share of the pool,
    and HP), the mean 联防 fields per match and the mean LP 联防 saved per match (all seats)"""
    if not MAIN: return
    recs = [g for g in games if not g.get('err') and isinstance(g.get('real'), dict) and g['real'].get('coop')]
    if not recs: return
    matches = {}
    for g in recs: matches.setdefault(g.get('seed'), []).append(g)
    M = list(matches.values()); n = len(M)
    first = lambda m: m[0]['real']
    co = lambda g: g['real']['coop']
    band = {}
    for b in sorted({g.get('band') for g in recs if g.get('band')}):
        gs = [g for g in recs if g.get('band') == b]
        band[b] = {'hcDmg': round(float(np.mean([co(g).get('hcDmg', 0.0) for g in gs])), 4), 'hcHp': round(float(np.mean([co(g).get('hcHp', 0.0) for g in gs])), 1), 'seats': len(gs)}
    line = {'it': it, 'kind': kind, 't': round(time.time()), 'games': n,
            'faWin': round(sum(1 for m in M if first(m).get('win')) / n, 4), 'hcReached': round(sum(1 for m in M if first(m).get('hid')) / n, 4),
            'hcClear': round(sum(1 for m in M if first(m).get('hcl')) / n, 4), 'band': band,
            'uniteN': round(float(np.mean([co(m[0]).get('uniteN', len(co(m[0]).get('unite', []))) for m in M])), 3),
            'lpSaved': round(float(np.mean([sum(co(g).get('lpSaved', 0.0) for g in m) for m in M])), 3)}
    with open(os.path.join(runp, 'coop_stats.jsonl'), 'a', encoding='utf-8') as f: f.write(json.dumps(line, ensure_ascii=False) + '\n')


def roll_rm(rdir):
    """ECON_ROLL_RM: the rollout's array files, once every rank has loaded them"""
    if WORLD > 1: dist.barrier()
    if ROLL_RM and MAIN:
        for f in os.listdir(rdir):
            if f.rsplit('.', 1)[-1] in ('f16', 'i16', 'u16', 'u8', 'i32', 'f32'): os.remove(os.path.join(rdir, f))


def update(R, c, it, sel=None):
    """EPOCHS passes over the rollout in minibatches of MB (this rank's share of each); → mean logged terms (every rank's). sel: only
    these steps (--coop-nets: one band's seats)"""
    acc = torch.zeros(6, dtype=torch.float64, device=dev); nmb = 0
    net.train()
    NS = R.N if sel is None else len(sel)
    per_ep = -(-(int(NS * UPD_FRAC) if UPD_FRAC < 1 else NS) // MB)
    for ep in range(EPOCHS):
        perm = rng.permutation(NS) if sel is None else sel[rng.permutation(NS)]
        if UPD_FRAC < 1: perm = perm[:int(NS * UPD_FRAC)]
        perm_r = torch.as_tensor(perm, device=R.D); perm_d = perm_r if R.D == dev else torch.as_tensor(perm, device=dev)   # once per epoch
        for j in range(0, len(perm), MB):
            lo, hi, ok = my_part(j, len(perm))
            if ok: upd_mb(R, c, perm_r[lo:hi], perm[lo:hi], perm_d[lo:hi], it >= VWARM, acc); nmb += 1
            prog(False, ep=ep + 1, epochs=EPOCHS, mb=ep * per_ep + j // MB + 1, mbs=EPOCHS * per_ep)
    if WORLD > 1: dist.all_reduce(acc, op=dist.ReduceOp.AVG)
    return dict(zip(('pl', 'vl', 'ent', 'kl', 'klbc', 'clip'), acc.cpu().numpy() / max(nmb, 1)))


def bench():
    """ECON_BENCH: the update's speed on a saved rollout (the net and optimizer as loaded; nothing is saved)"""
    t = time.time(); R = Roll(BENCH, GPU_ROLL); t_load = time.time() - t; t = time.time(); c = prep(R); t_prep = time.time() - t
    if os.environ.get('ECON_GAE_CHECK', '0') == '1':   # the flat GAE / returns against the original loops
        t = time.time(); a0, r0 = adv_ret_loop(R, c['values']); m0 = mc_ret_loop(R); t_loop = time.time() - t
        t = time.time(); a1, r1 = adv_ret(R, c['values']); m1 = mc_ret(R); t_flat = time.time() - t
        print(f'gae check: max |Δadv| {np.abs(a1 - a0).max():.3e} |Δret| {np.abs(r1 - r0).max():.3e} |Δmc| {np.abs(m1 - m0).max():.3e}; '
              f'identical {np.array_equal(a0, a1) and np.array_equal(r0, r1) and np.array_equal(m0, m1)}; loop {t_loop:.1f} s, flat {t_flat:.1f} s', flush=True)
    acc = torch.zeros(6, dtype=torch.float64, device=dev); net.train()
    perm = np.random.default_rng(0).permutation(R.N); perm_r = torch.as_tensor(perm, device=R.D); perm_d = perm_r if R.D == dev else torch.as_tensor(perm, device=dev)
    nb = len(perm) // MB; k = [0]
    sync = (lambda: torch.cuda.synchronize()) if dev.type == 'cuda' else (lambda: None)
    def run(n):
        for _ in range(n):
            j = (k[0] % nb) * MB; k[0] += 1; lo, hi, _ = my_part(j, len(perm))
            upd_mb(R, c, perm_r[lo:hi], perm[lo:hi], perm_d[lo:hi], True, acc)
    t = time.time(); run(BENCH_WARM); sync(); tw = time.time() - t
    t = time.time(); run(BENCH_N); sync(); dt = (time.time() - t) / BENCH_N
    if WORLD > 1:   # the ranks' weights after the same averaged steps: identical?
        with torch.no_grad(): sig = torch.stack([q.double().sum() for q in dp_params] + [q.double().abs().sum() for q in dp_params])
        allsig = [torch.zeros_like(sig) for _ in range(WORLD)]; dist.all_gather(allsig, sig)
        print(f'dp {WORLD} ranks: weights identical {all(torch.equal(allsig[0], x) for x in allsig)}, max |Δ| {max(float((allsig[0] - x).abs().max()) for x in allsig):.3e}', flush=True)
        dist.all_reduce(acc, op=dist.ReduceOp.AVG)
    print(f'bench {BENCH}: {R.N} steps, MB {MB}: load {t_load:.1f} s, prep {t_prep:.1f} s, warm-up {tw:.1f} s; {1000 * dt:.2f} ms / minibatch → {EPOCHS * nb * dt:.0f} s per update of this '
          f'rollout ({EPOCHS} epochs × {nb}); ranks {WORLD}; compile {COMPILE or "off"} loss {COMPILE_LOSS} fused_adam {FUSED_ADAM} bf16 {BF16}; mean terms '
          + ' '.join(f'{n} {x:.5f}' for n, x in zip(('pl', 'vl', 'ent', 'kl', 'klbc', 'clip'), acc.cpu().numpy() / max(k[0], 1))), flush=True)
    if PROF:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == 'cuda' else [])) as pr:
            run(30); sync()
        print(pr.key_averages().table(sort_by='self_cpu_time_total', row_limit=25), flush=True)
        if dev.type == 'cuda': print(pr.key_averages().table(sort_by='self_cuda_time_total', row_limit=15), flush=True)


if BENCH:
    bench()
    if WORLD > 1: dist.destroy_process_group()
    sys.exit(0)
rng = np.random.default_rng(start)
if WORLD > 1 and not MAIN:   # a helper rank: the update of each rollout rank 0 names, until it says stop
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    while True:
        it, k = dp_cmd()
        if it < 0: break
        dp_weights(); rd = tmpd('roll' if k == 2 else f'roll{k}'); R = Roll(rd, GPU_ROLL); roll_rm(rd); c = prep(R); update(R, c, it); del R
    dist.destroy_process_group(); sys.exit(0)


def coop_band(b):
    """--coop-nets: band b's net (team pathway at zero), its frozen reference, optimizer and start iteration (<run>/<band>/state.pt)"""
    import copy
    bd = os.path.join(runp, b); os.makedirs(bd, exist_ok=True)
    n_ = load_init(team=True).to(dev)
    if os.environ.get('ECON_CMD_CAND') == '1' and b == 'band_fund':   # the command candidate's type row (rl/widen_cmd.py's rule)
        with torch.no_grad(): n_.ctemb.weight[13] = n_.ctemb.weight[3]
    r_ = copy.deepcopy(n_)
    for p in r_.parameters(): p.requires_grad_(False)
    r_.eval()
    o_ = torch.optim.Adam(n_.parameters(), lr=LR, eps=1e-5); st0 = 0
    sp_ = os.path.join(bd, 'state.pt')
    if os.path.exists(sp_):
        s = torch.load(sp_, map_location=dev, weights_only=False)
        n_.load_state_dict(pad_team(pad_emb(dict(s['net']), n_), n_)); o_.load_state_dict(s['opt']); st0 = s['iter'] + 1
    if ZERO_IN: zero_in(r_); zero_in(n_, at=st0)
    return dict(net=n_, ref=r_, opt=o_, start=st0, dir=bd, cur=os.path.join(ROLL_BASE, os.path.basename(bd) + '_cur'), log=open(os.path.join(bd, 'log.txt'), 'a', encoding='utf-8'))


def coop_use(B):
    """make band state B the one update() / upd_mb() / mb_terms() work on"""
    global net, ref, opt, fnet
    net, ref, opt = B['net'], B['ref'], B['opt']; fnet = net


def coop_main():
    """--coop-nets: the four strategies' nets trained at once on shared co-op rollouts (see the module docstring)"""
    global rng
    bad = [k for k, on in (('ECON_OVERLAP', OVERLAP), ('data parallel', WORLD > 1), ('ECON_VPROBE', VPROBE), ('ECON_REF_CACHE', REF_CACHE), ('ECON_KEEP', KEEP),
                           ('ECON_INFER', INFER), ('ECON_COMPILE', COMPILE or COMPILE_LOSS), ('ECON_BENCH', BENCH)) if on]
    if bad: sys.exit(f"ppo_attn --coop-nets: not supported with {', '.join(bad)}")
    if not REAL_RW: sys.exit('ppo_attn --coop-nets: needs ECON_REAL_RW=1 (the co-op reward of real_reward.py; source env.sh)')
    import real_reward
    B = {b: coop_band(b) for b in COOP_BANDS}
    st = min(x['start'] for x in B.values())
    rng = np.random.default_rng(st)
    print(f"ppo_attn --coop-nets: start {st} mode {MODE} iters {ITERS} games {GAMES} (× 4 seats) jobs {JOBS} dev {dev} gpu_roll {GPU_ROLL} bf16 {BF16} "
          f"bands {' '.join(COOP_BANDS)} coop reward × {real_reward.COOP_RW_SCALE:g} hcDmg", flush=True)
    nets_env = lambda: {'ECON_COOP_NETS': ','.join(f"{b}={B[b]['cur']}" for b in COOP_BANDS)}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    for it in range(st, ITERS):
        t0 = time.time(); prog(it=it, phase='wait', t_iter=t0, t_phase=t0, ep=0, mb=0)
        for b in COOP_BANDS: export(B[b]['net'], B[b]['cur'])
        rdir = tmpd('roll')
        info = collect(rdir, GAMES, 70_000_000 + it * 10_000, False, B[COOP_BANDS[0]]['cur'], nets_env())
        t1 = time.time(); prog(phase='load', t_phase=t1)
        R = Roll(rdir, GPU_ROLL)
        if R.N == 0: raise RuntimeError(f'the rollout recorded no steps ({info})')
        if R.tmu is None: raise RuntimeError('the co-op rollout has no team input (tmu.i16 / tmf.f16): an sh_env from before 2026-12-16?')
        coop_stats(it, 'roll', R.meta['games']); roll_rm(rdir)
        prog(phase='prep', t_phase=time.time()); c = prep(R)   # GAE along every seat's own path (its steps carry its own net's values)
        bandof = np.full(R.N, -1, np.int64)
        for g in R.meta['games']:
            if g['n'] and g.get('band') in COOP_BANDS: bandof[g['start']:g['start'] + g['n']] = COOP_BANDS.index(g['band'])
        line = (f"iter {it} games {info['games']} err {info['errors']} R {info['R']:.3f} median {info['median']:.3f} steps {R.N} {real_str(info).strip()} "
                f"roll {info['_sec']:.0f}s")
        lines = []
        for bi, b in enumerate(COOP_BANDS):
            sel = np.nonzero(bandof == bi)[0]
            gs = [g for g in R.meta['games'] if g.get('band') == b and not g.get('err')]
            if len(sel) == 0: lines.append(f"iter {it} band {b} seats {len(gs)} steps 0: no update"); continue
            ms = sel[R.kc_np[sel] > 1]; adv = c['adv']
            A = np.zeros(R.N, np.float32); A[sel] = (adv[sel] - adv[ms].mean()) / (adv[ms].std() + 1e-8)
            mc, vals = c['mc'][sel], c['values'][sel]
            ev_b = explained_variance_text(mc, vals)
            coop_use(B[b]); prog(phase=f'ppo {b}', t_phase=time.time())
            s_ = update(R, dict(c, A=torch.from_numpy(A).to(dev), ev=ev_b), it, sel)
            rw = [game_R(g) for g in gs]; hd = [((g.get('real') or {}).get('coop') or {}).get('hcDmg', 0.0) for g in gs]
            fd = [((g.get('real') or {}).get('coop') or {}).get('faDmg', 0.0) for g in gs]
            bl = (f"iter {it} band {b} seats {len(gs)} R {np.mean(rw):.3f} hcDmg {np.mean(hd):.4f} faDmg {np.mean(fd):.4f} steps {len(sel)} "
                  f"pl {s_['pl']:.4f} vl {s_['vl']:.3f} ev {ev_b} ent {s_['ent']:.3f} kl {s_['kl']:.4f} klBC {s_['klbc']:.3f} clip {s_['clip']:.3f}")
            lines.append(bl); B[b]['log'].write(bl + '\n'); B[b]['log'].flush()
        del R
        line += f" {time.time() - t0:.0f}s upd {time.time() - t1:.0f}s"
        if EVAL_GAMES > 0 and (it % EVAL_EVERY == EVAL_EVERY - 1 or it == ITERS - 1):
            prog(phase='eval', t_phase=time.time())
            for b in COOP_BANDS: export(B[b]['net'], B[b]['cur'])
            ev = collect(tmpd('eval'), EVAL_GAMES, 9_200_000, EVAL_GREEDY, B[COOP_BANDS[0]]['cur'], nets_env())
            eg = json.load(open(os.path.join(tmpd('eval'), 'games.json'), encoding='utf-8'))['games']
            coop_stats(it, 'eval', eg)
            per = ' '.join(f"{b} {np.mean([game_R(g) for g in eg if g.get('band') == b and not g.get('err')] or [0]):.3f}" for b in COOP_BANDS)
            line += f" | {'greedy' if EVAL_GREEDY else 'sampled'} eval {EVAL_GAMES}: R {ev['R']:.3f} median {ev['median']:.3f}{real_str(ev)} per band {per}"
            for b in COOP_BANDS: torch.save({'net': B[b]['net'].state_dict()}, os.path.join(B[b]['dir'], f'net_{it:03d}.pt'))
        for l in [line] + lines: print(l, flush=True); log.write(l + '\n')
        log.flush(); prog(phase='save', t_phase=time.time())
        stopping = os.path.exists(os.path.join(runp, 'stop'))
        if it % SAVE_EVERY == SAVE_EVERY - 1 or stopping or it == ITERS - 1:
            for b in COOP_BANDS: torch.save({'net': B[b]['net'].state_dict(), 'opt': B[b]['opt'].state_dict(), 'iter': it}, os.path.join(B[b]['dir'], 'state.pt'))
        if stopping:
            os.remove(os.path.join(runp, 'stop')); print(f'stop file: ending after iteration {it}', flush=True); break
    for b in COOP_BANDS: export(B[b]['net'], B[b]['cur'])


if COOP_NETS:
    coop_main(); sys.exit(0)
print(f'ppo_attn: start {start} mode {MODE} iters {ITERS} games {GAMES} jobs {JOBS} dev {dev} gpu_roll {GPU_ROLL} bf16 {BF16} overlap {OVERLAP} ref_cache {REF_CACHE} keep {KEEP}'
      + (f' infer gpu {INFER_GPU or "same"} jobs {INFER_JOBS} eval {INFER_EVAL}' if INFER else '') + (f' ranks {WORLD}' if WORLD > 1 else ''), flush=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # a stop (kill / a job runner) runs the finally below: no orphan rollout
pend = launch(start) if OVERLAP and start < ITERS else None; ready = None
try:
    for it in range(start, ITERS):
        t0 = time.time(); prog(it=it, phase='wait', t_iter=t0, t_phase=t0, ep=0, mb=0)
        if OVERLAP:
            rdir = os.path.join(runp, f'roll{it % 2}'); info = ready if ready is not None else finish_collect(pend); ready = None
            pend = launch(it + 1) if it + 1 < ITERS else None   # plays the pre-update net: one update stale
        else:
            export(net, netp); rdir = tmpd('roll'); info = collect(rdir, GAMES, 70_000_000 + it * 10_000, False)
        t_wait = time.time() - t0; t1 = time.time(); prog(phase='load', t_phase=t1)
        if WORLD > 1: dp_cmd((it, it % 2 if OVERLAP else 2)); dp_weights()
        R = Roll(rdir, GPU_ROLL); roll_rm(rdir); t_ld = time.time() - t1
        if R.N == 0: raise RuntimeError(f'the rollout recorded no steps ({info})')
        t2 = time.time(); prog(phase='prep', t_phase=t2); c = prep(R); values, ev_ = c['values'], c['ev']
        if KEEP: keep(it, R, c['mc'])
        t3 = time.time(); prog(phase='ppo', t_phase=t3); st = update(R, c, it); t_pp, t_up = t3 - t2, time.time() - t3
        line = (f"iter {it} games {info['games']} err {info['errors']} R {info['R']:.2f} median {info['median']:.2f} dmg {info['dmg']:.2f} steps {R.N} "
                f"pl {st['pl']:.4f} vl {st['vl']:.3f} ev {ev_} ent {st['ent']:.3f} kl {st['kl']:.4f} klBC {st['klbc']:.3f} clip {st['clip']:.3f} {time.time() - t0:.0f}s roll {info['_sec']:.0f}s upd {time.time() - t1:.0f}s"
                + (f" wait {t_wait:.0f}s" if OVERLAP else '') + f" [load {t_ld:.0f} prep {t_pp:.0f} ppo {t_up:.0f}]" + branch_str(R) + core_str(R))
        del R
        if it % EVAL_EVERY == EVAL_EVERY - 1 or it == ITERS - 1:
            if OVERLAP and pend is not None:   # let the next rollout finish first: one sh_env at a time (memory), the eval gets the CPU
                prog(phase='evalwait', t_phase=time.time()); ready = finish_collect(pend); pend = None
            prog(phase='eval', t_phase=time.time()); export(net, netp); ev = collect(tmpd('eval'), EVAL_GAMES, 9_200_000, EVAL_GREEDY)
            line += f" | {'greedy' if EVAL_GREEDY else 'sampled'} eval {EVAL_GAMES}: R {ev['R']:.2f} median {ev['median']:.2f} dmg {ev['dmg']:.2f}{real_str(ev)}"
            torch.save({'net': net.state_dict()}, os.path.join(runp, f'net_{it:03d}.pt'))
            if os.environ.get('ECON_EVAL_HOOK'):
                hr = subprocess.run(os.environ['ECON_EVAL_HOOK'].split() + [tmpd('eval'), str(it)], capture_output=True, text=True)
                print(f'hook (iteration {it}): ' + (hr.stdout.strip().splitlines() or [''])[-1][:300], file=log, flush=True)
        if 'dead' in info: line = line.replace(" | ", real_str(info) + " | ", 1) if ' | ' in line else line + real_str(info)
        print(line, flush=True); log.write(line + '\n'); log.flush(); prog(phase='save', t_phase=time.time())
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'iter': it, **({'vprobe': vprobe.state_dict(), 'vopt': vopt.state_dict()} if VPROBE else {})}, sp)
        if os.path.exists(os.path.join(runp, 'stop')):   # <run>/stop: end here, resumable from this iteration's state
            os.remove(os.path.join(runp, 'stop')); print(f'stop file: ending after iteration {it}', flush=True); break
    if WORLD > 1: dp_cmd((-1, 0))
finally:
    if pend is not None and pend[0].poll() is None: pend[0].kill()   # a crash or kill must not leave the next rollout running
    if infer_p is not None and infer_p.poll() is None: infer_p.terminate()
export(net, netp)
if WORLD > 1: dist.destroy_process_group()
