"""Reward of a real-battle game (ECON_REAL=1) from its games.json `real` record (2026-12-01: partial credit for
the leader fights; every normal round passed pays a little, later rounds more; clearing the Final Assault is the big part;
the Hidden Core pays more than the Final Assault):
  R = SURV · s(s+1) / (n(n+1))  +  FA · fa  +  HC · hc  (+ the time bonus, below)
    s   normal rounds survived (round r pays SURV · r / Σ 1..n, all n = 13 of them pay SURV)
    fa  1 if the Final Assault was cleared, else the share of its leader pool depleted (0 if never reached)
    hc  the same for the Hidden Core
Defaults SURV 5, FA 10, HC 15 (ECON_REAL_SURV / _FA / _HC); the max is 30. The env's own R (10 × (FA + HC)) is not used.

Time bonus (2026-12-02: leader kills came right at the time limit; reward the time left), only for a cleared
fight (win / hcl), ECON_REAL_TB_MODE:
  off (default, or unset)  no bonus: exactly the old reward (and env_full.mjs records nothing new)
  linear   + FA · TB_FA · faRem + HC · TB_HC · hcRem    (ECON_REAL_TB_FA / _TB_HC, default 0.5 each: the chosen default,
           2026-12-02, which training uses (run_real.sh sets linear 0.5 with ECON_REAL_RW=1); max 5 + 15 + 22.5 = 42.5)
           rem = max(0, 1 − t / 120): the share of the in-game countdown (levelMaxPlayTime 120 s) still left at the kill;
           0 for a kill after it (= in the overtime drain on solo)
           ECON_REAL_TB_CAP=<s> (2026-12-11, training uses 20): a kill in <s> seconds or faster earns the full
           bonus, slower ones fall linearly to 0 at 120 s — rem becomes min(1, rem / (1 − s / 120)); unset / 0 = as above
           ECON_REAL_TB_K=<k> (2026-12-11, training uses 1 — a reciprocal curve instead of the line: slow at first, steep
           near the limit): with u the rem above (1 at the cap, 0 at 120 s), the bonus share is (1 + k)·u / (1 + k·u)
           = (1 + k)/k · (1 − 1 / (1 + k·u)); k = 1: 0.95 at 30 s, 0.82 at 50 s, 0.67 at 70 s, 0.46 at 90 s, 0.18 at 110 s;
           unset / 0 = the line
  inverse  + (FA_MAX − FA) · min(1, T0 / t_fa) + (HC_MAX − HC) · min(1, T0 / t_hc)   (an alternative: a kill in T0
           seconds or faster earns the stage's maximum; ECON_REAL_TB_T0 15, ECON_REAL_TB_FA_MAX 30, ECON_REAL_TB_HC_MAX 50;
           max 5 + 30 + 50 = 85); no countdown cut-off (a kill at 130 s still earns T0 / 130 of the bonus)
  t = the kill time in seconds of the in-game clock (the 120 s countdown's seconds: the boss field clock in game seconds
  / timeScale 2), games.json `real` faSec / hcSec; rem = faRem / hcRem (env_full.mjs records them when the mode is not
  off). A record without them (runs before 2026-12-02 or with the mode off) earns no bonus. TB 0 in linear mode adds
  nothing (the old reward exactly).
ECON_REAL_RW=1 makes PPO (rl/full_net.py, rl/ppo_full.py) train on it; ppo_full's logged R / median (and so pick_best.py's
eval metric), report_real.py, ban_real.py, diy_stats.py and run_real.sh's init eval line all call reward() / summary().
CLI: python3 real_reward.py <run_dir>   prints the env-style summary line with this R (for run_real.sh's init eval).

联合模拟 (2026-12-16; a games.json `real` with a `coop` record, stronghold-rs src/coop.rs): R = COOP_RW_SCALE × coop.hcDmg — the
seat's own damage to the Hidden Core's shared pool ÷ the pool's HP (0 if the Hidden Core was not reached or the seat was out);
ECON_COOP_RW_SCALE, default 30. coop.faDmg (the same for the Final Assault) is recorded for information only."""
import os, sys, json

SURV = float(os.environ.get('ECON_REAL_SURV', 5))
FA = float(os.environ.get('ECON_REAL_FA', 10))
HC = float(os.environ.get('ECON_REAL_HC', 15))
BOSS_ROUND = 14                      # 规程 20: rounds 1–13 are normal battles, 14 the Final Assault, 15 the Hidden Core
N = BOSS_ROUND - 1

# ---- the time bonus ('' = the default, as env_full.mjs reads them) ----
TB_MODE = (os.environ.get('ECON_REAL_TB_MODE') or 'off').strip().lower()
if TB_MODE not in ('off', 'linear', 'inverse'): raise SystemExit(f'ECON_REAL_TB_MODE={TB_MODE}: off | linear | inverse')
TB_FA = float(os.environ.get('ECON_REAL_TB_FA') or 0.5)            # linear: the k of each fight
TB_HC = float(os.environ.get('ECON_REAL_TB_HC') or 0.5)
TB_CAP = float(os.environ.get('ECON_REAL_TB_CAP') or 0)           # linear: kills this fast or faster earn the full bonus
TB_K = float(os.environ.get('ECON_REAL_TB_K') or 0)               # linear: the reciprocal curve's bend (0 = a straight line)
TB_T0 = float(os.environ.get('ECON_REAL_TB_T0') or 15)             # inverse: kills in T0 in-game seconds or faster earn the maximum
TB_FA_MAX = float(os.environ.get('ECON_REAL_TB_FA_MAX') or 30)     # inverse: the stage's total (clear value + full bonus)
TB_HC_MAX = float(os.environ.get('ECON_REAL_TB_HC_MAX') or 50)
TB_ON = TB_MODE != 'off'
COOP_RW_SCALE = float(os.environ.get('ECON_COOP_RW_SCALE') or 30)   # 联合模拟: R = scale × own Hidden Core damage share
TB_DESC = {'off': 'off', 'linear': f'linear k {TB_FA:g} / {TB_HC:g}' + (f', full at ≤ {TB_CAP:g} s' if TB_CAP > 0 else '') + (f', reciprocal k {TB_K:g}' if TB_K > 0 else ''), 'inverse': f'inverse T0 {TB_T0:g} s, max {TB_FA_MAX:g} / {TB_HC_MAX:g}'}[TB_MODE]

def survived(real):
    """normal rounds survived: a game eliminated in round r survived r − 1 of them; one that reached the leader all 13"""
    return max(0, min(N, real['round'] - 1)) if real.get('dead') else N

def _kill(real, k):
    """the fight was cleared and the record has its time (else None)"""
    if not real.get('win' if k == 'fa' else 'hcl') or real.get(k + 'Sec') is None: return None
    return real

def stage_bonus(real, k, mode=None):
    """the time bonus of one fight ('fa' / 'hc') under `mode` (default ECON_REAL_TB_MODE), in reward units"""
    mode = mode or TB_MODE
    if mode == 'off' or not real or not _kill(real, k): return 0.0
    if mode == 'linear':
        rem = real.get(k + 'Rem') or 0.0
        if 0 < TB_CAP < 120: rem = min(1.0, rem / (1.0 - TB_CAP / 120.0))
        if TB_K > 0: rem = (1.0 + TB_K) * rem / (1.0 + TB_K * rem)
        return (FA * TB_FA if k == 'fa' else HC * TB_HC) * rem
    t = real[k + 'Sec']
    return ((TB_FA_MAX - FA) if k == 'fa' else (TB_HC_MAX - HC)) * (min(1.0, TB_T0 / t) if t > 0 else 1.0)

def time_bonus(real, mode=None):
    return stage_bonus(real, 'fa', mode) + stage_bonus(real, 'hc', mode)

def reward(real):
    if not real: return 0.0
    if real.get('stack') is not None: return real['stack']['layers'] / 100.0
    if real.get('coop') is not None: return COOP_RW_SCALE * float(real['coop'].get('hcDmg') or 0.0)
    s = survived(real)
    R = SURV * s * (s + 1) / (N * (N + 1)) + FA * real['fa'] + HC * real['hc']
    if TB_ON: R += time_bonus(real)
    return R

def summary(games):
    ok = [g for g in games if g.get('real') and not g.get('err')]
    Rs = sorted(reward(g['real']) for g in ok); rl = [g['real'] for g in ok]
    fr = lambda f: round(sum(1 for x in rl if f(x)) / max(1, len(rl)), 4)
    mean = lambda v: sum(v) / max(1, len(v))
    out = {'R': round(mean(Rs), 3), 'median': round(Rs[len(Rs) >> 1], 3) if Rs else 0, 'dead': fr(lambda x: x['dead']), 'faWin': fr(lambda x: x['win']),
           'hidden': fr(lambda x: x['hid']), 'hcClear': fr(lambda x: x['hcl']), 'fa': round(mean([x['fa'] for x in rl]), 4), 'hc': round(mean([x['hc'] for x in rl]), 4),
           'survRounds': round(mean([survived(x) for x in rl]), 3)}
    stack = [x['stack']['layers'] for x in rl if x.get('stack') is not None]
    if stack: out.update(stackLayers=round(mean(stack), 2))
    if TB_ON:
        # kill times (in-game s) over the cleared fights that recorded them, the mean bonus over all games, and the cleared
        # fights without the time fields (an env that does not record them, e.g. sh_env before its port: no bonus there)
        ft = [x['faSec'] for x in rl if _kill(x, 'fa')]; ht = [x['hcSec'] for x in rl if _kill(x, 'hc')]
        miss = sum(1 for x in rl if x.get('win') and x.get('faSec') is None) + sum(1 for x in rl if x.get('hcl') and x.get('hcSec') is None)
        out.update(faKillSec=round(mean(ft), 2) if ft else None, hcKillSec=round(mean(ht), 2) if ht else None, tb=round(mean([time_bonus(x) for x in rl]), 4), tbMissing=miss)
    return out

if __name__ == '__main__':
    d = sys.argv[1].rstrip('/')
    g = json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))['games']
    print(json.dumps({'out': d, 'mode': 'policy', 'games': len(g), 'reward': f'surv {SURV} fa {FA} hc {HC}' + (f' tb {TB_DESC}' if TB_ON else ''), **summary(g)}))
