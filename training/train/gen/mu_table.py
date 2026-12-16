"""μ_r for the normalised placement objective (rl_gen.py --obj norm, src/genobj.rs): per normal round, the mean layer quantity of
the current models in solo play — battle layer gains + temporary layers + positional prep layers (res[2] + res[4] + pos of the
evaluator, the same quantity the objective normalises) of the layout the game actually fights with.

States: `sh_env serve` states with real battles and the in-process generator (ECON_GEN_RS, mode b) laying out every round, the
economy net greedy (as the formal test; the 选择自编 bring by the net, ECON_DIY), every normal round of every game (pn 1, no leader rounds); each state's own layout (the
generator's, `start`) evaluated after the prep end (prepEnd) on --seeds seeds. Output JSON: {"mu": {round: μ}, "n", "sd",
"gains": {round: mean battle gains alone}, "how": …}.

usage: python mu_table.py --sh-env BIN --net NET --out mu.json [--positions 3000] [--seed0 990000000] [--seeds 2] [--threads 12]
env: as rl_gen.py (env.sh: ECON_VERSION, SP_REPO, SH_SIMDATA, SH_TABLES, ECON_GEN_RS, the formal switches)
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalsrv import Evaluator

ap = argparse.ArgumentParser()
ap.add_argument('--sh-env', required=True); ap.add_argument('--net', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--positions', type=int, default=3000); ap.add_argument('--seed0', type=int, default=990_000_000); ap.add_argument('--seeds', type=int, default=2)
ap.add_argument('--threads', type=int, default=12); ap.add_argument('--chunk', type=int, default=500)
args = ap.parse_args()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
ev = Evaluator(args.sh_env, args.threads, cap=args.chunk + 10, log=log, stderr_path='/dev/shm/mu_table.serve.err', t_states=3600, eval_extra={'prepEnd': True},
               states_extra={'real': True, 'gen': True, 'greedy': True, 'diy': True})
seeds = [int(x) for x in np.random.RandomState(11).randint(1, 2 ** 31 - 1, args.seeds)]
rows = {}; gains = {}; games = 0; cursor = args.seed0
t0 = time.time()
while sum(len(v) for v in rows.values()) < args.positions:
    got, done = ev.states(args.chunk, cursor, args.net, hardban=0.0, pn=1.0, boss='none')
    cursor = int(done['next_seed']); games += int(done['games'])
    reps = ev.eval_many([(i, [s['start']], seeds) for i, s in got])
    for (i, s), r in zip(got, reps):
        if 'error' in r or r['err'][0] is not None: continue
        R = np.asarray(r['res'][0], np.float64)
        rows.setdefault(int(s['round']), []).append(float((R[:, 2] + R[:, 4]).mean() + r['pos'][0]))
        gains.setdefault(int(s['round']), []).append(float(R[:, 2].mean()))
    ev.drop([i for i, _ in got])
    log(f'{sum(len(v) for v in rows.values())} positions from {games} games, {time.time() - t0:.0f} s')
ev.close()
rs = sorted(rows)
out = {'mu': {str(r): round(float(np.mean(rows[r])), 3) for r in rs}, 'n': {str(r): len(rows[r]) for r in rs},
       'sd': {str(r): round(float(np.std(rows[r])), 3) for r in rs}, 'gains': {str(r): round(float(np.mean(gains[r])), 3) for r in rs},
       'how': (f'mu_table.py: {sum(len(v) for v in rows.values())} solo positions from {games} games (seeds {args.seed0}…{cursor - 1}), econ net '
               f'{os.path.basename(args.net)} greedy, every round laid out by the generator {os.path.basename(os.environ.get("ECON_GEN_RS", "?"))} (mode b), real battles; '
               f'per position the layout it fights with, after the prep end, on {args.seeds} battle seeds: battle layer gains + temporary layers + positional prep layers'),
       'env': {k: os.environ.get(k) for k in ('ECON_VERSION', 'ECON_MODE', 'SH_MAP_FEAT', 'SH_ENEMY_BUFFS', 'ECON_GEN_RS', 'ECON_DIY')}}
json.dump(out, open(args.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
log('μ_r: ' + ', '.join(f'R{r} {out["mu"][str(r)]} (n {out["n"][str(r)]})' for r in rs))
