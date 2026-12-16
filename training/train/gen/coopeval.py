"""The placement generator's periodic 联合模拟 evaluation (rl_gen.py --coop-eval-every, 2026-12-16): the current generator exported to
a .genrs in RAM (--tmp, /dev/shm), a fixed set of co-op matches played with it (econ-v0.3.0 on all four seats, the co-op env of
rl_gen's co-op evaluator, greedy, fixed seeds), one line appended to <run>/coop_stats.jsonl in the format of
training/econ/full/attn/ppo_attn.py coop_stats (kind "eval"), which training/econ/full/attn/coop_watch.py shows live. Every file
of an evaluation lives under the RAM directory and is deleted once read."""
import os, json, time, shutil, subprocess, threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def coop_stats_line(it, kind, games):
    """ppo_attn.py coop_stats's line: the team outcome rates per match (Final Assault won, Hidden Core reached / cleared), per band
    the mean own Hidden Core damage (share of the pool, and HP), the mean 联防 fields per match and the mean LP 联防 saved per
    match (all seats)"""
    recs = [g for g in games if not g.get('err') and isinstance(g.get('real'), dict) and g['real'].get('coop')]
    if not recs: return None
    matches = {}
    for g in recs: matches.setdefault(g.get('seed'), []).append(g)
    M = list(matches.values()); n = len(M)
    first = lambda m: m[0]['real']
    co = lambda g: g['real']['coop']
    band = {}
    for b in sorted({g.get('band') for g in recs if g.get('band')}):
        gs = [g for g in recs if g.get('band') == b]
        band[b] = {'hcDmg': round(float(np.mean([co(g).get('hcDmg', 0.0) for g in gs])), 4), 'hcHp': round(float(np.mean([co(g).get('hcHp', 0.0) for g in gs])), 1), 'seats': len(gs)}
    return {'it': it, 'kind': kind, 't': round(time.time()), 'games': n,
            'faWin': round(sum(1 for m in M if first(m).get('win')) / n, 4), 'hcReached': round(sum(1 for m in M if first(m).get('hid')) / n, 4),
            'hcClear': round(sum(1 for m in M if first(m).get('hcl')) / n, 4), 'band': band,
            'uniteN': round(float(np.mean([co(m[0]).get('uniteN', len(co(m[0]).get('unite', []))) for m in M])), 3),
            'lpSaved': round(float(np.mean([sum(co(g).get('lpSaved', 0.0) for g in m) for m in M])), 3)}


class CoopEval:
    """one evaluation at a time in a background thread; `due(it)` starts one when the previous has finished"""
    def __init__(self, sh_env, net, env, out, tmp, games, seed0, jobs, nice=0, log=print):
        self.sh_env, self.net, self.env, self.out, self.tmp = sh_env, net, dict(env), out, tmp
        self.games, self.seed0, self.jobs, self.nice, self.log = int(games), int(seed0), int(jobs), int(nice), log
        self.th = None

    def busy(self):
        return self.th is not None and self.th.is_alive()

    def start(self, it, save_fn):
        """save_fn(path): writes the generator checkpoint ({model, cfg}) to path (called in the caller's thread)"""
        if self.busy(): self.log(f'coop eval it {it}: the previous one is still running, skipped'); return False
        d = os.path.join(self.tmp, f'ceval_{it:06d}'); os.makedirs(d, exist_ok=True)
        save_fn(os.path.join(d, 'gen.pt'))
        self.th = threading.Thread(target=self._run, args=(it, d), daemon=True); self.th.start()
        return True

    def _run(self, it, d):
        t0 = time.time()
        try:
            env = dict(self.env)
            r = subprocess.run(['python', os.path.join(HERE, 'export_gen_rs.py'), 'export', os.path.join(d, 'gen.pt'), os.path.join(d, 'gen.genrs')],
                               env=env, capture_output=True, text=True, timeout=1800)
            if r.returncode != 0: raise RuntimeError(f'export failed: {r.stderr[-500:]}')
            env.update(ECON_GEN_RS=os.path.join(d, 'gen.genrs'), ECON_GEN_MODE='b', SH_LITE='1', SH_TOK='0')
            env.pop('ECON_GEN', None)
            cmd = [self.sh_env, os.path.join(d, 'run'), 'policy', str(self.games), str(self.seed0), self.net, '1', str(self.jobs)]
            if self.nice: cmd = ['nice', '-n', str(self.nice)] + cmd
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=6 * 3600)
            if r.returncode != 0: raise RuntimeError(f'sh_env failed ({r.returncode}): {r.stderr[-500:]}')
            games = json.load(open(os.path.join(d, 'run', 'games.json'), encoding='utf-8'))['games']
            for g in games:
                if isinstance(g.get('real'), str): g['real'] = json.loads(g['real'])
            line = coop_stats_line(it, 'eval', games)
            if line is None: raise RuntimeError('no co-op games in games.json')
            line['sec'] = round(time.time() - t0)
            with open(os.path.join(self.out, 'coop_stats.jsonl'), 'a', encoding='utf-8') as f: f.write(json.dumps(line, ensure_ascii=False) + '\n')
            self.log(f'coop eval it {it}: {line["games"]} matches, FA {100*line["faWin"]:.1f}%, HC reached {100*line["hcReached"]:.1f}% cleared {100*line["hcClear"]:.1f}%, '
                     f'联防 {line["uniteN"]:.2f}/match saving {line["lpSaved"]:.2f} LP; hcDmg ' + ', '.join(f'{b} {v["hcDmg"]:.3f}' for b, v in line['band'].items()) + f'; {line["sec"]} s')
        except Exception as e:
            self.log(f'coop eval it {it} failed: {type(e).__name__}: {e}')
        finally:
            shutil.rmtree(d, ignore_errors=True)
