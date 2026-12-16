"""Live view of a 联合模拟 training run (ppo_attn.py --coop-nets, or the placement generator's co-op training): the iteration and phase
now, the last iterations' team results and per-strategy numbers, from <run>/coop_stats.jsonl (one line per rollout / evaluation),
<run>/progress.json and <run>/<band>/log.txt.

  python training/econ/full/attn/coop_watch.py <run dir> [--follow [seconds]] [--last N] [--kind roll|eval|all]

Given the dir of scripts/coop_alt.sh (runs/coop_alt) it merges both sides by time: side gen = the placement generator's co-op
evaluations, econ = the economy training's rollouts and evaluations.
Columns (per match unless noted): 首领 = Final Assault won, 隐核到达 / 隐核通关 = Hidden Core reached / cleared, 联防 = 联防 fields per
match, 联防省血 = LP the leakers did not lose thanks to 联防 (all seats), then per strategy the mean own Hidden Core damage as a share of
the pool and in HP (the training reward is 30 × the share)."""
import json, os, sys, time

BANDS = [('band_bonus', '复奏'), ('band_fund', '小贾斯汀'), ('band_amiya', '阿米娅'), ('band_takecare', '华法琳')]


def read_jsonl(p):
    out = []
    try:
        with open(p, encoding='utf-8') as f:
            for l in f:
                l = l.strip()
                if l:
                    try: out.append(json.loads(l))
                    except json.JSONDecodeError: pass   # a line being written
    except FileNotFoundError: pass
    return out


def last_line(p):
    try:
        with open(p, encoding='utf-8') as f: ls = [l.rstrip() for l in f if l.strip()]
        return ls[-1] if ls else ''
    except FileNotFoundError: return ''


def pct(x): return f'{100 * x:5.1f}%' if isinstance(x, (int, float)) else '    - '


def sources(run):
    """the run itself, or (scripts/coop_alt.sh) its side dirs: gen = the placement generator, econ = the economy nets"""
    if os.path.exists(os.path.join(run, 'coop_stats.jsonl')) or os.path.exists(os.path.join(run, 'progress.json')): return [('', run)]
    return [(t, os.path.join(run, t)) for t in ('gen', 'econ') if os.path.isdir(os.path.join(run, t))] or [('', run)]


def render(run, last, kind):
    out = []
    now = time.strftime('%H:%M:%S')
    src = sources(run)
    drv = ''
    try: drv = open(os.path.join(run, 'phase'), encoding='utf-8').read().strip()
    except Exception: pass
    out.append(f'{now}  run {run}' + (f'  driver: {drv}' if drv else ''))
    st = []
    for tag, d in src:
        pr = {}
        try: pr = json.load(open(os.path.join(d, 'progress.json'), encoding='utf-8'))
        except Exception: pass
        if pr:
            t_ph = pr.get('t_phase')
            since = f'{time.time() - t_ph:.0f}s' if isinstance(t_ph, (int, float)) else '?'
            out.append(f"  {tag or 'run'}: iteration {pr.get('it')}  phase {pr.get('phase', '?')} ({since})")
        for x in read_jsonl(os.path.join(d, 'coop_stats.jsonl')):
            if kind == 'all' or x.get('kind', 'roll') == kind: x['_src'] = tag; st.append(x)
    st.sort(key=lambda x: x.get('t', 0))
    if not st:
        out.append('  no coop_stats.jsonl lines yet (written after each rollout / evaluation)')
        return '\n'.join(out)
    hdr = f"{'side':>4} {'iter':>5} {'kind':>4} {'局数':>4} {'首领':>6} {'隐核到达':>6} {'隐核通关':>6} {'联防':>5} {'联防省血':>6}  " + '  '.join(f'{n}(占比/HP)' for _, n in BANDS)
    out.append(hdr)
    for s in st[-last:]:
        b = s.get('band', {})
        cells = []
        for k, _ in BANDS:
            x = b.get(k)
            cells.append(f"{x['hcDmg']:.3f}/{x['hcHp'] / 1e6:5.2f}M" if x else '      -      ')
        out.append(f"{s.get('_src', ''):>4} {s.get('it', '?'):>5} {s.get('kind', 'roll'):>4} {s.get('games', 0):>4} {pct(s.get('faWin'))} {pct(s.get('hcReached'))} {pct(s.get('hcClear'))} "
                   f"{s.get('uniteN', 0):5.2f} {s.get('lpSaved', 0):6.2f}  " + '  '.join(cells))
    # the trend per side over its evaluation lines (fixed seeds, so comparable): the first vs the latest
    m = lambda L, f: sum(f(x) for x in L) / len(L)
    for tag in sorted({x.get('_src', '') for x in st}):
        ev = [x for x in st if x.get('_src', '') == tag and x.get('kind') == 'eval']
        if len(ev) >= 2:
            a, z = ev[:1], ev[-1:]
            out.append(f"  {tag or 'run'} eval trend (it {a[0].get('it')} → {z[0].get('it')}): 隐核通关 {pct(m(a, lambda x: x.get('hcClear', 0)))} → {pct(m(z, lambda x: x.get('hcClear', 0)))}; "
                       + '; '.join(f"{n} {m(a, lambda x, k=k: x.get('band', {}).get(k, {}).get('hcDmg', 0)):.3f} → {m(z, lambda x, k=k: x.get('band', {}).get(k, {}).get('hcDmg', 0)):.3f}" for k, n in BANDS))
    ed = dict(src).get('econ', run)
    for k, n in BANDS:
        l = last_line(os.path.join(ed, k, 'log.txt'))
        if l: out.append(f'  [{n}] {l}')
    return '\n'.join(out)


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith('-'): sys.exit(__doc__)
    run = a[0]
    follow = '--follow' in a
    sec = 15.0
    if follow:
        i = a.index('--follow')
        if i + 1 < len(a) and not a[i + 1].startswith('-'): sec = float(a[i + 1])
    last = int(a[a.index('--last') + 1]) if '--last' in a else 15
    kind = a[a.index('--kind') + 1] if '--kind' in a else 'all'
    while True:
        txt = render(run, last, kind)
        if follow: print('\033[2J\033[H' + txt, flush=True)
        else: print(txt)
        if not follow: break
        try: time.sleep(sec)
        except KeyboardInterrupt: break


if __name__ == '__main__':
    main()
