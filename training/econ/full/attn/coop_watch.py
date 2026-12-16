"""Live view of a 联合模拟 training run (ppo_attn.py --coop-nets, or the placement generator's co-op training): the iteration and phase
now, the last iterations' team results and per-strategy numbers, from <run>/coop_stats.jsonl (one line per rollout / evaluation),
<run>/progress.json and <run>/<band>/log.txt.

  python training/econ/full/attn/coop_watch.py <run dir> [--follow [seconds]] [--last N] [--kind roll|eval|all]

Given the dir of scripts/coop_alt.sh (runs/coop_alt) it merges both sides by time: side gen = the placement generator's co-op
evaluations, econ = the economy training's rollouts and evaluations.
Columns (per match unless noted): 首领 = Final Assault won, 隐核到达 / 隐核通关 = Hidden Core reached / cleared, 联防 = 联防 fields per
match, 联防省血 = LP the leakers did not lose thanks to 联防 (all seats), then per strategy the mean own Hidden Core damage as a share of
the pool and in HP (the training reward is 30 × the share)."""
import json, os, shutil, signal, sys, time, unicodedata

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


def pct(x): return f'{100 * x:.1f}%' if isinstance(x, (int, float)) else '-'


def dw(s):
    """display width in a terminal: East Asian wide / full-width characters take two cells"""
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in str(s))


def pad(s, w, right=True):
    s = str(s); f = ' ' * max(0, w - dw(s))
    return f + s if right else s + f


def clip(s, w):
    """s cut to w display cells"""
    out, n = [], 0
    for c in s:
        k = 2 if unicodedata.east_asian_width(c) in 'WF' else 1
        if n + k > w: break
        out.append(c); n += k
    return ''.join(out)


def table(rows, right):
    """rows of cells → lines, every column padded to its widest cell by display width"""
    ws = [max(dw(r[c]) for r in rows) for c in range(len(rows[0]))]
    return ['  '.join(pad(r[c], ws[c], right[c]) for c in range(len(r))).rstrip() for r in rows]


def sources(run):
    """the run itself, or (scripts/coop_alt.sh) its side dirs: gen = the placement generator, econ = the economy nets"""
    if os.path.exists(os.path.join(run, 'coop_stats.jsonl')) or os.path.exists(os.path.join(run, 'progress.json')): return [('', run)]
    return [(t, os.path.join(run, t)) for t in ('gen', 'econ') if os.path.isdir(os.path.join(run, t))] or [('', run)]


SIDE = {'gen': '站位', 'econ': '经济', '': ''}
KIND = {'roll': '训练', 'eval': '评估'}


def render(run, last, kind, height=None, follow=False, sec=15.0):
    """the screen as lines; `height` (rows) limits the table to what fits"""
    out = []
    src = sources(run)
    drv = ''
    try: drv = open(os.path.join(run, 'phase'), encoding='utf-8').read().strip()
    except Exception: pass
    out.append(f"联合模拟训练  {run}  {time.strftime('%H:%M:%S')}" + (f'  （每 {sec:g} 秒刷新，Ctrl+C 退出）' if follow else ''))
    if drv: out.append(f'调度：{drv}')
    st = []
    for tag, d in src:
        pr = {}
        try: pr = json.load(open(os.path.join(d, 'progress.json'), encoding='utf-8'))
        except Exception: pass
        name = {'gen': '站位生成器', 'econ': '经济模型'}.get(tag, '训练')
        if pr:
            t_ph = pr.get('t_phase')
            since = f'{time.time() - t_ph:.0f} 秒' if isinstance(t_ph, (int, float)) else '?'
            out.append(f"{name}：第 {pr.get('it')} 轮  {pr.get('phase', '?')}（{since}）")
        elif tag: out.append(f'{name}：未开始')
        for x in read_jsonl(os.path.join(d, 'coop_stats.jsonl')):
            if kind == 'all' or x.get('kind', 'roll') == kind: x['_src'] = tag; st.append(x)
    st.sort(key=lambda x: x.get('t', 0))
    out.append('')
    if not st:
        out.append('还没有统计（每轮训练对局或评估结束后写入）')
        return out
    # the per-band log lines and the trend take rows too: the table gets what is left
    ed = dict(src).get('econ', run)
    logs = [(n, last_line(os.path.join(ed, k, 'log.txt'))) for k, n in BANDS]
    logs = [(n, l) for n, l in logs if l]
    tags = sorted({x.get('_src', '') for x in st})
    room = last if height is None else max(3, min(last, height - len(out) - 4 - len(tags) - (len(logs) + 1 if logs else 0)))
    head = ['', '轮次', '类型', '局数', '首领胜率', '隐核到达', '隐核通关', '联防/局', '省血/局'] + [n for _, n in BANDS]
    rows = [head]
    for x in st[-room:]:
        b = x.get('band', {})
        cells = [f"{b[k]['hcDmg']:.3f} {b[k]['hcHp'] / 1e6:4.1f}M" if b.get(k) else '-' for k, _ in BANDS]
        rows.append([SIDE.get(x.get('_src', ''), x.get('_src', '')), x.get('it', '?'), KIND.get(x.get('kind', 'roll'), x.get('kind')), x.get('games', 0),
                     pct(x.get('faWin')), pct(x.get('hcReached')), pct(x.get('hcClear')), f"{x.get('uniteN', 0):.2f}", f"{x.get('lpSaved', 0):.1f}"] + cells)
    out += table(rows, [False, True, False] + [True] * (len(head) - 3))
    out.append('（策略列：自己对隐藏核心造成的伤害占血池的比例，和伤害血量；训练奖励 = 30 × 比例）')
    # the trend per side over its evaluation lines (fixed seeds, so comparable): the first vs the latest
    for tag in tags:
        ev = [x for x in st if x.get('_src', '') == tag and x.get('kind') == 'eval']
        if len(ev) >= 2:
            a, z = ev[0], ev[-1]
            g = lambda x, k: x.get('band', {}).get(k, {}).get('hcDmg', 0)
            out.append(f"{SIDE.get(tag) or '训练'}评估趋势（第 {a.get('it')} → {z.get('it')} 轮）：隐核通关 {pct(a.get('hcClear'))} → {pct(z.get('hcClear'))}；"
                       + '；'.join(f'{n} {g(a, k):.3f} → {g(z, k):.3f}' for k, n in BANDS))
    if logs:
        out.append('经济模型各策略最新一轮：')
        out += [f'  {n}  {l}' for n, l in logs]
    return out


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
    if not follow:
        print('\n'.join(render(run, last, kind)))
        return
    # full-screen like top / btop: the terminal's alternate screen, redrawn in place from the top left, cursor hidden; the old
    # screen comes back on exit (Ctrl+C or a kill)
    tty = sys.stdout.isatty()
    def restore(*_):
        if tty: sys.stdout.write('\033[?25h\033[?1049l'); sys.stdout.flush()
        sys.exit(0)
    signal.signal(signal.SIGTERM, restore)
    if tty: sys.stdout.write('\033[?1049h\033[?25l')
    try:
        while True:
            cols, rows = shutil.get_terminal_size((160, 40))
            lines = render(run, last, kind, height=rows, follow=True, sec=sec)[:rows - 1]
            if tty: sys.stdout.write('\033[H' + ''.join(clip(l, cols - 1) + '\033[K\n' for l in lines) + '\033[J')
            else: sys.stdout.write('\n'.join(lines) + '\n\n')
            sys.stdout.flush()
            time.sleep(sec)
    except (KeyboardInterrupt, BrokenPipeError): pass
    finally:
        if tty:
            try: sys.stdout.write('\033[?25h\033[?1049l'); sys.stdout.flush()
            except BrokenPipeError: pass


if __name__ == '__main__':
    main()
