"""Statistics of a remake formal evaluation (demo/upeval.mjs games.jsonl), next to stronghold-rs formal-test runs (games.json) for
comparison (2026-12-14).

usage: python3 demo/upeval_stats.py <upeval dir> [--ref <label>=<sh_env run dir or games.json> …] [--md <out.md>] [--json <out.json>]

Every source is first put in one shape (the sh_env `real` record: win / hid / hcl / dead / round / lp rows / faSec / hcSec / core /
bans / lend …), so each number is computed the same way for the remake and for the Rust runs:
  outcome      FA clear, deaths before the Final Assault, FA lost, HC unlocked (FA won and eligible), HC clear (all games and of
               the unlocked), FA + HC
  hc           the natural Hidden Core (each game's own draw) per hidden core: games that drew it, unlocked, cleared → clear of
               the unlocked and of all games that drew it; the six-core mean (mean over the six of the clear of the unlocked);
               for Rust runs with SH_HC_BRANCH (all six from the round's start) also the formal test's six-core figures
  deaths       death round histogram
  lp           mean LP at each prep start (alive games), mean LP lost per round (prep start r → prep start r + 1, or 0 at death),
               share of games losing LP that round; LP lost in the Final Assault
  kill         FA / HC kill seconds (in-game clock, as sh_env faSec / hcSec): mean, quantiles, histogram
  core         the net's core group: share keeping 莱塔尼亚 / 萨尔贡, natural HC clear by kept group
  bonds        the final lineup's active bonds (share, mean members, mean layers), main core, top builds (eval_stats.bonds14)
  diy          选择自编 brought (eval_stats.diy)
  leaders      FA clear per Final Assault leader, outcome per map
"""
import sys, os, json, collections, statistics, math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'econ', 'full'))
os.environ.setdefault('ECON_VERSION', 'act3autochess@V3_1_1')
import eval_stats as ES  # noqa: E402

HC = {"boss_8": "胄", "boss_9": "铳", "boss_10": "管", "boss_14": "械", "boss_15": "茧", "boss_16": "鳍"}
R4 = lambda x: None if x is None else round(float(x), 4)
mean = lambda v: sum(v) / len(v) if v else None


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def wilson(k, n, z=1.96):
    if not n: return (None, None)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (R4((c - h) / d), R4((c + h) / d))


# ------------------------------------------------------------------ loading
def from_upeval(d):
    G, bad = [], []
    for line in open(os.path.join(d, 'games.jsonl'), encoding='utf-8'):
        try: r = json.loads(line)
        except ValueError: continue
        if r.get('err') or r.get('win') is None: bad.append(r); continue
        fin = r.get('fin') or {}
        fa, hc = r.get('fa') or {}, r.get('hc') or {}
        lend = {'bonds': {b: v[:3] for b, v in (fin.get('bonds') or {}).items()}, 'board': [[x[0], x[3]] for x in (fin.get('board') or [])]} if fin else None
        l14 = r.get('l14') or {}
        real = {
            'win': r['win'], 'hid': r['hid'], 'hcl': bool(r['hcl']) if r['hid'] else False, 'dead': r['dead'], 'round': r['round'],
            'fa': 1 if r['win'] else (fa.get('share') or 0), 'hc': 1 if r.get('hcl') and r['hid'] else (hc.get('share') or 0),
            'faEndLp': fa.get('lp'), 'hcEndLp': hc.get('lp'), 'hidSum': r.get('hidSum'), 'lp': r['lp'], 'lpEnd': r.get('lpEnd'),
            'faSec': fa.get('sec'), 'hcSec': hc.get('sec'), 'faKill': fa.get('kill'), 'hcKill': hc.get('kill'),
            'faBoss': r.get('faBoss'), 'hcBoss': r.get('hcBoss'), 'bans': r.get('bans'), 'core': r.get('core'), 'map': r.get('map'),
            'lend': lend, 'l14': {'bonds': {b: v[:3] for b, v in (l14.get('bonds') or {}).items()}, 'board': [[x[0], x[3]] for x in (l14.get('board') or [])]} if l14 else None,
            'picks': r.get('picks'), 'handFull': r.get('handFull'), 'errors': r.get('errors') or [],
        }
        G.append({'seed': r['seed'], 'real': real, 'diy': {'picks': (r.get('diy') or {}).get('picks') or [], 'steps': [s[1] for s in (r.get('diy') or {}).get('steps') or []]}, 'sec': r.get('sec')})
    return G, bad


def from_rust(p):
    f = p if p.endswith('.json') else os.path.join(p, 'games.json')
    H = json.load(open(f, encoding='utf-8'))
    G, bad = [], []
    for g in H['games']:
        if g.get('err'): bad.append(g); continue
        real = g['real']; real = json.loads(real) if isinstance(real, str) else real
        if real is None: bad.append(g); continue
        real['hcl'] = bool(real.get('hcl')) if real.get('hid') else False
        diy = g.get('diy'); diy = json.loads(diy) if isinstance(diy, str) else diy
        br = g.get('br'); br = json.loads(br) if isinstance(br, str) else br
        real['faEndLp'] = real.get('faEndLp')
        lps = [x[1] for x in real.get('lp') or []]
        real['lpEnd'] = real.get('faEndLp') if real.get('faEndLp') is not None else (0 if real.get('dead') else (lps[-1] if lps else None))
        G.append({'seed': int(g['seed']), 'real': real, 'diy': diy or {}, 'br': br})
    return G, bad


# ------------------------------------------------------------------ statistics
def stats(G, bad, DT):
    n = len(G); R = [g['real'] for g in G]
    out = {'n': n, 'err': len(bad), 'errNote': [str(b.get('err'))[:200] for b in bad[:3]]}
    k = lambda f: sum(1 for x in R if f(x))
    win, dead, hid, hcl = k(lambda x: x['win']), k(lambda x: x['dead']), k(lambda x: x['hid']), k(lambda x: x['hcl'])
    reachFA = n - dead
    out['outcome'] = {'faClear': R4(win / n), 'faClearCI': wilson(win, n), 'dead': R4(dead / n), 'reachFA': R4(reachFA / n),
                      'faLost': R4((reachFA - win) / n), 'faClearOfReached': R4(win / max(1, reachFA)),
                      'hcUnlocked': R4(hid / n), 'faWonNotEligible': R4((win - hid) / n),
                      'hcClear': R4(hcl / n), 'hcClearCI': wilson(hcl, n), 'hcClearOfUnlocked': R4(hcl / max(1, hid)),
                      'faShareLost': R4(mean([x['fa'] for x in R if not x['win'] and not x['dead']])),
                      'hcShareLost': R4(mean([x['hc'] for x in R if x['hid'] and not x['hcl']])),
                      'hidSum': [R4(mean([x['hidSum'] for x in R if x.get('hidSum') is not None and not x['dead']])), R4(q([x['hidSum'] for x in R if x.get('hidSum') is not None and not x['dead']], 0.5))]}
    # natural hidden core
    per = {}
    for h, nm in HC.items():
        drew = [x for x in R if x.get('hcBoss') == h]
        un = [x for x in drew if x['hid']]; cl = [x for x in un if x['hcl']]
        per[nm] = {'drew': len(drew), 'unlocked': len(un), 'cleared': len(cl), 'clearOfUnlocked': R4(len(cl) / max(1, len(un))),
                   'clearOfDrew': R4(len(cl) / max(1, len(drew))), 'killSec': R4(mean([x['hcSec'] for x in cl if x.get('hcSec') is not None])),
                   'shareLost': R4(mean([x['hc'] for x in un if not x['hcl']]))}
    out['hc'] = per
    out['hcSixMeanOfUnlocked'] = R4(mean([v['clearOfUnlocked'] for v in per.values() if v['unlocked']]))
    out['hcSixMeanOfDrew'] = R4(mean([v['clearOfDrew'] for v in per.values() if v['drew']]))
    # SH_HC_BRANCH runs: the formal test's six-core numbers (every unlocked game plays all six)
    if any(g.get('br') for g in G):
        six = {h: [0, 0] for h in HC}; hm = []
        for g in G:
            r = g['real']
            if not r.get('hid'): continue
            oc = [(r.get('hcBoss'), r)] + [(x['hc'], x.get('real') or {}) for x in (g.get('br') or {}).get('x', [])]
            c = 0
            for h, x in oc:
                if h in six: six[h][0] += 1; six[h][1] += 1 if x.get('hcl') else 0; c += 1 if x.get('hcl') else 0
            hm.append(c / len(oc))
        out['six'] = {'perCore': {HC[h]: R4(v[1] / max(1, v[0])) for h, v in six.items()}, 'hcMean': R4(mean(hm)), 'hcMeanAll': R4(sum(hm) / max(1, n))}
    # deaths
    out['deathRound'] = dict(sorted(collections.Counter(x['round'] for x in R if x['dead']).items()))
    # LP by round
    rows = collections.defaultdict(list); loss = collections.defaultdict(list)
    for x in R:
        lp = [(int(t[0]), t[1]) for t in x.get('lp') or []]
        for i, (r, v) in enumerate(lp):
            rows[r].append(v)
            if r >= 14: continue   # the leader rounds: their own figure below
            nxt = lp[i + 1][1] if i + 1 < len(lp) and lp[i + 1][0] == r + 1 else (0 if x['dead'] and x['round'] == r else None)
            if nxt is not None: loss[r].append(v - nxt)
    out['lp'] = {str(r): [len(rows[r]), R4(mean(rows[r])), R4(mean(loss.get(r, []))), R4(mean([1.0 if d > 0 else 0.0 for d in loss.get(r, [])]))] for r in sorted(rows)}
    fl = [x['lp'][-1][1] - x['faEndLp'] for x in R if not x['dead'] and x.get('faEndLp') is not None and x.get('lp') and int(x['lp'][-1][0]) >= 14 and [t for t in x['lp'] if int(t[0]) == 14]]
    fl = [[t for t in x['lp'] if int(t[0]) == 14][0][1] - x['faEndLp'] for x in R if not x['dead'] and x.get('faEndLp') is not None and [t for t in x['lp'] if int(t[0]) == 14]]
    out['faLpLoss'] = [R4(mean(fl)), R4(mean([1.0 if v > 0 else 0.0 for v in fl])), len(fl)]
    out['lpAtFA'] = R4(mean([[t for t in x['lp'] if int(t[0]) == 14][0][1] for x in R if [t for t in x['lp'] if int(t[0]) == 14]]))
    # kill times
    bins = [0, 10, 20, 30, 45, 60, 90, 120, 1e9]
    def kill(key, ok):
        t = [x[key] for x in R if ok(x) and x.get(key) is not None]
        if not t: return None
        h = collections.Counter(next(i for i in range(len(bins) - 1) if bins[i] <= v < bins[i + 1]) for v in t)
        return {'n': len(t), 'mean': R4(mean(t)), 'q': [R4(q(t, p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)],
                'hist': {f'{bins[i]:g}-{bins[i + 1]:g}' if bins[i + 1] < 1e9 else f'{bins[i]:g}+': R4(h[i] / len(t)) for i in range(len(bins) - 1)}}
    out['kill'] = {'fa': kill('faSec', lambda x: x['win']), 'hc': kill('hcSec', lambda x: x['hcl'])}
    out['killPerCore'] = {HC[h]: kill('hcSec', lambda x, h=h: x['hcl'] and x.get('hcBoss') == h) for h in HC}
    # core group
    cores = [x for x in R if x.get('core') and x['core'].get('groups')]
    if cores:
        kept = lambda c: c['groups'][c['pick']]
        def hcby(f):
            v = [x for x in cores if f(x) and x['hid']]
            return [len(v), R4(mean([1.0 if x['hcl'] else 0.0 for x in v]))]
        out['core'] = {'n': len(cores), 'pick1': R4(mean([x['core']['pick'] for x in cores])),
                       'keepLethania': R4(mean([1.0 if 'lethaniaShip' in kept(x['core']) else 0.0 for x in cores])),
                       'keepSargon': R4(mean([1.0 if 'sargonShip' in kept(x['core']) else 0.0 for x in cores])),
                       'dv': R4(mean([abs(x['core']['v'][1] - x['core']['v'][0]) for x in cores if x['core'].get('v')])),
                       'hcClearKeepL': hcby(lambda x: 'lethaniaShip' in kept(x['core'])), 'hcClearNoL': hcby(lambda x: 'lethaniaShip' not in kept(x['core'])),
                       'faClearKeepL': R4(mean([1.0 if x['win'] else 0.0 for x in cores if 'lethaniaShip' in kept(x['core'])])),
                       'faClearNoL': R4(mean([1.0 if x['win'] else 0.0 for x in cores if 'lethaniaShip' not in kept(x['core'])]))}
    # lineups, 自选, placement picks, leaders, maps
    LE = [x['lend'] for x in R if x.get('lend')]
    try: out['bonds'] = ES.bonds14(LE, DT)
    except Exception as e: out['bondsErr'] = repr(e)[:200]
    try: out['diy'] = ES.diy(G, DT)
    except Exception as e: out['diyErr'] = repr(e)[:200]
    try: out['picks'] = ES.picks(G)
    except Exception as e: out['picksErr'] = repr(e)[:200]
    lead = collections.defaultdict(lambda: [0, 0, 0])
    for x in R:
        if x['dead']: continue
        a = lead[x.get('faBoss')]; a[0] += 1; a[1] += 1 if x['win'] else 0
    out['faByLeader'] = {str(b): [v[0], R4(v[1] / max(1, v[0]))] for b, v in sorted(lead.items(), key=lambda t: str(t[0]))}
    mp = collections.defaultdict(list)
    for x in R:
        if x.get('map'): mp[x['map']].append(x)
    if mp: out['byMap'] = {m: [len(v), R4(mean([1.0 if x['dead'] else 0.0 for x in v])), R4(mean([1.0 if x['win'] else 0.0 for x in v])), R4(mean([1.0 if x['hcl'] else 0.0 for x in v]))] for m, v in sorted(mp.items())}
    hf = [x for x in R if x.get('handFull')]
    out['handFullGames'] = R4(len(hf) / max(1, n))
    out['errorGames'] = sum(1 for x in R if x.get('errors'))
    return out


def paired(Ga, Gb):
    """the same seeds in two sources (the setup — map, leaders, hidden core, bans — is drawn from the seed alike in the remake
    and sh_env): per outcome the rates on the common seeds, the paired difference a − b with its standard error, and the flips"""
    A = {g['seed']: g['real'] for g in Ga}; B = {g['seed']: g['real'] for g in Gb}
    S = sorted(set(A) & set(B))
    same_setup = sum(1 for s in S if A[s].get('hcBoss') == B[s].get('hcBoss') and A[s].get('faBoss') == B[s].get('faBoss'))
    out = {'n': len(S), 'sameSetup': same_setup}
    for k, sel in (('win', lambda a, b: True), ('dead', lambda a, b: True), ('hcl', lambda a, b: True), ('hclBothUnlocked', lambda a, b: a['hid'] and b['hid'])):
        key = 'hcl' if k == 'hclBothUnlocked' else k
        d = [(1 if A[s][key] else 0, 1 if B[s][key] else 0) for s in S if sel(A[s], B[s])]
        if not d: continue
        diff = [x - y for x, y in d]; m = mean(diff)
        se = math.sqrt(sum((v - m) ** 2 for v in diff) / max(1, len(diff) - 1) / len(diff)) if len(diff) > 1 else None
        out[k] = {'n': len(d), 'a': R4(mean([x for x, _ in d])), 'b': R4(mean([y for _, y in d])), 'diff': R4(m), 'se': R4(se),
                  'aOnly': sum(1 for x, y in d if x and not y), 'bOnly': sum(1 for x, y in d if y and not x)}
    per = {}
    for h, nm in HC.items():
        d = [(1 if A[s]['hcl'] else 0, 1 if B[s]['hcl'] else 0) for s in S if A[s]['hid'] and B[s]['hid'] and A[s].get('hcBoss') == h]
        if d: per[nm] = {'n': len(d), 'a': R4(mean([x for x, _ in d])), 'b': R4(mean([y for _, y in d])), 'aOnly': sum(1 for x, y in d if x and not y), 'bOnly': sum(1 for x, y in d if y and not x)}
    out['hcPerCoreBothUnlocked'] = per
    return out


# ------------------------------------------------------------------ report
def pct(x, d=1):
    return '—' if x is None else f'{100 * x:.{d}f}%'


def report(S, names):
    L = []
    w = lambda s='': L.append(s)
    cols = ' | '.join(names)
    w(f'| | {cols} |'); w('|---' * (len(names) + 1) + '|')
    row = lambda label, f: w(f'| {label} | ' + ' | '.join(f(S[nm]) for nm in names) + ' |')
    # errors: games that did not finish; then games that finished but the engine reported an error in (a strategy exception
    # it caught leaves that prep to the engine: the seat is made Ready as it stands), counted in the rates — they should be 0
    row('games (errors / engine errors)', lambda s: f"{s['n']} ({s['err']} / {s.get('errorGames', 0)})")
    for lab, key in (('FA 通关', 'faClear'), ('FA 前阵亡', 'dead'), ('FA 失败', 'faLost'), ('HC 解锁', 'hcUnlocked'), ('FA 胜但未达 HC 门槛', 'faWonNotEligible'),
                     ('HC 通关（全部局）', 'hcClear'), ('HC 通关（已解锁）', 'hcClearOfUnlocked')):
        row(lab, lambda s, key=key: pct(s['outcome'][key]))
    row('HC 通关 95% CI', lambda s: f"{pct(s['outcome']['hcClearCI'][0])}–{pct(s['outcome']['hcClearCI'][1])}")
    row('hidSum 均值 / 中位', lambda s: f"{s['outcome']['hidSum'][0]:.0f} / {s['outcome']['hidSum'][1]:.0f}" if s['outcome']['hidSum'][0] is not None else '—')
    row('FA 时 LP 均值', lambda s: f"{s['lpAtFA']:.2f}" if s['lpAtFA'] is not None else '—')
    row('FA 中损失 LP（均值 / 有损失局）', lambda s: f"{s['faLpLoss'][0]:.2f} / {pct(s['faLpLoss'][1])}" if s['faLpLoss'][0] is not None else '—')
    w(); w('自然隐藏核心（每局自己抽到的）：已解锁局的通关率（抽到 / 解锁 / 通关）'); w()
    w(f'| 核心 | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for nm in HC.values():
        row(nm, lambda s, nm=nm: f"{pct(s['hc'][nm]['clearOfUnlocked'])} ({s['hc'][nm]['drew']}/{s['hc'][nm]['unlocked']}/{s['hc'][nm]['cleared']})")
    row('六核均值（已解锁）', lambda s: pct(s['hcSixMeanOfUnlocked'], 2))
    row('六核均值（抽到即计）', lambda s: pct(s['hcSixMeanOfDrew'], 2))
    row('正式测试六核均值（分支，全部局）', lambda s: pct(s['six']['hcMeanAll'], 2) if s.get('six') else '—')
    w(); w('阵亡回合分布（局数）'); w()
    rr = sorted({int(r) for s in S.values() for r in s['deathRound']})
    w(f'| 回合 | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for r in rr: row(str(r), lambda s, r=r: str(s['deathRound'].get(r, s['deathRound'].get(str(r), 0))))
    w(); w('每回合：存活局数 / 休整开始时 LP 均值 / 该回合平均损失 LP / 损失 LP 的局占比'); w()
    w(f'| 回合 | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for r in range(1, 16):
        row(str(r), lambda s, r=r: (lambda v: '—' if not v else f"{v[0]} / {v[1]:.2f} / {'—' if v[2] is None else f'{v[2]:.3f}'} / {pct(v[3])}")(s['lp'].get(str(r))))
    w(); w('击杀用时（游戏内秒）：均值 / 10%·25%·50%·75%·90% 分位'); w()
    w(f'| | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for lab, key in (('FA', 'fa'), ('HC', 'hc')):
        row(lab, lambda s, key=key: (lambda v: '—' if not v else f"{v['mean']:.1f} / " + '·'.join(f'{x:.1f}' for x in v['q']))(s['kill'][key]))
    for nm in HC.values():
        row(f'HC {nm}', lambda s, nm=nm: (lambda v: '—' if not v else f"{v['mean']:.1f} / " + '·'.join(f'{x:.1f}' for x in v['q']))(s['killPerCore'][nm]))
    w(); w('击杀用时分布（击杀局占比，FA / HC）'); w()
    hb = None
    for s in S.values():
        if (s['kill'].get('fa') or {}).get('hist'): hb = list(s['kill']['fa']['hist']); break
    if hb:
        w(f'| 秒 | {cols} |'); w('|---' * (len(names) + 1) + '|')
        for b in hb:
            row(b, lambda s, b=b: ' / '.join(pct((s['kill'].get(k) or {}).get('hist', {}).get(b)) for k in ('fa', 'hc')))
    w(); w('核心组（网络自选）'); w()
    w(f'| | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for lab, f in (('保留莱塔尼亚', lambda c: pct(c['keepLethania'])), ('保留萨尔贡', lambda c: pct(c['keepSargon'])), ('|Δvalue| 均值', lambda c: f"{c['dv']:.3f}" if c['dv'] is not None else '—'),
                   ('HC 通关（保留莱塔尼亚，已解锁）', lambda c: f"{pct(c['hcClearKeepL'][1])} (n={c['hcClearKeepL'][0]})"), ('HC 通关（无莱塔尼亚，已解锁）', lambda c: f"{pct(c['hcClearNoL'][1])} (n={c['hcClearNoL'][0]})")):
        row(lab, lambda s, f=f: f(s['core']) if s.get('core') else '—')
    w(); w('最终阵容羁绊（激活局占比 / 平均人数 / 平均层数）'); w()
    bn = []
    for s in S.values():
        for b in (s.get('bonds') or {}).get('b', {}):
            if b not in bn: bn.append(b)
    w(f'| 羁绊 | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for b in bn[:16]:
        row(b, lambda s, b=b: (lambda v: '—' if not v else f"{pct(v[0])} / {v[1]:.2f} / {v[2]:.0f}")((s.get('bonds') or {}).get('b', {}).get(b)))
    w(); w('主核心 / 常见构筑'); w()
    for nm in names:
        b = S[nm].get('bonds') or {}
        w(f"- {nm}: 核心 " + '，'.join(f'{k} {pct(v)}' for k, v in (b.get('core') or {}).items()) + '；构筑 ' + '；'.join(f'{k} {pct(v)}' for k, v in (b.get('build') or [])[:6]))
    w(); w('选择自编')
    for nm in names:
        d = S[nm].get('diy') or {}
        w(f"- {nm}: 不带 {pct(d.get('none'))}；" + '，'.join(f'{k} {pct(v)}' for k, v in (d.get('op') or {}).items()))
    w(); w('FA 领袖（到达 FA 的局数 / FA 通关率）'); w()
    bs = sorted({b for s in S.values() for b in s['faByLeader']})
    w(f'| 领袖 | {cols} |'); w('|---' * (len(names) + 1) + '|')
    for b in bs: row(b, lambda s, b=b: (lambda v: '—' if not v else f"{v[0]} / {pct(v[1])}")(s['faByLeader'].get(b)))
    return '\n'.join(L)


if __name__ == '__main__':
    args = sys.argv[1:]
    src = [('upeval', args[0])]; md = js = None
    i = 1
    while i < len(args):
        if args[i] == '--ref': lab, p = args[i + 1].split('=', 1); src.append((lab, p)); i += 2
        elif args[i] == '--md': md = args[i + 1]; i += 2
        elif args[i] == '--json': js = args[i + 1]; i += 2
        elif args[i] == '--label': src[0] = (args[i + 1], src[0][1]); i += 2
        else: raise SystemExit(f'unknown argument {args[i]}')
    DT = ES.Data()
    S = {}; GS = {}
    for lab, p in src:
        G, bad = from_upeval(p) if os.path.exists(os.path.join(p, 'games.jsonl')) else from_rust(p)
        S[lab] = stats(G, bad, DT); GS[lab] = G
    txt = report(S, [l for l, _ in src])
    a0 = src[0][0]
    PR = {lab: paired(GS[a0], GS[lab]) for lab, _ in src[1:]}
    if PR:
        L = ['', f'同种子配对（{a0} − 参照；每局的地图 / 领袖 / 隐藏核心 / 禁用由种子决定，两边一致）', '']
        L.append('| 参照 | 共同种子 | FA 通关 差 ± SE | 阵亡 差 ± SE | HC 通关（全部局）差 ± SE | HC 通关（两边都解锁）差 ± SE |'); L.append('|---|---|---|---|---|---|')
        f = lambda v: '—' if not v else f"{100 * v['a']:.1f} vs {100 * v['b']:.1f} → {100 * v['diff']:+.1f} ± {100 * (v['se'] or 0):.1f}（{v['aOnly']}:{v['bOnly']}）"
        for lab, p in PR.items(): L.append(f"| {lab} | {p['n']}（设置一致 {p['sameSetup']}） | {f(p.get('win'))} | {f(p.get('dead'))} | {f(p.get('hcl'))} | {f(p.get('hclBothUnlocked'))} |")
        for lab, p in PR.items():
            L.append(''); L.append(f'{lab}：两边都解锁时各隐藏核心（{a0} vs 参照，仅{a0}通关 : 仅参照通关）')
            L.append('- ' + '；'.join(f"{nm} {100 * v['a']:.1f} vs {100 * v['b']:.1f}（{v['aOnly']}:{v['bOnly']}，n={v['n']}）" for nm, v in p['hcPerCoreBothUnlocked'].items()))
        txt += '\n' + '\n'.join(L)
        S['_paired'] = PR
    if js: json.dump(S, open(js, 'w'), ensure_ascii=False, indent=1)
    if md: open(md, 'w').write(txt + '\n')
    print(txt)
