"""Compact statistics of one economy evaluation (env_full.mjs or the Rust sh_env, ECON_REAL=1 policy mode): one JSON line on
stdout, for ppo_full.py's ECON_EVAL_STATS=1 hook (appended to <run>_ppo/eval_stats.jsonl after every eval) and
plot_eval_stats.py. Robust to missing fields: a section whose input is absent is left out, a section that fails is replaced by
"<key>Err": <message> (the line is still printed).
python3 eval_stats.py <eval dir> <iteration>        (ECON_VERSION / ECON_REAL_TB_* as the run; needs numpy for "op")

Line format (rates are shares of games 0–1, rounded; names are the game's Chinese names):
  it, n (games without error), err, ver (ECON_VERSION tag), tb (time-bonus mode)
  o    outcome: R / med (real_reward.py, with the configured time bonus), tb (mean bonus), dead / fa / hid / hcl (death before
       the Final Assault, FA cleared, Hidden Core reached, HC cleared), faP / hcP (mean share of the leader pool depleted),
       surv (normal rounds survived), faT / hcT [mean, median] kill seconds of the cleared fights that carry them, faTn / hcTn
  rd   per round 1–14, games alive at the prep (from real.lp [round, LP, shop level, fielded, cap(, layers)]): al (share alive),
       lp / lvl / fld / cap (means over the games alive); with sh_env's sixth column (ECON_LINEUP14=1, stronghold-rs
       0285406+), lay per round 1–15: the active bonds' layers the round's fight starts with, over the games that reach that
       fight, [n, mean, p10, p30, p50, p70, p90] (15 = the Hidden Core, with the Final Assault's layer gains)
  lay  real.hidSum (the layers the Final Assault starts with + its fight's layer gains; games that reached it): [mean, median,
       share ≥ 350, games]
  op   operators (normal + elite merged by name; a 自选 piece by the operator it was brought as): name → [抓取率 = preps
       bought / preps a BUY candidate offered it, share of games that bought it, offered preps per game(, share of R14 boards it
       is on, when l14 exists)]
  diy  选择自编: n (games with a record), t5 / t6 [share bringing 0, 1, 2], none (brought nothing), op {"<tier>|name|S<k>":
       share of games}, dr (mean pool draws of a brought piece per game, by source key)
  pk   ECON_GEN / ECON_PICK picks: n, chg (changed), app (applied), fb (fallbacks), err, src {source: count}, fbr {reason: count}
  bd   from the R14 lineup (games.json real.l14 or l14, ECON_LINEUP14=1; absent until the env writes it): n (games with it),
       b {bond name → [active share, mean members when active, mean layers when active, share of all layers]}, lay [mean,
       median, share ≥ 350] (summed layers of active bonds), core {main core bond → share}, build [[core + top-2 add-ons,
       share]] (top 10, lineup_bonds.build), mo (变形同构体 on the boards: g share of games with one, c copies per game, new /
       dup / none / two: pieces whose 同构体 grants a new bond / a bond the piece already has / has no partner / is doubled)"""
import sys, os, json, collections, statistics, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util as _ilu
_vs = _ilu.spec_from_file_location('econ_version', os.path.join(os.path.dirname(HERE), 'version.py')); ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(ver)
import real_reward as RR

R3 = lambda x: None if x is None else round(float(x), 3)
mean = lambda v: sum(v) / len(v) if v else None
med = lambda v: statistics.median(v) if v else None
ROUNDS = 14


def _list(x):
    return x if isinstance(x, list) else list(x.values())


class Data:
    """the version's names: chess / bonds / items / 自选 operators (each optional)"""
    def __init__(self):
        D = ver.data_dir()
        ld = lambda f: _list(json.load(open(os.path.join(D, f), encoding='utf-8')))
        try: chess = ld('chess.json')
        except OSError: chess = []
        try: bonds = ld('bonds.json')
        except OSError: bonds = []
        try: items = ld('items.json')
        except OSError: items = []
        self.NAME = {c['chessId']: c.get('name', c['chessId']) for c in chess}
        self.CBONDS = {c['chessId']: set(c.get('bonds') or []) for c in chess}
        self.BN = {b['bondId']: b.get('name', b['bondId']) for b in bonds}
        self.CORE = {b['bondId'] for b in bonds if b.get('isCore')}
        self.MORPH = {i['id'] for i in items if i.get('canGiveBond')}
        self.GIVE = {i['id']: i['giveBondId'] for i in items if i.get('giveBondId')}
        try:
            self.OPS = json.load(open(os.path.join(D, 'backups.json'), encoding='utf-8'))['diy']['operators']
        except (OSError, KeyError, ValueError):
            self.OPS = {}
        try:
            self.VOC = json.load(open(ver.econ_path('full/vocab.json'), encoding='utf-8'))
        except (OSError, ValueError):
            self.VOC = None

    def op(self, charId):
        return (self.OPS.get(charId) or {}).get('name') or self.NAME.get(charId) or charId


def outcome(G):
    rl = [g['real'] for g in G if g.get('real')]
    if not rl: return None
    s = RR.summary(G)
    o = {'R': R3(s['R']), 'med': R3(s['median']), 'dead': R3(s['dead']), 'fa': R3(s['faWin']), 'hid': R3(s['hidden']), 'hcl': R3(s['hcClear']),
         'faP': R3(s['fa']), 'hcP': R3(s['hc']), 'surv': R3(s['survRounds']), 'tb': R3(mean([RR.time_bonus(x) for x in rl])) if RR.TB_ON else 0.0}
    for k, w in (('fa', 'win'), ('hc', 'hcl')):
        t = [x[k + 'Sec'] for x in rl if x.get(w) and x.get(k + 'Sec') is not None]
        o[k + 'T'] = [R3(mean(t)), R3(med(t))] if t else None; o[k + 'Tn'] = len(t)
    return o


def rounds(G):
    rl = [g['real'] for g in G if g.get('real') and g['real'].get('lp')]
    if not rl: return None
    acc = {k: [[] for _ in range(ROUNDS)] for k in ('lp', 'lvl', 'fld', 'cap')}
    for x in rl:
        for t in x['lp']:
            r = int(t[0])
            if not 1 <= r <= ROUNDS: continue
            for j, k in enumerate(('lp', 'lvl', 'fld', 'cap')):
                if len(t) > j + 1 and t[j + 1] is not None: acc[k][r - 1].append(t[j + 1])
    out = {'al': [R3(len(v) / len(rl)) for v in acc['lp']]}
    for k, v in acc.items(): out[k] = [R3(mean(c)) if c else None for c in v]
    lay = [[] for _ in range(ROUNDS + 1)]
    for x in rl:
        for t in x['lp']:
            r = int(t[0])
            if 1 <= r <= ROUNDS + 1 and len(t) > 5 and t[5] is not None: lay[r - 1].append(t[5])
    if any(lay):
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]   # the p-quantile (lower), as numpy's 'lower' method
        out['lay'] = [[len(v), R3(mean(v)), *[R3(q(v, p)) for p in (0.1, 0.3, 0.5, 0.7, 0.9)]] if v else None for v in lay]
    return out


def layers(G):
    h = [g['real']['hidSum'] for g in G if g.get('real') and g['real'].get('hidSum') is not None and not g['real'].get('dead')]   # games that reached the FA
    if not h: return None
    return [R3(mean(h)), R3(med(h)), R3(sum(1 for x in h if x >= 350) / len(h)), len(h)]


def l14_of(g):
    return g.get('l14') or (g.get('real') or {}).get('l14')


def operators(d, G, DT, L14):
    """抓取率 per operator from the step arrays (as lineup_bonds.py: a prep counts once per operator)"""
    import numpy as np
    if DT.VOC is None: return None
    rf = lambda f, t: np.fromfile(os.path.join(d, f), t)
    for f in ('kc.i32', 'a.i16', 'ct.u8', 'cA.u16', 'round.i16'):
        if not os.path.exists(os.path.join(d, f)): return None
    kc, a, ct, cA, rd = rf('kc.i32', np.int32).astype(np.int64), rf('a.i16', np.int16).astype(np.int64), rf('ct.u8', np.uint8), rf('cA.u16', np.uint16).astype(np.int32), rf('round.i16', np.int16).astype(np.int64)
    N = len(kc)
    if N == 0: return None
    if kc.sum() != len(ct) or len(a) != N or len(cA) != len(ct) or len(rd) != N: raise ValueError(f'step arrays do not match: {N} steps, {kc.sum()} candidates by kc, {len(ct)} in ct')
    BUY = DT.VOC['types'].index('BUY')
    voc = DT.VOC['chess']
    names = []; nidx = {}
    def ni(nm):
        if nm not in nidx: nidx[nm] = len(names); names.append(nm)
        return nidx[nm]
    vid2n = np.full(len(voc) + 1, -1, np.int32); isdiy = np.zeros(len(voc) + 1, bool)
    for i, c in enumerate(voc):
        if '_diy' in c: isdiy[i + 1] = True
        else: vid2n[i + 1] = ni(DT.NAME.get(c, c))
    sg = np.full(N, -1, np.int64)                                   # step → game (per step: small)
    gdiy = {}                                                       # game → {slot base: operator name}
    for gi, g in enumerate(G):
        s, n = g.get('start', 0), g.get('n', 0)
        if n: sg[s:s + n] = gi
        for p in ((g.get('diy') or {}).get('picks') or []):
            if len(p) > 4 and isinstance(p[4], str): gdiy.setdefault(gi, {})[p[4].rsplit('_', 1)[0]] = DT.op(p[1])
    cA = np.minimum(cA, len(voc))
    off = np.cumsum(kc) - kc
    cs = np.repeat(np.arange(N, dtype=np.int32), kc)                # candidate → step (int32: the candidate arrays are the big ones)
    cn = vid2n[cA]
    dr = np.where(isdiy[cA] & (cA > 0))[0]
    for j in dr.tolist():                                           # a brought 自选 piece: the operator it was brought as
        gi = int(sg[cs[j]]); base = voc[cA[j] - 1].rsplit('_', 1)[0]
        cn[j] = ni(gdiy.get(gi, {}).get(base, '甄选干员'))
    NN = len(names)
    offm = (ct == BUY) & (cA > 0) & (cn >= 0) & (sg[cs] >= 0)
    key = lambda gs, rs, ns: (gs * 32 + np.clip(rs, 0, 31)) * NN + ns.astype(np.int64)
    ko = np.unique(key(sg[cs[offm]], rd[cs[offm]], cn[offm]))
    ok = (a >= 0) & (a < kc) & (sg >= 0)
    ch = (off + np.clip(a, 0, None))[ok]
    chm = (ct[ch] == BUY) & (cA[ch] > 0) & (cn[ch] >= 0)
    ch = ch[chm]; st = cs[ch]
    kb = np.unique(key(sg[st], rd[st], cn[ch]))
    gb = np.unique(sg[st] * NN + cn[ch].astype(np.int64))
    offered = np.bincount(ko % NN, minlength=NN); bought = np.bincount(kb % NN, minlength=NN); games = np.bincount(gb % NN, minlength=NN)
    ng = len(G)
    field = collections.Counter()                                   # R14 boards it is on (a 自选 piece as its operator)
    for gi, g in enumerate(G):
        x = l14_of(g)
        if not x: continue
        dm = gdiy.get(gi, {})
        for nm in {dm.get(p[0].rsplit('_', 1)[0]) or DT.NAME.get(p[0], p[0]) if '_diy' in p[0] else DT.NAME.get(p[0], p[0]) for p in x.get('board') or []}: field[nm] += 1
    out = {}
    for i, nm in enumerate(names):
        if not offered[i] and not games[i] and not field[nm]: continue
        v = [R3(bought[i] / offered[i]) if offered[i] else None, R3(games[i] / ng), R3(offered[i] / ng)]
        if L14: v.append(R3(field[nm] / len(L14)))
        out[nm] = v
    for nm in field:
        if nm not in out: out[nm] = [None, 0.0, 0.0, R3(field[nm] / len(L14))]
    return out


def diy(G, DT):
    P = [(g['diy'].get('picks') or []) for g in G if g.get('diy') and g['diy'].get('picks') is not None]
    if not P: return None
    n = len(P)
    out = {'n': n, 'none': R3(sum(1 for p in P if not p) / n)}
    for t in (5, 6):
        c = collections.Counter(min(2, sum(1 for x in p if x[0] == t)) for p in P)
        out[f't{t}'] = [R3(c[k] / n) for k in range(3)]
    ops = collections.Counter()
    for p in P:
        for x in {(x[0], DT.op(x[1]), (x[2] if isinstance(x[2], int) else 0) + 1) for x in p}: ops[f'{x[0]}|{x[1]}|S{x[2]}'] += 1
    out['op'] = {k: R3(v / n) for k, v in sorted(ops.items(), key=lambda t: -t[1])}
    dr = collections.Counter()
    for g in G:
        for k, v in ((g.get('diy') or {}).get('draws') or {}).items():
            if isinstance(v, (int, float)): dr[str(k)] += v
    if dr: out['dr'] = {k: R3(v / n) for k, v in sorted(dr.items())}
    return out


def picks(G):
    P = [p for g in G for p in ((g.get('real') or {}).get('picks') or []) if isinstance(p, list) and len(p) >= 2]
    if not P: return None
    out = {'n': len(P), 'chg': sum(1 for p in P if p[1] == 1), 'app': sum(1 for p in P if len(p) > 2 and p[2] == 1),
           'fb': sum(1 for p in P if p[1] >= 0 and len(p) > 6 and p[6]), 'err': sum(1 for p in P if p[1] == -1)}
    src = collections.Counter(str(p[5]) for p in P if p[1] >= 0 and len(p) > 5 and p[5] is not None)
    if src: out['src'] = dict(src.most_common(6))
    fbr = collections.Counter(str(p[6])[:60] for p in P if p[1] >= 0 and len(p) > 6 and p[6])
    if fbr: out['fbr'] = dict(fbr.most_common(5))
    return out


def build(x, DT):
    """lineup_bonds.build: the main core bond (most layers) + the top-2 add-on bonds by layers"""
    c = [(v[2], v[0], b) for b, v in x.items() if b in DT.CORE and v[1] > 0]; core = max(c)[2] if c else None
    ad = sorted(((v[2], b) for b, v in x.items() if b not in DT.CORE and v[1] > 0 and v[2] > 0), reverse=True)[:2]
    return DT.BN.get(core, '无'), ' + '.join([DT.BN.get(core, '无')] + [DT.BN.get(b, b) for _, b in sorted(ad, key=lambda t: t[1])])


def bonds14(L14, DT):
    n = len(L14)
    if not n: return None
    B = [{b: v for b, v in (x.get('bonds') or {}).items() if isinstance(v, list) and len(v) >= 3} for x in L14]
    tot = sum(v[2] for x in B for v in x.values() if v[1] > 0)
    out = {'n': n, 'b': {}}
    for b in sorted({b for x in B for b in x}):
        act = [x[b] for x in B if b in x and x[b][1] > 0]
        if not act: continue
        out['b'][DT.BN.get(b, b)] = [R3(len(act) / n), R3(mean([v[0] for v in act])), R3(mean([v[2] for v in act])), R3(sum(v[2] for v in act) / max(1, tot))]
    out['b'] = dict(sorted(out['b'].items(), key=lambda t: -t[1][0]))
    lay = [sum(v[2] for v in x.values() if v[1] > 0) for x in B]
    out['lay'] = [R3(mean(lay)), R3(med(lay)), R3(sum(1 for v in lay if v >= 350) / n)]
    bl = [build(x, DT) for x in B]
    out['core'] = {k: R3(v / n) for k, v in collections.Counter(c for c, _ in bl).most_common()}
    out['build'] = [[k, R3(v / n)] for k, v in collections.Counter(b for _, b in bl).most_common(10)]
    mo = collections.Counter(); gm = 0
    for x in L14:
        had = False
        for p in x.get('board') or []:
            its = p[1] if len(p) > 1 and isinstance(p[1], list) else []
            m = sum(1 for i in its if i in DT.MORPH)
            if not m: continue
            had = True; mo['c'] += m
            give = {DT.GIVE[i] for i in its if i not in DT.MORPH and i in DT.GIVE}
            own = DT.CBONDS.get(p[0], set())
            mo['none' if not give and m < 2 else 'two' if not give else 'new' if give - own else 'dup'] += 1
        gm += had
    out['mo'] = {'g': R3(gm / n), 'c': R3(mo['c'] / n), **{k: mo[k] for k in ('new', 'dup', 'none', 'two')}}
    return out


def stats(d, it):
    h = json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))
    allg = h.get('games') or []
    G = [g for g in allg if not g.get('err')]
    out = {'it': it, 'n': len(G), 'err': len(allg) - len(G), 'ver': ver.TAG, 'tb': RR.TB_DESC}
    DT = None
    try: DT = Data()
    except Exception as e: out['dataErr'] = str(e)[:200]
    L14 = [x for x in (l14_of(g) for g in G) if x]
    LE = [x for x in ((g.get('real') or {}).get('lend') for g in G) if x]   # the final lineup (ECON_LINEUP14=1): after the Hidden Core
    secs = [('o', lambda: outcome(G)), ('rd', lambda: rounds(G)), ('lay', lambda: layers(G)), ('pk', lambda: picks(G))]
    if DT is not None:
        secs += [('op', lambda: operators(d, G, DT, L14)), ('diy', lambda: diy(G, DT)), ('bd', lambda: bonds14(L14, DT)), ('bdE', lambda: bonds14(LE, DT))]
    for k, f in secs:
        try:
            v = f()
            if v is not None: out[k] = v
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            out[k + 'Err'] = f'{type(e).__name__}: {e} (line {tb[-1].lineno if tb else "?"})'[:300]
    return out


if __name__ == '__main__':
    if len(sys.argv) < 3: raise SystemExit('python3 eval_stats.py <eval dir> <iteration>')
    print(json.dumps(stats(sys.argv[1].rstrip('/'), int(sys.argv[2])), ensure_ascii=False, separators=(',', ':')))
