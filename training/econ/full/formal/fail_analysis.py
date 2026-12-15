"""Failure analysis of one formal-test group (plan 0a, 2026-12-12): where the 六核平均 points go and what the failed games have in
common, from the run's games.json (outcomes) and SH_DETAIL's detail.jsonl (each round as fought; normal rounds with their leaks).

python3 fail_analysis.py <run dir> [more run dirs …]   → one JSON object per run dir on stdout (a list if several)

Classes (each game's own path; a game that did not reach the Hidden Core round loses all six cores):
  dead     died before the Final Assault          fa_lost  lost the Final Assault       no_trig  won it, Hidden Core not triggered
  hc:<核>  reached the Hidden Core round, lost that core's fight (each core 1/6 of the game)
Points are 六核平均 points (100 / games per game, 100 / (6 · games) per core outcome).

For each class: a breakdown (death rounds and the leaks of the last three rounds; the trigger's missing condition; the leader fight's
time and depletion) and the features that go with failing. A feature's "excess" is the failures above what its holders would have at
the others' failure rate, n_X · (fail|X − fail|¬X), in points. Correlation only: a feature can stand for something else (a weak board
has both few layers and a low shop level), so the families are listed separately and overlap. adjPts = the same excess within layer quintiles (games of like layers compared), a
check of what is left beyond board strength.
"""
import sys, os, json, gzip, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import eval_stats as ES  # noqa: E402

HC = {"boss_8": "胄", "boss_9": "铳", "boss_10": "管", "boss_14": "械", "boss_15": "茧", "boss_16": "鳍"}
CORE_BONDS = ["yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip", "siracusaShip", "kazimierzShip", "ursusShip",
              "iberiaShip", "lethaniaShip"]
TRIGGER_LAYERS, TRIGGER_LP = 350, 1
# solo leader fights: the countdown is 120 s, then the team LP drains 1 per second (bossRounds.js, bossOvertimeDrainPerSec)
LEVEL_TIME, START_LP = 120, 18
LP_BAND = lambda lp: '≤5' if lp <= 5 else '6–10' if lp <= 10 else '11–15' if lp <= 15 else '16–17' if lp <= 17 else '18'


def load_data():
    dd = ES.ver.data_dir()
    C = json.load(open(os.path.join(dd, 'chess.json'), encoding='utf-8'))
    B = json.load(open(os.path.join(dd, 'bonds.json'), encoding='utf-8'))
    E = json.load(open(os.path.join(dd, 'enemies.json'), encoding='utf-8'))
    return C, B, E


def opened(p):
    return gzip.open(p, 'rt', encoding='utf-8') if p.endswith('.gz') else open(p, encoding='utf-8')


def first(d, *names):
    for n in names:
        p = os.path.join(d, n)
        if os.path.exists(p): return p
    raise FileNotFoundError(f"{d}: none of {names}")


class Feat:
    """the features of one round record (as its fight starts)"""
    def __init__(self, C, B):
        self.C, self.B = C, B

    def ops(self, pieces, board=True):
        out = []
        for p in pieces:
            c = self.C.get(p[0])
            if c is None: continue
            out.append((p[0], c, bool(p[1]), p[5] if board else p[2]))
        return out

    def of(self, rec):
        b = self.ops(rec.get('board') or [])
        h = self.ops(rec.get('hand') or [], board=False)
        prof = lambda c: c.get('profession') or ('DIY' if c.get('isDiy') else None)
        bonds = rec.get('bonds') or {}
        act = {k: v for k, v in bonds.items() if v[1] and v[1] > 0}
        f = {
            'medics': sum(1 for _, c, _, _ in b if prof(c) == 'MEDIC'),
            'melee': sum(1 for _, c, _, _ in b if c.get('position') == 'MELEE'),
            'block': sum((c.get('stats') or {}).get('blockCnt', 0) for _, c, _, _ in b if c.get('position') == 'MELEE'),
            'ops': len(b),
            'empty': (rec.get('deploy') or [0, 0])[1] - (rec.get('deploy') or [0, 0])[0],
            'golden': sum(1 for _, _, gd, _ in b if gd),
            't6': sum(1 for _, c, _, _ in b if c.get('tier') == 6),
            't5up': sum(1 for _, c, _, _ in b if (c.get('tier') or 0) >= 5),
            'items': sum(len(it) for _, _, _, it in b),
            'hand_ops': len(h),
            'hand_med': sum(1 for _, c, _, _ in h if prof(c) == 'MEDIC'),
            'lvl': rec.get('lvl'),
            'lp': rec.get('lp'),
            'layers': sum(v[2] for v in act.values() if isinstance(v[2], (int, float))),
            'core_bonds': sum(1 for k in act if k in CORE_BONDS),
        }
        f['_bonds'] = set(act)
        f['_ops'] = {c.get('name') or n for n, c, _, _ in b}
        return f


# numeric features: (key, label, direction) — direction '<' tests "value ≤ t", '>' tests "value ≥ t"
NUM = [('medics', '上场治疗数', '<'), ('melee', '上场近战数', '<'), ('block', '近战阻挡总数', '<'), ('ops', '上场人数', '<'),
       ('empty', '空着的部署位', '>'), ('golden', '金卡（三合一）数', '<'), ('t6', '6 阶干员数', '<'), ('t5up', '5 阶以上干员数', '<'),
       ('items', '装备数', '<'), ('hand_ops', '整备区干员数', '<'), ('hand_med', '整备区治疗数', '<'), ('lvl', '商店等级', '<'),
       ('lp', '生命值', '<'), ('layers', '层数总和', '<'), ('core_bonds', '激活的核心盟约数', '<')]


def excess_table(rows, w, min_share=0.15, top=None, num=None, min_share_set=0.05):
    """rows: [(features, failed)]; the features' excess failures in points (weight w per failure), best threshold per feature"""
    n = len(rows)
    if not n: return []
    nf = sum(1 for _, x in rows if x)
    out = []
    # strata: layer quintiles (a board-strength proxy); adjPts = the same excess within strata, summed (layers' own row: none)
    lay = sorted(r[0]['layers'] for r in rows)
    cuts = [lay[min(n - 1, int(q * n))] for q in (0.2, 0.4, 0.6, 0.8)]
    strat = [sum(1 for c in cuts if r[0]['layers'] > c) for r in rows]

    def adj(mask):
        tot = 0.0
        for s in range(5):
            idx = [i for i in range(n) if strat[i] == s]
            a = [i for i in idx if mask[i]]; b = [i for i in idx if not mask[i]]
            if not a or not b: continue
            fa = sum(1 for i in a if rows[i][1]) / len(a); fb = sum(1 for i in b if rows[i][1]) / len(b)
            tot += len(a) * (fa - fb)
        return tot

    def cell(mask, label, fam, ms=min_share):
        n1 = sum(1 for m in mask if m)
        if n1 < max(5, ms * n) or n - n1 < max(5, ms * n): return None
        f1 = sum(1 for m, (_, x) in zip(mask, rows) if m and x) / n1
        f0 = sum(1 for m, (_, x) in zip(mask, rows) if not m and x) / (n - n1)
        ex = n1 * (f1 - f0)
        return {'f': label, 'fam': fam, 'share': round(n1 / n, 4), 'failX': round(f1, 4), 'failNot': round(f0, 4),
                'inFails': round(sum(1 for m, (_, x) in zip(mask, rows) if m and x) / max(1, nf), 4), 'pts': round(ex * w, 3),
                'adjPts': None if fam == 'layers' else round(adj(mask) * w, 3)}

    for k, lab, dr in (num or NUM):
        vals = sorted({r[0][k] for r in rows if r[0].get(k) is not None})
        best = None
        for t in vals:
            mask = [(r[0][k] is not None and (r[0][k] <= t if dr == '<' else r[0][k] >= t)) for r in rows]
            c = cell(mask, f"{lab} {'≤' if dr == '<' else '≥'} {t:g}", k)
            if c and (best is None or c['pts'] > best['pts']): best = c
        if best and best['pts'] > 0: out.append(best)
    # bonds and operators: missing one that the others have
    for fam, key, lab in (('bond', '_bonds', '没有盟约'), ('op', '_ops', '没有干员')):
        cnt = collections.Counter(x for r in rows for x in r[0][key])
        for x, m in cnt.items():
            if m < min_share_set * n: continue
            c = cell([x not in r[0][key] for r in rows], f"{lab} {x}", fam, min_share_set)
            if c and c['pts'] > 0: out.append(c)
    out.sort(key=lambda c: -c['pts'])
    return out[:top] if top else out


def analyse(d, C, B, E):
    h = json.load(opened(first(d, 'games.json', 'games.json.gz')))
    games = {g['seed']: g for g in (h.get('games') if isinstance(h, dict) else h) if not g.get('err')}
    det = {}
    with opened(first(d, 'detail.jsonl', 'detail.jsonl.gz')) as f:
        for line in f:
            x = json.loads(line)
            det[x['seed']] = x
    # FA_BOND=<bondId>:<0|1>: only the games whose bond is inactive (0) / active (1) at the latest of rounds ≤ 14 as fought
    fb = os.environ.get('FA_BOND')
    if fb:
        bid, want = fb.split(':')
        def has(x):
            rr = [r for r in x['rounds'] if r['r'] <= 14]
            b = (rr[-1].get('bonds') or {}).get(bid) if rr else None
            return bool(b and b[1] and b[1] > 0)
        games = {s: g for s, g in games.items() if s in det and has(det[s]) == (want == '1')}
    F = Feat(C, B)
    bname = lambda k: (B.get(k) or {}).get('name', k)
    N = len(games)
    W, W6 = 100.0 / N, 100.0 / (6 * N)
    cls = collections.Counter()
    dead_r = collections.Counter()
    leak_dead = collections.Counter(); leak_dead_lp = collections.Counter(); leak_surv = collections.Counter()
    surv_rounds = collections.Counter()
    pre_dead = []      # (features at R10, died before the FA) for the games alive at R10's prep
    fa_rows, nt_rows = [], []
    notrig = collections.Counter()
    hc_rows = {k: [] for k in HC}
    hc_fail = {k: {'sec': [], 'share': []} for k in HC}
    hc_win = {k: {'sec': []} for k in HC}
    lost_dead = collections.Counter(); lost_surv = collections.Counter(); n_surv = 0
    lp_all = collections.Counter(); lp_enemy = collections.Counter(); lp_tag = collections.Counter()
    missing = 0
    ename = lambda k: (E.get(k) or {}).get('name', k)
    erank = lambda k: (E.get(k) or {}).get('rank', '?')
    efly = lambda k: bool((E.get(k) or {}).get('isFlyEnemy'))
    for s, g in games.items():
        x = det.get(s)
        if x is None: missing += 1; continue
        real = g.get('real') or {}
        rs = {r['r']: r for r in x['rounds']}
        if 10 in rs: pre_dead.append((F.of(rs[10]), bool(real.get('dead'))))
        for r, v in rs.items():   # every game: LP lost per round and by the leaking enemy (the round's loss shared over its leaks)
            if r > 13 or v.get('lpAfter') is None: continue
            loss = max(0.0, (v.get('lp') or 0) - v['lpAfter']); lp_all[r] += loss
            lk = ((v.get('fight') or {}).get('leaked') or [])
            for e, boss in lk:
                tag = ('首领' if boss or erank(e) == 'BOSS' else '精英' if erank(e) == 'ELITE' else '普通') + ('·飞行' if efly(e) else '')
                lp_enemy[(tag, ename(e))] += loss / len(lk); lp_tag[tag] += loss / len(lk)
        tgt = lost_dead if real.get('dead') else lost_surv
        if not real.get('dead'): n_surv += 1
        for r, v in rs.items():
            if r <= 13 and v.get('lpAfter') is not None: tgt[r] += max(0.0, (v.get('lp') or 0) - v['lpAfter'])
        if real.get('dead'):
            cls['dead'] += 1
            rd = max(r for r, v in rs.items() if v.get('lpAfter') is not None and v['lpAfter'] <= 0) if any(
                v.get('lpAfter') is not None and v['lpAfter'] <= 0 for v in rs.values()) else max(rs)
            dead_r[rd] += 1
            for r in range(rd - 2, rd + 1):
                v = rs.get(r)
                if not v: continue
                lk = ((v.get('fight') or {}).get('leaked') or [])
                loss = max(0.0, (v.get('lp') or 0) - (v.get('lpAfter') or 0))
                for e, boss in lk:
                    tag = ('首领' if boss or erank(e) == 'BOSS' else '精英' if erank(e) == 'ELITE' else '普通') + ('·飞行' if efly(e) else '')
                    leak_dead[(tag, ename(e))] += 1
                    leak_dead_lp[tag] += loss / len(lk)
            continue
        # survivors: the leaks of rounds 11-13 (the deaths' usual window), per game-round
        for r in (11, 12, 13):
            v = rs.get(r)
            if not v: continue
            surv_rounds[r] += 1
            for e, boss in ((v.get('fight') or {}).get('leaked') or []):
                tag = ('首领' if boss or erank(e) == 'BOSS' else '精英' if erank(e) == 'ELITE' else '普通') + ('·飞行' if efly(e) else '')
                leak_surv[tag] += 1
        r14 = rs.get(14)
        if r14 is None: missing += 1; continue
        f14 = F.of(r14)
        fa_rows.append((f14, not real.get('win')))
        if not real.get('win'):
            cls['fa_lost'] += 1; continue
        trig = bool(real.get('hid'))
        nt_rows.append((f14, not trig))
        if not trig:
            cls['no_trig'] += 1
            la, lpa = r14.get('layersAfter'), r14.get('lpAfter')
            why = []
            if la is not None and la < TRIGGER_LAYERS: why.append('层数不足')
            if lpa is not None and lpa <= TRIGGER_LP: why.append('生命值≤1')
            notrig['+'.join(why) or '其他'] += 1
            continue
        # the six outcomes: the own core (rounds r15) and the branches
        outs = [(real.get('hcBoss'), bool(real.get('hcl')), rs.get(15))]
        brd = {b['hc']: b for b in x.get('br') or []}
        for y in (g.get('br') or {}).get('x', []):
            b = brd.get(y['hc'])
            outs.append((y['hc'], bool((y.get('real') or {}).get('hcl')), (b['rounds'][-1] if b and b.get('rounds') else None)))
        for hc, ok, rec in outs:
            if hc not in HC or rec is None: continue
            f = F.of(rec)
            f['r14_hand_med'] = f14['hand_med']; f['r14_hand_ops'] = f14['hand_ops']
            hc_rows[hc].append((f, not ok))
            fi = rec.get('fight') or {}
            if ok: hc_win[hc]['sec'].append(fi.get('sec'))
            else:
                cls['hc:' + HC[hc]] += 1
                hc_fail[hc]['sec'].append(fi.get('sec')); hc_fail[hc]['share'].append(fi.get('share'))
                sec, sh, lp = fi.get('sec'), fi.get('share'), rec.get('lp')
                if sec is not None and lp is not None:
                    ot = abs(sec - (LEVEL_TIME + lp)) <= 1.5
                    hc_fail[hc].setdefault('ot', []).append(ot)
                    # time to empty the pool at the fight's mean rate, vs the time LP 18 would have given
                    need = sec / sh if sh and sh > 0 else float('inf')
                    hc_fail[hc].setdefault('lp18', []).append(ot and need <= LEVEL_TIME + START_LP)
    pts = {k: round(v * (W6 if k.startswith('hc:') else W), 3) for k, v in cls.items()}
    out = {'dir': d, 'n': N, 'missing': missing, 'hcMeanAll': round(100 - sum(pts.values()), 3), 'lost': pts, 'counts': dict(cls)}
    # dead: rounds, leak sources, features at R10
    nd = sum(dead_r.values())
    tot_lp = sum(leak_dead_lp.values())
    out['dead'] = {
        'rounds': {str(r): [c, round(c * W, 3)] for r, c in sorted(dead_r.items())},
        'lpBySource': {k: round(v / max(1e-9, tot_lp), 4) for k, v in leak_dead_lp.most_common()},
        'topLeakers': [[t, nm, c] for (t, nm), c in leak_dead.most_common(12)],
        'survLeaksPerRound': {k: round(v / max(1, sum(surv_rounds.values())), 4) for k, v in leak_surv.most_common()},
        'deadLeaksPerRound': round(sum(leak_dead.values()) / max(1, 3 * nd), 3),
        'atR10': excess_table(pre_dead, W, top=12),
        'lpLostByRound': {str(r): [round(lost_dead[r] / max(1, nd), 2), round(lost_surv[r] / max(1, n_surv), 3)] for r in range(1, 14)},
    }
    tl = sum(lp_all.values())
    out['lp'] = {'perGame': round(tl / N, 3), 'byRound': {str(r): round(lp_all[r] / N, 3) for r in range(1, 14)},
                 'byTag': {k: round(v / max(1e-9, tl), 4) for k, v in lp_tag.most_common()},
                 'topEnemies': [[t, nm, round(v / max(1e-9, tl), 4)] for (t, nm), v in lp_enemy.most_common(15)]}
    out['fa_lost'] = {'features': excess_table(fa_rows, W, top=12)}
    out['no_trig'] = {'why': dict(notrig), 'features': excess_table(nt_rows, W, top=12)}
    NUM_HC = NUM + [('r14_hand_med', '第14回合整备区治疗数', '<'), ('r14_hand_ops', '第14回合整备区干员数', '<')]
    hcs = {}
    for k, rows in hc_rows.items():
        tab = excess_table(rows, W6, top=12, num=NUM_HC)
        fs = [v for v in hc_fail[k]['sec'] if v is not None]; sh = [v for v in hc_fail[k]['share'] if v is not None]
        ws = [v for v in hc_win[k]['sec'] if v is not None]
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else None
        hcs[HC[k]] = {'n': len(rows), 'clear': round(1 - sum(1 for _, x in rows if x) / max(1, len(rows)), 4),
                      'lostPts': pts.get('hc:' + HC[k], 0), 'failSec': [q(fs, .1), q(fs, .5), q(fs, .9), max(fs) if fs else None],
                      'failShare': [q(sh, .1), q(sh, .5), q(sh, .9)], 'winSec': [q(ws, .5), q(ws, .9), max(ws) if ws else None],
                      'byLp': {b: [len(v), round(sum(v) / max(1, len(v)), 4)] for b, v in
                               ((b, [x for f, x in rows if LP_BAND(f['lp']) == b]) for b in ('≤5', '6–10', '11–15', '16–17', '18'))},
                      'overtime': round(sum(hc_fail[k].get('ot', [])) / max(1, len(hc_fail[k].get('ot', []))), 4),
                      'lp18': [sum(hc_fail[k].get('lp18', [])), round(sum(hc_fail[k].get('lp18', [])) * W6, 3)],
                      'medics': {str(m): [sum(1 for f, _ in rows if min(3, f['medics']) == m),
                                          round(sum(1 for f, x in rows if min(3, f['medics']) == m and not x) / max(1, sum(1 for f, _ in rows if min(3, f['medics']) == m)), 4)] for m in range(4)},
                      'features': tab}
    out['hc'] = hcs
    return out


if __name__ == '__main__':
    C, B, E = load_data()
    res = [analyse(d, C, B, E) for d in sys.argv[1:]]
    print(json.dumps(res[0] if len(res) == 1 else res, ensure_ascii=False))
