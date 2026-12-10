"""Statistics of one formal-test run (formal_test.sh, README.md): one JSON object on stdout.

python3 formal_stats.py <run dir>        (ECON_VERSION / ECON_REAL_TB_* as the run; needs numpy for the operator rates)

The run plays every hidden core from the Hidden Core round's start (SH_HC_BRANCH, all six): a game that reached that round has six
outcomes, its own (games[].real) and five branches (games[].br.x[].real, each the whole match's record as if that had been its
hidden core). Keys:
  n, err                 games without / with an error
  o                      eval_stats.outcome of the games' own path (the hidden core each game drew)
  hc6                    per hidden core (Chinese name): [games that reached it, clear rate, mean kill s (cleared), mean leader
                         share depleted (failed)]
  k6                     games that reached the round by hidden cores cleared, 0..6 → share; all6 = share clearing all six;
                         hcMean = mean clear over the six (the expected clear of a uniform hidden core) over the games that reached
                         it; hcMeanAll = the same over every game (0 for one that did not reach it)
  core                   SH_CORE_CHOICE=model: kept group has 莱塔尼亚 / 萨尔贡 (share), mean |Δvalue|, hcMean by kept 莱塔尼亚 or not
  bans                   share of games with each bond banned; hcMean by 莱塔尼亚 banned / not and by key non-core bans banned
  medic                  per hidden core: clear rate by medics on the board as it fought (0, 1, 2, 3+): [share of outcomes, clear]
  bd, op, lay, rd        eval_stats bonds14 (the final lineup, games' own path), operators (pick rates), layers, per round
"""
import sys, os, json, collections, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import eval_stats as ES  # noqa: E402

HC = {"boss_8": "胄", "boss_9": "铳", "boss_10": "管", "boss_14": "械", "boss_15": "茧", "boss_16": "鳍"}
KEY_NONCORE = ["arcaneShip", "preciShip", "visiShip", "miraShip", "docShip", "skillfulShip"]
R3 = lambda x: None if x is None else round(float(x), 4)
mean = lambda v: sum(v) / len(v) if v else None


def outcomes(g):
    """[(hidden core, real)] of a game that reached the Hidden Core round: its own and its branches'"""
    r = g.get('real') or {}
    if not r.get('hid'): return []
    return [(r.get('hcBoss'), r)] + [(x['hc'], x.get('real') or {}) for x in (g.get('br') or {}).get('x', [])]


def stats(d):
    h = json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))
    allg = h.get('games') or []
    G = [g for g in allg if not g.get('err')]
    DT = ES.Data()
    chess = ES._list(json.load(open(os.path.join(ES.ver.data_dir(), 'chess.json'), encoding='utf-8')))
    medic = {c['chessId'] for c in chess if c.get('profession') == 'MEDIC'}
    out = {'n': len(G), 'err': len(allg) - len(G), 'o': ES.outcome(G)}
    per = {k: {'n': 0, 'c': 0, 'sec': [], 'left': []} for k in HC}
    k6 = collections.Counter(); hm = []; six = 0; med = {k: collections.defaultdict(lambda: [0, 0]) for k in HC}
    for g in G:
        oc = outcomes(g)
        if not oc: continue
        six += len(oc) == 6
        c = 0
        for hc, x in oc:
            if hc not in per: continue
            p = per[hc]; p['n'] += 1
            if x.get('hcl'): p['c'] += 1; c += 1; p['sec'].append(x.get('hcSec'))
            else: p['left'].append(x.get('hc'))
            nm = min(3, sum(1 for b in ((x.get('lend') or {}).get('board') or []) if b[0] in medic))
            med[hc][nm][0] += 1; med[hc][nm][1] += 1 if x.get('hcl') else 0
        k6[c] += 1; hm.append(c / len(oc))
    reach = sum(k6.values())
    out['hc6'] = {HC[k]: [p['n'], R3(p['c'] / max(1, p['n'])), R3(mean([s for s in p['sec'] if s is not None])), R3(mean([s for s in p['left'] if s is not None]))] for k, p in per.items()}
    out['k6'] = {str(k): R3(k6[k] / max(1, reach)) for k in range(7)}
    out['all6'] = R3(k6[6] / max(1, reach)); out['reach'] = reach; out['six'] = six
    out['hcMean'] = R3(mean(hm)); out['hcMeanAll'] = R3(sum(hm) / max(1, len(G)))
    out['medic'] = {HC[k]: {str(m): [R3(v[0] / max(1, per[k]['n'])), R3(v[1] / max(1, v[0]))] for m, v in sorted(med[k].items())} for k in HC}
    # the game's mean over the six by a predicate (games that reached the round)
    def hm_by(f):
        v = [sum(1 for _, x in outcomes(g) if x.get('hcl')) / len(outcomes(g)) for g in G if outcomes(g) and f(g)]
        return [len(v), R3(mean(v))]
    cores = [(g, g['real']['core']) for g in G if (g.get('real') or {}).get('core')]
    if cores:
        kept = lambda c: c['groups'][c['pick']]
        out['core'] = {'n': len(cores), 'pick1': R3(mean([c['pick'] for _, c in cores])),
                       'keepLethania': R3(mean([1.0 if 'lethaniaShip' in kept(c) else 0.0 for _, c in cores])),
                       'keepSargon': R3(mean([1.0 if 'sargonShip' in kept(c) else 0.0 for _, c in cores])),
                       'dv': R3(mean([abs(c['v'][1] - c['v'][0]) for _, c in cores])),
                       'hcMeanKeepL': hm_by(lambda g: 'lethaniaShip' in kept(g['real']['core'])),
                       'hcMeanNoL': hm_by(lambda g: 'lethaniaShip' not in kept(g['real']['core']))}
    bans = [set(g['real'].get('bans') or []) for g in G]
    if any(bans):
        ids = sorted({b for s in bans for b in s})
        out['bans'] = {'rate': {DT.BN.get(b, b): R3(mean([1.0 if b in s else 0.0 for s in bans])) for b in ids},
                       'hcMeanLethBanned': hm_by(lambda g: 'lethaniaShip' in (g['real'].get('bans') or [])),
                       'hcMeanLethOpen': hm_by(lambda g: 'lethaniaShip' not in (g['real'].get('bans') or [])),
                       'byKeyNonCore': {str(k): hm_by(lambda g, k=k: sum(b in (g['real'].get('bans') or []) for b in KEY_NONCORE) == k) for k in range(7)}}
    L14 = [x for x in (ES.l14_of(g) for g in G) if x]
    LE = [x for x in ((g.get('real') or {}).get('lend') for g in G) if x]
    for k, f in (('bd', lambda: ES.bonds14(LE, DT)), ('op', lambda: ES.operators(d, G, DT, L14)), ('lay', lambda: ES.layers(G)), ('rd', lambda: ES.rounds(G))):
        try: out[k] = f()
        except Exception as e: out[k + 'Err'] = f'{type(e).__name__}: {e}'[:300]
    return out


if __name__ == '__main__':
    print(json.dumps(stats(sys.argv[1].rstrip('/')), ensure_ascii=False, separators=(',', ':')))
