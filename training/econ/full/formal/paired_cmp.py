"""Paired comparison of formal runs on the same seeds: 六核平均 per game (0 when the Hidden Core round was not reached), deaths,
FA wins, 茧 clears, and the LP left at the Final Assault (real.lp rows when present).

python3 paired_cmp.py <base run dir> <run dir> [more run dirs …]   (run dir = <tag>/<group>/run with games.json[.gz])
"""
import sys, json, gzip, os, statistics as st


def load(d):
    p = os.path.join(d, 'games.json'); p = p if os.path.exists(p) else p + '.gz'
    G = json.load(gzip.open(p) if p.endswith('.gz') else open(p)); G = G['games'] if isinstance(G, dict) else G
    out = {}
    for g in G:
        if g.get('err'): continue
        r = g.get('real') or {}
        oc = ([(r.get('hcBoss'), r.get('hcl'))] + [(x['hc'], (x.get('real') or {}).get('hcl')) for x in (g.get('br') or {}).get('x', [])]) if r.get('hid') else []
        hm = sum(1 for _, v in oc if v) / len(oc) if oc else 0.0
        cocoon = [bool(v) for b, v in oc if b == 'boss_15']
        out[g['seed']] = dict(hm=hm, dead=bool(r.get('dead')), fa=bool(r.get('win')), coc=cocoon[0] if cocoon else None)
    return out


def ms(d): return st.mean(d), (st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0)


base = load(sys.argv[1])
for d in sys.argv[2:]:
    x = load(d); s = [k for k in x if k in base]
    dh = ms([x[k]['hm'] - base[k]['hm'] for k in s])
    dd = ms([x[k]['dead'] - base[k]['dead'] for k in s])
    cs = [k for k in s if x[k]['coc'] is not None and base[k]['coc'] is not None]
    dc = ms([x[k]['coc'] - base[k]['coc'] for k in cs]) if cs else (float('nan'), 0)
    print(f"{d}: n {len(s)}  六核平均 {100*st.mean(base[k]['hm'] for k in s):.2f} → {100*st.mean(x[k]['hm'] for k in s):.2f}  "
          f"差 {100*dh[0]:+.2f} ± {100*dh[1]:.2f}  阵亡 {100*dd[0]:+.2f} ± {100*dd[1]:.2f}  茧 {100*dc[0]:+.1f} ± {100*dc[1]:.1f} (n {len(cs)})")
