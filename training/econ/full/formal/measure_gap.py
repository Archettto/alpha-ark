"""Placement gap from ECON_GEN_MEASURE logs (stronghold-rs teach::gen_measure; plan step 1, 2026-12-13): the board the generator
gave (cur) against the best of its K samples picked on other seeds (best), both measured on the same Sm seeds.

python3 measure_gap.py <A.measure.jsonl> [B.measure.jsonl …]   → a readable summary per file

Leader rows: res = [progress, kill, seconds, layers, temp layers]; normal rows: [LP lost, leaks, battle layers, kills, temp layers].
"""
import sys, json, collections, statistics as st

HC = {"boss_8": "胄", "boss_9": "铳", "boss_10": "管", "boss_14": "械", "boss_15": "茧", "boss_16": "鳍"}


def col(row, j):
    return st.mean(r[j] for r in row['res'])


def mse(d):
    return (st.mean(d), (st.stdev(d) / len(d) ** 0.5) if len(d) > 1 else 0.0)


def summary(path):
    L = [json.loads(l) for l in open(path)]
    L = [x for x in L if x.get('cur') and x.get('bestM')]
    out = []
    games = len({x['seed'] for x in L})
    out.append(f"{path}: {len(L)} preps, {games} games")
    # leader fights
    for kind, label in (('fa', '突袭'), ('hc', '隐藏核心')):
        rows = [x for x in L if x['kind'] == kind]
        if not rows: continue
        groups = [('全部', rows)] + ([(HC.get(b, b), [x for x in rows if x['boss'] == b]) for b in HC] if kind == 'hc' else [])
        for name, R in groups:
            if not R: continue
            kc = [col(x['cur'], 1) for x in R]; kb = [col(x['bestM'], 1) for x in R]
            d, se = mse([b - c for b, c in zip(kb, kc)])
            ch = sum(1 for x in R if x['best'] != 0) / len(R)
            pc = [col(x['cur'], 0) for x in R]; pb = [col(x['bestM'], 0) for x in R]
            out.append(f"  {label} {name}: n {len(R)}  击杀率 现在 {100*st.mean(kc):.1f}% → 挑出 {100*st.mean(kb):.1f}%  差 {100*d:+.2f} ± {100*se:.2f}  "
                       f"进度 {st.mean(pc):.3f} → {st.mean(pb):.3f}  换了站位 {100*ch:.0f}%")
    # normal rounds
    R = [x for x in L if x['kind'] == 'normal']
    if R:
        lc = [col(x['cur'], 0) for x in R]; lb = [col(x['bestM'], 0) for x in R]
        d, se = mse([b - c for b, c in zip(lb, lc)])
        yc = [col(x['cur'], 2) + col(x['cur'], 4) for x in R]; yb = [col(x['bestM'], 2) + col(x['bestM'], 4) for x in R]
        dy, sy = mse([b - c for b, c in zip(yb, yc)])
        ch = sum(1 for x in R if x['best'] != 0) / len(R)
        out.append(f"  普通回合: n {len(R)}  每回合掉血 现在 {st.mean(lc):.3f} → 挑出 {st.mean(lb):.3f}  差 {d:+.3f} ± {se:.3f}  "
                   f"战斗加层 {st.mean(yc):.1f} → {st.mean(yb):.1f} ({dy:+.1f} ± {sy:.1f})  换了站位 {100*ch:.0f}%")
        by = collections.defaultdict(list)
        for x, c, b in zip(R, lc, lb): by[x['r']].append((c, b))
        out.append("  普通回合按回合（现在 → 挑出 的每回合掉血）: " + "  ".join(f"R{r} {st.mean(c for c, _ in v):.2f}→{st.mean(b for _, b in v):.2f}" for r, v in sorted(by.items())))
    return "\n".join(out)


if __name__ == '__main__':
    for p in sys.argv[1:]: print(summary(p))
