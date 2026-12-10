"""Total layers the fight starts with, per round, from eval_stats.py lines (rd.lay: [n, mean, p10, p30, p50, p70, p90] per round
1–15; sh_env 0285406+ with ECON_LINEUP14=1): one panel per run with its 10 / 30 / 50 / 70 / 90 % lines (the reference run's
dashed in gray behind), and a last panel with each run's quantiles minus the reference's.
python3 plot_layers.py <label>=<eval_stats .json> [...] --ref <label> --out <png> [--title <text>]
(the quantiles are over the games that reach that fight: survivors only, so a run that loses more weak games early looks
higher later)"""
import json, sys
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ('PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei'):
    if any(f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams['font.family'] = [f, 'DejaVu Sans']; break
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': 0.8,
                     'font.size': 10})

opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
runs = [(l, json.load(open(p, encoding='utf-8'))) for l, p in (a.split('=', 1) for a in sys.argv[1:] if '=' in a and not a.startswith('--'))]
runs = [(l, d) for l, d in runs if (d.get('rd') or {}).get('lay')]
if not runs: raise SystemExit('no run has rd.lay (needs sh_env 0285406+ with ECON_LINEUP14=1)')
REF = opt('--ref', runs[0][0]); OUT = opt('--out', 'layers.png'); TITLE = opt('--title')
ref = dict(runs).get(REF)
QI = [(2, '10%'), (3, '30%'), (4, '50%'), (5, '70%'), (6, '90%')]
QC = {'10%': '#9dc8f7', '30%': '#519ced', '50%': '#1757ac', '70%': '#519ced', '90%': '#9dc8f7'}   # ordinal blue, median darkest
SER = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']   # categorical slots, fixed order
XT = list(range(1, 16)); XL = [str(r) for r in range(1, 16)]; XLAB = '回合（14 = 决战，15 = 隐藏核心）'


def series(d, i):
    lay = d['rd']['lay']
    xs = [r for r in XT if r <= len(lay) and lay[r - 1]]
    return xs, [lay[r - 1][i] for r in xs]


n = len(runs) + (1 if ref is not None and len(runs) > 1 else 0)
nc = min(3, n); nr = (n + nc - 1) // nc
fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.6 * nr), squeeze=False, sharey=False)
ymax = max(v[6] for _, d in runs for v in d['rd']['lay'] if v) * 1.04
for k, (l, d) in enumerate(runs):
    ax = axs[k // nc][k % nc]
    if ref is not None and l != REF:
        for i, q in QI:
            xs, ys = series(ref, i); ax.plot(xs, ys, color='#b0b0b0', lw=1.0, ls=(0, (3, 2)), zorder=1)
    for i, q in QI:
        xs, ys = series(d, i)
        ax.plot(xs, ys, color=QC[q], lw=2.2 if q == '50%' else 1.4, zorder=3, solid_capstyle='round')
        ax.annotate(f'{q} {ys[-1]:.0f}', (xs[-1], ys[-1]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color='#444444')
    lay = d['rd']['lay']
    n14 = lay[13][0] if len(lay) > 13 and lay[13] else 0
    ax.set_title(f'{l}（打到决战 {n14} 局）', fontsize=10.5, loc='left', color='#191919')
    ax.set_xticks(XT); ax.set_xticklabels(XL, fontsize=8); ax.set_xlim(0.6, 16.6); ax.set_ylim(0, ymax)
    if k % nc == 0: ax.set_ylabel('激活盟约总层数（开战时）')
    if k // nc == nr - 1 or k + nc >= n: ax.set_xlabel(XLAB, fontsize=8.5, color='#666666')
if ref is not None and len(runs) > 1:
    ax = axs[(n - 1) // nc][(n - 1) % nc]
    ax.axhline(0, color='#999999', lw=0.8)
    for j, (l, d) in enumerate([x for x in runs if x[0] != REF]):
        c = SER[j % len(SER)]
        for i, q in QI:
            if q not in ('10%', '50%', '90%'): continue
            xs, ys = series(d, i); xr, yr = series(ref, i); R = dict(zip(xr, yr))
            pts = [(x, y - R[x]) for x, y in zip(xs, ys) if x in R]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2.0 if q == '50%' else 1.0,
                    ls='-' if q == '50%' else ((0, (1, 1.5)) if q == '10%' else (0, (4, 2))), label=f'{l} {q}' if q == '50%' else None)
    ax.set_title(f'与 {REF} 的差（实线中位数，点线 10%，虚线 90%）', fontsize=10.5, loc='left')
    ax.set_xticks(XT); ax.set_xticklabels(XL, fontsize=8); ax.set_xlim(0.6, 15.4)
    ax.set_xlabel(XLAB, fontsize=8.5, color='#666666'); ax.set_ylabel('层数差')
    ax.legend(fontsize=8, frameon=False, loc='upper left')
for k in range(n, nr * nc): axs[k // nc][k % nc].axis('off')
if TITLE: fig.suptitle(TITLE, x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT)
