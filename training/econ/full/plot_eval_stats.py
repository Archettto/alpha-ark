"""Charts of an economy run's per-evaluation statistics (eval_stats.py lines, ECON_EVAL_STATS=1) over the iterations.
uv run --with matplotlib python plot_eval_stats.py <run>_ppo/eval_stats.jsonl <out dir>
PNG files (one per topic; the x axis is the PPO iteration, the init model's line is iteration -1; a repeated iteration keeps
its last line): outcome, reward, kill_time, layers, builds, bonds, operators, diy, shop_level, fielded, morph (and picks when
the run logged ECON_GEN / ECON_PICK picks). Chinese labels when a CJK font is installed (PingFang SC on the Mac, Noto Sans
CJK / WenQuanYi on Linux), else English (the game's operator / bond names stay Chinese); ECON_PLOT_LANG=en forces English. A chart whose data is absent (e.g.
the R14 bond section before the env writes l14) is skipped with one line on stderr."""
import sys, os, json, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# ---- style (the dataviz skill's reference palette, light mode) ----
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
OTHER = '#b4b2a9'
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0'
CJK = next((f for f in ('PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'STHeiti', 'Songti SC', 'Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC',
                        'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei', 'Microsoft YaHei', 'SimHei', 'Arial Unicode MS')
            if f in {x.name for x in fm.fontManager.ttflist}), None)
ZH = CJK is not None and os.environ.get('ECON_PLOT_LANG', 'zh') != 'en'   # ECON_PLOT_LANG=en: English labels anyway
plt.rcParams.update({'font.family': [CJK, 'DejaVu Sans'] if CJK else ['DejaVu Sans'], 'axes.unicode_minus': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.titlecolor': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'font.size': 9, 'axes.titlesize': 10, 'lines.linewidth': 1.8, 'axes.prop_cycle': matplotlib.cycler(color=SERIES)})
T = lambda zh, en: zh if ZH else en


def load(p):
    by = {}
    for ln in open(p, encoding='utf-8'):
        ln = ln.strip()
        if not ln.startswith('{'): continue
        try: d = json.loads(ln)
        except ValueError: continue
        if isinstance(d.get('it'), int): by[d['it']] = d
    return [by[k] for k in sorted(by)]


def get(d, *ks):
    for k in ks:
        if isinstance(d, dict): d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int): d = d[k] if -len(d) <= k < len(d) else None
        else: return None
    return d


def series(L, *ks):
    xs, ys = [], []
    for d in L:
        v = get(d, *ks)
        if isinstance(v, (int, float)): xs.append(d['it']); ys.append(v)
    return xs, ys


def line(ax, L, ks, label, color, ls='-'):
    xs, ys = series(L, *ks)
    if not xs: return False
    ax.plot(xs, ys, ls, color=color, label=label, marker='o' if len(xs) <= 40 else None, markersize=4)
    return True


def fig(n=1, ncols=None, w=6.4, h=3.6, title=None, sharey=False):
    ncols = ncols or n; nrows = (n + ncols - 1) // ncols
    f, axs = plt.subplots(nrows, ncols, figsize=(w * ncols if n > 1 else w, h * nrows), squeeze=False, sharey=sharey)
    if title: f.suptitle(title, fontsize=11, color=INK, x=0.01, ha='left')
    for ax in axs.flat[n:]: ax.set_visible(False)
    return f, list(axs.flat[:n])


def finish(f, axs, out, name, legend=True):
    for ax in axs:
        ax.set_xlabel(T('迭代', 'iteration'))
        if legend and ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8, loc='best')
    save(f, out, name)


def save(f, out, name):
    for ax in f.axes: ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    f.tight_layout(); p = os.path.join(out, name + '.png'); f.savefig(p, dpi=130); plt.close(f); print(p)


def pct(ax): ax.set_ylim(-0.02, 1.02); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def ranked_keys(L, sec, score, n):
    """keys of a dict section, ranked by score(value) in the last line that has it; consistent colours = this order"""
    last = next((get(d, *sec) for d in reversed(L) if isinstance(get(d, *sec), dict)), None)
    if not last: return []
    return [k for k, v in sorted(last.items(), key=lambda t: -score(t[1]))][:n]


# ---- charts ----
def outcome(L, out):
    f, (ax,) = fig(title=T('结局比例（评估局）', 'Outcome rates (eval games)'))
    for i, (k, zh, en) in enumerate((('dead', '突袭前阵亡', 'dead before FA'), ('fa', '突袭通过', 'FA cleared'), ('hid', '进入核心', 'HC reached'), ('hcl', '打穿核心', 'HC cleared'))):
        line(ax, L, ('o', k), T(zh, en), SERIES[i])
    pct(ax); finish(f, [ax], out, 'outcome')


def reward(L, out):
    f, (a, b) = fig(2, title=T('奖励 R（real_reward，含时间奖励）', 'Reward R (real_reward, incl. time bonus)'))
    line(a, L, ('o', 'R'), T('均值', 'mean'), SERIES[0]); line(a, L, ('o', 'med'), T('中位数', 'median'), SERIES[1], '--'); a.set_title('R')
    line(b, L, ('o', 'tb'), T('时间奖励均值', 'mean time bonus'), SERIES[2]); b.set_title(T('时间奖励（每局平均）', 'time bonus (per game)'))
    finish(f, [a, b], out, 'reward')


def kill_time(L, out):
    f, (ax,) = fig(title=T('领袖击杀用时（已通过的局，游戏内秒）', 'Leader kill time (cleared fights, in-game s)'))
    ok = line(ax, L, ('o', 'faT', 0), T('突袭 均值', 'FA mean'), SERIES[0]); line(ax, L, ('o', 'faT', 1), T('突袭 中位', 'FA median'), SERIES[0], '--')
    ok |= line(ax, L, ('o', 'hcT', 0), T('核心 均值', 'HC mean'), SERIES[1]); line(ax, L, ('o', 'hcT', 1), T('核心 中位', 'HC median'), SERIES[1], '--')
    if not ok: plt.close(f); return skip('kill_time', 'no kill times (o.faT / o.hcT)')
    ax.set_ylabel(T('秒', 's')); finish(f, [ax], out, 'kill_time')


def layers(L, out):
    f, (a, b) = fig(2, title=T('突袭休整期结束时的总层数', 'Total layers at the end of the Final Assault prep'))
    line(a, L, ('lay', 0), T('hidSum 均值', 'hidSum mean'), SERIES[0]); line(a, L, ('lay', 1), T('hidSum 中位', 'hidSum median'), SERIES[0], '--')
    line(a, L, ('bd', 'lay', 0), T('盟约层数和 均值（l14）', 'bond layer sum mean (l14)'), SERIES[1]); a.set_title(T('层数', 'layers'))
    line(b, L, ('lay', 2), 'hidSum ≥ 350', SERIES[0]); line(b, L, ('bd', 'lay', 2), T('l14 ≥ 350', 'l14 ≥ 350'), SERIES[1])
    pct(b); b.set_title(T('≥ 350 的局（核心单人门槛）', 'share ≥ 350 (Hidden Core bar)'))
    finish(f, [a, b], out, 'layers')


def stack(ax, L, sec, n=7):
    keys = ranked_keys(L, sec, lambda v: v, n)
    if not keys: return False
    LL = [d for d in L if isinstance(get(d, *sec), dict)]; xs = [d['it'] for d in LL]
    ys = [[get(d, *sec).get(k, 0) or 0 for d in LL] for k in keys]
    rest = [max(0.0, 1 - sum(y[i] for y in ys)) for i in range(len(LL))]
    cols = SERIES[:len(keys)] + [OTHER]
    if len(xs) == 1: xs = [xs[0] - 0.5, xs[0] + 0.5]; ys = [y * 2 for y in ys]; rest = rest * 2
    ax.stackplot(xs, *ys, rest, labels=keys + [T('其他', 'other')], colors=cols, edgecolor=SURF, linewidth=1)
    pct(ax); ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    return True


def builds(L, out):
    f, (a, b) = fig(2, w=6.0, h=3.8, title=T('流派占比（第 14 回合休整期结束，活着的局）', 'Build shares (end of the R14 prep, games alive)'))
    ok = stack(a, L, ('core',) if False else ('bd', 'core')); a.set_title(T('主核心盟约', 'main core bond'))
    LB = [dict(d, _b={k: v for k, v in (get(d, 'bd', 'build') or [])}) for d in L if get(d, 'bd', 'build')]
    ok2 = stack(b, LB, ('_b',)); b.set_title(T('组合（核心 + 两个附加）', 'build (core + top-2 add-ons)'))
    if not ok and not ok2: plt.close(f); return skip('builds', 'no R14 lineup section (bd): the env must write real.l14 (ECON_LINEUP14=1)')
    for ax in (a, b): ax.set_xlabel(T('迭代', 'iteration'))
    save(f, out, 'builds')


def bonds(L, out):
    keys = ranked_keys(L, ('bd', 'b'), lambda v: v[0] or 0, 8)
    if not keys: return skip('bonds', 'no R14 lineup section (bd.b)')
    f, (a, b, c) = fig(3, ncols=3, w=4.6, h=3.8, title=T('盟约（第 14 回合，前 8 个，按最后一次激活率）', 'Bonds at R14 (top 8 by last active share)'))
    LL = [d for d in L if get(d, 'bd', 'b') is not None]; xs = [d['it'] for d in LL]
    mk = dict(marker='o' if len(xs) <= 40 else None, markersize=4)
    for i, k in enumerate(keys):   # a bond missing from a line was not active in any game: share 0, no mean layers
        v = [get(d, 'bd', 'b', k) for d in LL]
        a.plot(xs, [x[0] if x else 0 for x in v], color=SERIES[i], label=k, **mk)
        b.plot(xs, [x[2] if x else float('nan') for x in v], color=SERIES[i], label=k, **mk)
        c.plot(xs, [x[3] if x else 0 for x in v], color=SERIES[i], label=k, **mk)
    pct(a); pct(c); a.set_title(T('激活局占比', 'active share')); b.set_title(T('激活时平均层数', 'mean layers when active')); c.set_title(T('占全部层数', 'share of all layers'))
    for ax in (a, b): ax.set_xlabel(T('迭代', 'iteration'))
    c.set_xlabel(T('迭代', 'iteration')); c.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    save(f, out, 'bonds')


NEW_OPS = ['镜匠', '截云', '诗怀雅']


def operators(L, out):
    last = next((get(d, 'op') for d in reversed(L) if get(d, 'op')), None)
    if not last: return skip('operators', 'no operator section (op)')
    top = [k for k, v in sorted(last.items(), key=lambda t: -(t[1][0] or 0)) if v[0] is not None and (v[2] or 0) >= 0.3][:15]
    names = top + [k for k in NEW_OPS if k not in top]
    n = len(names); nc = 6
    f, axs = fig(n, ncols=nc, w=2.5, h=2.1, title=T('干员抓取率（最后一次评估抓取率前 15，商店每局至少出现 0.3 次；另加新干员）· 实线 抓取率 = 买的回合 / 出现的回合，虚线 买过的局',
                                                 'Operator pick rate (top 15 by last pick rate, offered ≥ 0.3 preps / game; + new operators) · solid: preps bought / offered, dashed: games that bought'), sharey=True)
    for ax, nm in zip(axs, names):
        line(ax, L, ('op', nm, 0), T('抓取率', 'pick rate'), SERIES[0]); line(ax, L, ('op', nm, 1), T('买过的局', 'games bought'), SERIES[1], '--')
        ax.set_title(nm + (T('（新）', ' (new)') if nm in NEW_OPS else ''), fontsize=9); pct(ax); ax.tick_params(labelsize=7)
    axs[0].legend(fontsize=7, loc='lower left')
    save(f, out, 'operators')


def diy(L, out):
    if not any(get(d, 'diy') for d in L): return skip('diy', 'no 选择自编 section (diy)')
    f, (a, b) = fig(2, title=T('选择自编：带人率', '自选 bring rates'))
    for i, (t, zh, en) in enumerate(((5, '5 阶带了至少 1 个', 'tier 5: ≥ 1 brought'), (6, '6 阶带了至少 1 个', 'tier 6: ≥ 1 brought'))):
        xs, ys = [], []
        for d in L:
            v = get(d, 'diy', f't{t}')
            if isinstance(v, list) and v and v[0] is not None: xs.append(d['it']); ys.append(1 - v[0])
        if xs: a.plot(xs, ys, color=SERIES[i], label=T(zh, en), marker='o' if len(xs) <= 40 else None, markersize=4)
    line(a, L, ('diy', 'none'), T('什么都没带', 'brought nothing'), SERIES[2], '--'); pct(a); a.set_title(T('按阶', 'by tier'))
    for i, k in enumerate(ranked_keys(L, ('diy', 'op'), lambda v: v or 0, 8)):
        line(b, L, ('diy', 'op', k), k.replace('|', ' '), SERIES[i])
    pct(b); b.set_title(T('按干员（阶 干员 技能）', 'by operator (tier, operator, skill)'))
    finish(f, [a, b], out, 'diy')


def shop_level(L, out):
    f, (ax,) = fig(title=T('调度中心等级（回合开始时活着的局，休整期结束时）', 'Shop level (games alive, end of the prep)'))
    if not [line(ax, L, ('rd', 'lvl', r - 1), T(f'第 {r} 回合', f'round {r}'), SERIES[i]) for i, r in enumerate((3, 5, 8, 14))].count(True): plt.close(f); return skip('shop_level', 'no rd.lvl')
    finish(f, [ax], out, 'shop_level')


def fielded(L, out):
    f, (ax,) = fig(title=T('上场人数（回合开始时活着的局，休整期结束时）', 'Fielded operators (games alive, end of the prep)'))
    if not [line(ax, L, ('rd', 'fld', r - 1), T(f'第 {r} 回合', f'round {r}'), SERIES[i]) for i, r in enumerate((4, 5, 6))].count(True): plt.close(f); return skip('fielded', 'no rd.fld')
    finish(f, [ax], out, 'fielded')


def morph(L, out):
    LL = [d for d in L if get(d, 'bd', 'mo')]
    if not LL: return skip('morph', 'no R14 lineup section (bd.mo)')
    f, (a, b) = fig(2, title=T('变形同构体（第 14 回合棋盘上，活着的局）', '变形同构体 on the R14 boards (games alive)'))
    line(a, LL, ('bd', 'mo', 'g'), T('有同构体的局', 'games with one'), SERIES[0]); pct(a); a.set_title(T('棋盘上有同构体的局', 'games with one on the board'))
    cats = (('new', '给新盟约', 'new bond'), ('dup', '重复盟约（白配）', 'duplicate bond'), ('none', '没有搭档', 'no partner'), ('two', '同一干员两个', 'two on one piece'))
    xs = [d['it'] for d in LL]
    ys = [[(get(d, 'bd', 'mo', k) or 0) / max(1, get(d, 'bd', 'n') or 1) for d in LL] for k, _, _ in cats]
    if len(xs) == 1: xs = [xs[0] - 0.5, xs[0] + 0.5]; ys = [y * 2 for y in ys]
    b.stackplot(xs, *ys, labels=[T(z, e) for _, z, e in cats], colors=[SERIES[2], SERIES[3], OTHER, SERIES[7]], edgecolor=SURF, linewidth=1)
    b.set_ylim(bottom=0); b.set_title(T('带同构体的干员（每局个数），按效果', 'pieces carrying one (per game), by outcome'))
    b.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0)); b.set_xlabel(T('迭代', 'iteration'))
    finish(f, [a], out, 'morph')


def picks(L, out):
    LL = [d for d in L if get(d, 'pk', 'n')]
    if not LL: return
    f, (ax,) = fig(title=T('站位挑选（ECON_GEN / ECON_PICK）：占全部挑选', 'Placement picks (ECON_GEN / ECON_PICK): share of picks'))
    for i, (k, zh, en) in enumerate((('chg', '换了布局', 'changed'), ('app', '已应用', 'applied'), ('fb', '退回', 'fallback'), ('err', '出错', 'error'))):
        xs = [d['it'] for d in LL]; ys = [(get(d, 'pk', k) or 0) / d['pk']['n'] for d in LL]
        ax.plot(xs, ys, color=SERIES[i], ls='-' if i < 2 else '--', label=T(zh, en), marker='o' if len(xs) <= 40 else None, markersize=4)
    pct(ax); finish(f, [ax], out, 'picks')


def skip(name, why): print(f'skip {name}: {why}', file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv) < 3: raise SystemExit('plot_eval_stats.py <eval_stats.jsonl> <out dir>')
    L = load(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    if not L: raise SystemExit(f'{sys.argv[1]}: no lines')
    print(f'{len(L)} evaluations (iterations {L[0]["it"]}…{L[-1]["it"]}), font {CJK or "DejaVu Sans (English labels)"}', file=sys.stderr)
    for fn in (outcome, reward, kill_time, layers, builds, bonds, operators, diy, shop_level, fielded, morph, picks):
        try: fn(L, out)
        except Exception as e: print(f'{fn.__name__} failed: {type(e).__name__}: {e}', file=sys.stderr); plt.close('all')
    # the final lineup (bdE, real.lend: after the Hidden Core): the same bond / build / layer / 变形同构体 charts in <out>/final/
    LE = [dict(d, bd=d['bdE']) for d in L if d.get('bdE')]
    if LE:
        outE = os.path.join(out, 'final'); os.makedirs(outE, exist_ok=True)
        for fn in (layers, builds, bonds, morph):
            try: fn(LE, outE)
            except Exception as e: print(f'final {fn.__name__} failed: {type(e).__name__}: {e}', file=sys.stderr); plt.close('all')
    else: skip('final', 'no bdE (the env did not write real.lend)')
