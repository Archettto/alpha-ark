"""widget modules for the formal-test report (docs charts), rows from the stats JSON of the runs present (A, B, C):
python3 report_charts.py <out dir> <hc6|k6|keyban|ops|medic> → the module on stdout (TITLE=… overrides the chart's title)"""
import json, sys, os
D, which = sys.argv[1], sys.argv[2]
NAMES = {'A': 'A 自然 · 模型选组', 'B': 'B 关键盟约多禁 · 固定第一组', 'C': 'C 副盟约多禁 · 模型选组'}
T = [(k, json.load(open(f'{D}/{k}.json'))) for k in ('A', 'B', 'C') if os.path.exists(f'{D}/{k}.json')]
S = dict(T)
HCS = ['胄', '铳', '管', '械', '茧', '鳍']
js = lambda v: json.dumps(v, ensure_ascii=False).replace('"', "'")
P = lambda x: round(100 * x, 1)
COL = "const col = t => t === 'A' ? 'var(--cds-chart-muted)' : t === 'B' ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-categorical-2)'; "
title = lambda default: os.environ.get('TITLE') or default
head = lambda comp, rows, t, h, sub: (f"export default () => <claude.Visualize data-claude-component='{comp}' sources={{{{rows:{{kind:'data', data:" + js(rows) + "}}}>{({rows, datum}) => { " + COL,
    f"<svg viewBox='0 0 760 {h}' role='img' aria-label='{t}' fontSize='13'><text data-claude-text-id='title' x='20' y='28' fontSize='16' fill='var(--cds-text-primary)'>{t}</text><text data-claude-text-id='sub' x='20' y='50' fill='var(--cds-text-secondary)'>{sub}</text>")
legend = ("<g data-claude-anchor='legend'>{tests.map((t, j) => <g key={t}><circle cx={30 + j * 245} cy='72' r='6' fill={col(t)}/><text x={42 + j * 245} y='76' fill='var(--cds-text-secondary)'>{rows.find(r => r.t === t).test}</text></g>)}</g>")
tail = "</svg>; }}</claude.Visualize>;"
tests_js = "const tests = [...new Set(rows.map(r => r.t))]; "

if which == 'hc6':
    rows = [{'hc': h, 't': k, 'test': NAMES[k], 'clear': P(s['hc6'][h][1])} for k, s in T for h in HCS]
    t = title('茧是最难的隐藏核心：' + '，'.join(f"{k} {P(s['hc6']['茧'][1])}%" for k, s in T))
    a, b = head('hc6-clear', rows, t, 420, '每个隐藏核心的通过率（每局 6 个都打，每组 1000 局）')
    print(a + tests_js + "const hcs = HC_ORDER; const x0 = 140, x1 = 690, X = v => x0 + v / 100 * (x1 - x0); const y0 = 112, dy = 46, Y = i => y0 + i * dy; ".replace('HC_ORDER', js(HCS))
          + "return " + b + legend
          + "<g data-claude-anchor='x-axis'>{[0, 25, 50, 75, 100].map(v => <g key={v}><line x1={X(v)} x2={X(v)} y1='92' y2='370' stroke='var(--cds-chart-grid)'/><text x={X(v)} y='392' textAnchor='middle' fill='var(--cds-text-secondary)'>{`${v}%`}</text></g>)}</g>"
          + "<g data-claude-anchor='rows'>{hcs.map((h, i) => { const rs = rows.filter(r => r.hc === h).sort((p, q) => p.clear - q.clear); const lo = rs.at(0), hi = rs.at(-1); return <g key={h}><text x='120' y={Y(i) + 5} textAnchor='end' fill='var(--cds-text-primary)'>{h}</text>"
          + "<line x1={X(lo.clear)} x2={X(hi.clear)} y1={Y(i)} y2={Y(i)} stroke='var(--cds-chart-muted)' strokeWidth='3'/>"
          + "{rs.map((r, k) => <g key={r.t}><circle cx={X(r.clear)} cy={Y(i)} r='7' fill={col(r.t)} {...datum(r, 'clear')}><title>{`${h} · ${r.test}: ${r.clear}%`}</title></circle>"
          + "<text x={k === 0 ? X(r.clear) - 11 : k === rs.length - 1 ? X(r.clear) + 11 : X(r.clear)} y={k === 0 || k === rs.length - 1 ? Y(i) + 5 : Y(i) - 12} textAnchor={k === 0 ? 'end' : k === rs.length - 1 ? 'start' : 'middle'} fontSize={k === 0 || k === rs.length - 1 ? 13 : 11} fill='var(--cds-text-primary)' {...datum(r, 'clear')}>{`${r.clear}%`}</text></g>)}</g>; })}</g>" + tail)

if which == 'k6':
    rows = []
    for k, s in T:
        q = s['k6']; le3 = sum(q[str(i)] for i in range(4))
        for band, v in (('6 个全清', q['6']), ('清 5 个', q['5']), ('清 4 个', q['4']), ('清 3 个及以下', le3)):
            rows.append({'t': k, 'test': NAMES[k], 'band': band, 'share': P(v)})
    n = len(T); H = 100 + n * 76 + 40
    t = title('6 个隐藏核心全清：' + '，'.join(f"{k} {P(s['k6']['6'])}%" for k, s in T))
    a, b = head('k6-share', rows, t, H, '每局 6 个隐藏核心通过几个（到达隐藏核心的局，按局数比例）')
    print(a + tests_js + "const bands = rows.filter(r => r.t === 'A').map(r => r.band); const x0 = 200, w = 530, X = v => v / 100 * w; const op = i => 1 - i * 0.24; "
          + "return " + b
          + "<g data-claude-anchor='bars'>{tests.map((t, j) => { let acc = 0; const rs = rows.filter(r => r.t === t); return <g key={t}><text x='190' y={113 + j * 76} textAnchor='end' fill='var(--cds-text-primary)'>{rs.at(0).test}</text>{rs.map((r, i) => { const x = x0 + X(acc); acc += r.share; return <g key={r.band}><rect x={x} y={92 + j * 76} width={Math.max(0, X(r.share) - 2)} height='32' fill='var(--cds-chart-categorical-1)' fillOpacity={op(i)} {...datum(r, 'share')}><title>{`${r.test} · ${r.band}: ${r.share}%`}</title></rect>{r.share >= 6 ? <text x={x + 2} y={86 + j * 76} fill='var(--cds-text-primary)' {...datum(r, 'share')}>{`${r.share}%`}</text> : null}</g>; })}</g>; })}</g>"
          + f"<g data-claude-anchor='legend'>{{bands.map((b, i) => <g key={{b}}><rect x={{x0 + i * 135}} y='{H - 30}' width='14' height='14' fill='var(--cds-chart-categorical-1)' fillOpacity={{op(i)}}/><text x={{x0 + i * 135 + 20}} y='{H - 18}' fill='var(--cds-text-secondary)'>{{b}}</text></g>)}}</g>" + tail)

if which == 'keyban':
    rows = []
    for k, s in T:
        if k == 'A': continue
        for kk, v in sorted(s['bans']['byKeyNonCore'].items(), key=lambda x: int(x[0])):
            if v[0] >= 10: rows.append({'t': k, 'test': NAMES[k], 'k': int(kk), 'label': f'{kk} 个', 'games': v[0], 'clear': P(v[1])})
    last = {r['t']: r for r in rows if r['k'] == max(x['k'] for x in rows)}
    t = title('关键副盟约被禁越多越难：' + '，'.join(f"{last[k]['label']}被禁时 {k} {last[k]['clear']}%" for k in last))
    a, b = head('keyban-clear', rows, t, 400, '按 6 个关键副盟约（奥术、精准、远见、奇迹、聚合、灵巧）里被禁的个数分组，6 个隐藏核心的平均通过率')
    print(a + tests_js + "const ks = [...new Set(rows.map(r => r.k))]; const x0 = 90, band = 600 / ks.length, y0 = 110, h = 200, Y = v => y0 + h - v / 100 * h, bw = band * 0.7 / tests.length; "
          + "return " + b + legend
          + "<g data-claude-anchor='y-axis'>{[0, 50, 100].map(v => <g key={v}><line x1={x0} x2='700' y1={Y(v)} y2={Y(v)} stroke='var(--cds-chart-grid)'/><text x={x0 - 8} y={Y(v) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{`${v}%`}</text></g>)}</g>"
          + "<g data-claude-anchor='bars'>{ks.map((kk, i) => <g key={kk}>{tests.map((t, j) => { const r = rows.find(q => q.k === kk && q.t === t); if (!r) return null; const x = x0 + i * band + band * 0.15 + j * bw; return <g key={t}><rect x={x} y={Y(r.clear)} width={bw - 4} height={y0 + h - Y(r.clear)} fill={col(t)} {...datum(r, 'clear')}><title>{`${r.test} · ${r.label}被禁（${r.games} 局）: ${r.clear}%`}</title></rect><text x={x + (bw - 4) / 2} y={Y(r.clear) - 6} textAnchor='middle' fontSize='12' fill='var(--cds-text-primary)' {...datum(r, 'clear')}>{`${r.clear}`}</text></g>; })}"
          + "<text x={x0 + i * band + band * 0.5} y={y0 + h + 22} textAnchor='middle' fill='var(--cds-text-primary)'>{rows.find(q => q.k === kk).label}</text><text x={x0 + i * band + band * 0.5} y={y0 + h + 40} textAnchor='middle' fill='var(--cds-text-secondary)' {...datum(rows.find(q => q.k === kk), 'games')}>{`${rows.find(q => q.k === kk).games} 局`}</text></g>)}</g>"
          + "<text data-claude-text-id='xaxis' x='390' y='388' textAnchor='middle' fill='var(--cds-text-secondary)'>被禁的关键副盟约个数（B、C 种子相同，每组局数一样）；柱顶为通过率 %</text>" + tail)

if which == 'ops':
    ops = {k: s.get('op', {}) for k, s in T}
    names = sorted({n for o in ops.values() for n in o}, key=lambda n: -max(o.get(n, [0, 0])[1] for o in ops.values()))[:20]
    rows = [{'op': n, 't': k, 'test': NAMES[k], 'share': P(ops[k].get(n, [0, 0])[1]), 'pick': P(ops[k].get(n, [0])[0] or 0)} for n in names for k, _ in T]
    t = title('三组的干员选择')
    H = 106 + 20 * 26 + 40
    a, b = head('ops-share', rows, t, H, '买过该干员的局数比例，前 20 名（悬停看抓取率）')
    print(a + tests_js + "const names = [...new Set(rows.map(r => r.op))]; const x0 = 130, x1 = 700, X = v => x0 + v / 100 * (x1 - x0), y0 = 106, dy = 26, Y = i => y0 + i * dy; "
          + "return " + b + legend
          + f"<g data-claude-anchor='x-axis'>{{[0, 25, 50, 75, 100].map(v => <g key={{v}}><line x1={{X(v)}} x2={{X(v)}} y1='92' y2='{H - 48}' stroke='var(--cds-chart-grid)'/><text x={{X(v)}} y='{H - 28}' textAnchor='middle' fill='var(--cds-text-secondary)'>{{`${{v}}%`}}</text></g>)}}</g>"
          + "<g data-claude-anchor='rows'>{names.map((n, i) => { const rs = rows.filter(r => r.op === n); const lo = Math.min(...rs.map(r => r.share)), hi = Math.max(...rs.map(r => r.share)); return <g key={n}><text x={x0 - 10} y={Y(i) + 4} textAnchor='end' fill='var(--cds-text-primary)'>{n}</text><line x1={X(lo)} x2={X(hi)} y1={Y(i)} y2={Y(i)} stroke='var(--cds-chart-muted)' strokeWidth='2'/>"
          + "{rs.map(r => <circle key={r.t} cx={X(r.share)} cy={Y(i)} r='5' fill={col(r.t)} {...datum(r, 'share')}><title>{`${r.op} · ${r.test}：买过的局 ${r.share}%，抓取率 ${r.pick}%`}</title></circle>)}</g>; })}</g>" + tail)

if which == 'medic':
    rows = []
    for k, s in T:
        for m, v in s['medic']['茧'].items():
            if v[0] * s['reach'] >= 15:
                rows.append({'t': k, 'test': NAMES[k], 'm': int(m), 'label': ('3+' if m == '3' else m) + ' 个', 'share': P(v[0]), 'clear': P(v[1])})
    two = {r['t']: r for r in rows if r['m'] == 2}
    t = title('带 2 个医疗打茧通过率最高：' + '，'.join(f"{k} {two[k]['clear']}%" for k, _ in T if k in two))
    a, b = head('medic-cocoon', rows, t, 400, '茧的通过率，按打茧时场上的医疗干员数分组；柱下为这种情况占茧战的比例')
    print(a + tests_js + "const x0 = 80, y0 = 110, h = 190, Y = v => y0 + h - v / 100 * h, gw = 640 / tests.length; "
          + "return " + b + legend
          + "<g data-claude-anchor='y-axis'>{[0, 50, 100].map(v => <g key={v}><line x1={x0} x2='730' y1={Y(v)} y2={Y(v)} stroke='var(--cds-chart-grid)'/><text x={x0 - 8} y={Y(v) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{`${v}%`}</text></g>)}</g>"
          + "{tests.map((t, j) => { const rs = rows.filter(r => r.t === t); const bw = (gw - 20) / Math.max(rs.length, 1); return <g key={t} data-claude-anchor={`test-${t}`}>"
          + "{rs.map((r, i) => { const cx = x0 + j * gw + i * bw + bw / 2; return <g key={r.m}><rect x={cx - bw * 0.3} y={Y(r.clear)} width={bw * 0.6} height={y0 + h - Y(r.clear)} fill={col(t)} fillOpacity={0.5 + 0.2 * r.m} {...datum(r, 'clear')}><title>{`${r.test} · ${r.label}医疗: 通过 ${r.clear}%，占茧战 ${r.share}%`}</title></rect>"
          + "<text x={cx} y={Y(r.clear) - 6} textAnchor='middle' fontSize='12' fill='var(--cds-text-primary)' {...datum(r, 'clear')}>{`${r.clear}%`}</text><text x={cx} y={y0 + h + 18} textAnchor='middle' fill='var(--cds-text-primary)'>{r.label}</text><text x={cx} y={y0 + h + 34} textAnchor='middle' fontSize='12' fill='var(--cds-text-secondary)' {...datum(r, 'share')}>{`占 ${r.share}%`}</text></g>; })}"
          + "<text x={x0 + j * gw + (gw - 20) / 2} y={y0 + h + 58} textAnchor='middle' fill='var(--cds-text-primary)'>{rs.at(0).t}</text></g>; })}"
          + "<text data-claude-text-id='xaxis' x='405' y='392' textAnchor='middle' fill='var(--cds-text-secondary)'>每组柱子从左到右：打茧时场上的医疗干员数</text>" + tail)
