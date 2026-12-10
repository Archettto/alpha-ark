"""Summary of `sh_env fachain` (stronghold-rs src/fachain.rs). Question: what are the layers a Final Assault adds worth to
the Hidden Core, and how much does the FA layout move them? This sets λ in the generator's leader objective,
share + 0.5 · kill · remaining + λ · FA layers (placement plan step 0, T0).

  python3 fachain_report.py <fachain.jsonl> [--w-fa 10] [--w-hc 15] [--json out.json] [--boot 400]

Per state (a game that reached the FA), with its K candidate layouts × S FA seeds:
- FA layers: res[3], the permanent layer gains of the fight. Temp layers are res[4].
- v_FA: share + 0.5 · kill · max(0, 1 − (s / ts) / lt), the generator's leader objective.
- HC: per candidate × FA seed. A lost FA or a missed entry threshold counts as no HC: clear 0, v 0. Otherwise the HS-seed
  mean of kill (clear) and of share + 0.5 · kill · remaining (v_HC).

Outputs:
- Spread of the FA layers between a state's layouts (candidate means over seeds), next to the seed noise within a layout.
- β: the within-state slope of HC clear / v_HC on the FA layers (state fixed effects; FA-won points only, so a lost FA's
  zero does not enter), with a bootstrap over states.
- λ = (w_HC / w_FA) · β_vHC in the generator's FA-objective units. The economy reward weighs FA 10 and HC 15 (real_reward:
  "fa 10.0 hc 15.0"), each on the same share + 0.5 · kill · remaining scale.
- Headroom with split seeds: the layout picked on half the FA seeds by v_FA + λ · layers, evaluated on the other half,
  against the greedy layout on the same seeds.
- Checks: how often origHc (the game's own HC on our seeds) agrees with the real HC; boards with 自选 pieces apart."""
import json, math, random, statistics as stt, sys

opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
SRC = sys.argv[1]
W_FA, W_HC = float(opt('--w-fa', 10)), float(opt('--w-hc', 15)); BOOT = int(opt('--boot', 400))
G = [json.loads(l) for l in open(SRC, encoding='utf-8') if l.strip()]


def vobj(row, lt, ts):
    share, kill, sec = row[0], row[1], row[2]
    return share + (0.5 * max(0.0, 1 - (sec / ts) / lt) if kill else 0.0)


states = []
for g in G:
    fa, cands = g.get('fa'), g.get('cands') or []
    if not fa or not cands: continue
    hc = g.get('hc') or {}
    lt, ts = fa['time']['lt'], fa['time']['ts']
    hlt, hts = (hc.get('time') or {}).get('lt', 120), (hc.get('time') or {}).get('ts', 2)
    cs = []
    for c in cands:
        pts = []
        for j, row in enumerate(c['fa']):
            h = c['hc'][j] if j < len(c['hc']) else None
            won = bool(row[1])
            if h:
                clear = sum(x[1] for x in h) / len(h); v = sum(vobj(x, hlt, hts) for x in h) / len(h)
            else:
                clear, v = 0.0, 0.0
            pts.append(dict(lay=row[3], temp=row[4], vfa=vobj(row, lt, ts), won=won, entered=bool(c['entered'][j]) if j < len(c['entered']) else False,
                            clear=clear, vhc=v, hc_known=bool(hc)))
        cs.append(dict(src=c['src'], pts=pts))
    oh = hc.get('origHc')
    states.append(dict(seed=g['seed'], diy=fa.get('nDiy', 0) > 0, hc=bool(hc), cands=cs, real=g.get('real') or {},
                       orig_clear=(sum(x[1] for x in oh) / len(oh)) if oh else None))

n = len(states)
print(f'## fachain: {n} Final Assault states ({sum(s["hc"] for s in states)} reached the Hidden Core in the game; {sum(s["diy"] for s in states)} with 自选 on the board)\n')
if not n: sys.exit()
K = stt.median(len(s['cands']) for s in states); S = stt.median(len(s['cands'][0]['pts']) for s in states)
print(f'layouts per state (median) {K:.0f}, FA seeds {S:.0f}\n')

# ---- spread of the FA layers
mean = lambda xs: sum(xs) / len(xs) if xs else float('nan')
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')
rng_, sd_, noise, greedy_rank, corr = [], [], [], [], []
for s in states:
    m = [mean([p['lay'] for p in c['pts']]) for c in s['cands']]
    if len(m) < 2: continue
    rng_.append(max(m) - min(m)); sd_.append(stt.pstdev(m))
    noise.extend(stt.pstdev([p['lay'] for p in c['pts']]) for c in s['cands'] if len(c['pts']) > 1)
    greedy_rank.append(sum(x > m[0] for x in m) / (len(m) - 1))
    vf = [mean([p['vfa'] for p in c['pts']]) for c in s['cands']]
    if stt.pstdev(vf) > 0 and stt.pstdev(m) > 0:
        mv, mm = mean(vf), mean(m)
        corr.append(sum((a - mv) * (b - mm) for a, b in zip(vf, m)) / (len(m) * stt.pstdev(vf) * stt.pstdev(m)))
print('### FA layers between a state\'s layouts\n')
print('| | 10% | 50% | 90% | mean |'); print('|---|---|---|---|---|')
for name, xs in (('range (max − min of the layout means)', rng_), ('std of the layout means', sd_), ('seed std within a layout', noise)):
    print(f'| {name} | {q(xs, .1):.0f} | {q(xs, .5):.0f} | {q(xs, .9):.0f} | {mean(xs):.1f} |')
print(f'\nThe greedy layout\'s place: share of the other layouts with more FA layers, mean {mean(greedy_rank):.2f} (0 = the greedy gains the most).')
print(f'Within-state correlation of v_FA (the current objective) with the FA layers: mean {mean(corr):.2f} over {len(corr)} states.\n')


# ---- β: HC per FA layer (state fixed effects, FA-won points)
def slope(sts, key):
    num = den = 0.0
    for s in sts:
        pts = [p for c in s['cands'] for p in c['pts'] if p['won'] and p['hc_known']]
        if len(pts) < 2: continue
        mx, my = mean([p['lay'] for p in pts]), mean([p[key] for p in pts])
        num += sum((p['lay'] - mx) * (p[key] - my) for p in pts); den += sum((p['lay'] - mx) ** 2 for p in pts)
    return num / den if den > 0 else float('nan')


hcs = [s for s in states if s['hc']]
out = {'states': n, 'hc_states': len(hcs)}
print('### What an FA layer is worth to the Hidden Core (chain; within-state slope, FA won)\n')
print('| | per layer | per 10 layers | 95% (bootstrap over states) |'); print('|---|---|---|---|')
rnd = random.Random(0)
for key, name in (('clear', 'HC clear rate'), ('vhc', 'v_HC (share + 0.5·kill·remaining)')):
    b = slope(hcs, key)
    bs = sorted(slope([rnd.choice(hcs) for _ in hcs], key) for _ in range(BOOT)) if len(hcs) > 2 else []
    lo, hi = (bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]) if bs else (float('nan'), float('nan'))
    print(f'| {name} | {b:.5f} | {10 * b:.4f} | {10 * lo:.4f} – {10 * hi:.4f} (per 10) |')
    out[f'beta_{key}'] = b; out[f'beta_{key}_ci'] = [lo, hi]
lam = (W_HC / W_FA) * out['beta_vhc']
out['lambda'] = lam
print(f'\n**λ = (w_HC / w_FA) · β_vHC = ({W_HC:g} / {W_FA:g}) · {out["beta_vhc"]:.5f} = {lam:.5f}** per FA layer, in the generator\'s FA-objective units. '
      f'A typical layout spread of {mean(sd_):.0f} layers (std) is then worth {lam * mean(sd_):.3f}, against v_FA\'s own spread of '
      f'{mean([stt.pstdev([mean([p["vfa"] for p in c["pts"]]) for c in s["cands"]]) for s in states if len(s["cands"]) > 1]):.3f}.\n')


# ---- headroom: pick on half the FA seeds, measure on the other half
def headroom(lmb):
    gain_c, gain_v, m = [], [], 0
    for s in hcs:
        cs = s['cands']; Sn = min(len(c['pts']) for c in cs)
        if Sn < 2 or len(cs) < 2: continue
        a_, b_ = range(0, Sn // 2), range(Sn // 2, Sn)
        score = [mean([c['pts'][j]['vfa'] + lmb * c['pts'][j]['lay'] for j in a_]) for c in cs]
        k = max(range(len(cs)), key=lambda i: score[i])
        ev = lambda c, key: mean([c['pts'][j][key] for j in b_])
        gain_c.append(ev(cs[k], 'clear') - ev(cs[0], 'clear')); gain_v.append(ev(cs[k], 'vhc') - ev(cs[0], 'vhc')); m += 1
    return m, mean(gain_c), mean(gain_v)


print('### Headroom: the layout picked on half the FA seeds, evaluated on the other half, minus the greedy layout\n')
print('| pick by | states | HC clear | v_HC |'); print('|---|---|---|---|')
for name, lmb in (('v_FA (the current objective)', 0.0), (f'v_FA + λ·layers (λ {lam:.4f})', lam), ('v_FA + 3λ·layers', 3 * lam)):
    m, gc, gv = headroom(lmb)
    print(f'| {name} | {m} | {100 * gc:+.2f} pts | {gv:+.4f} |')
    out[f'headroom_{name.split(" ")[0]}_{lmb:.4f}'] = [m, gc, gv]

# ---- checks
agree = [(s['orig_clear'] >= 0.5) == bool(s['real'].get('hcl')) for s in hcs if s['orig_clear'] is not None and s['real'].get('hcl') is not None]
print(f'\nCheck: origHc (the game\'s own HC on our seeds, clear ≥ half) agrees with the real HC in {sum(agree)}/{len(agree)} states.')
for flag, name in ((False, 'without 自选'), (True, 'with 自选')):
    sub = [s for s in hcs if s['diy'] == flag]
    if len(sub) > 5: print(f'- {name}: {len(sub)} states, β_clear per 10 layers {10 * slope(sub, "clear"):.4f}, β_vHC per 10 {10 * slope(sub, "vhc"):.4f}')
if opt('--json'): json.dump(out, open(opt('--json'), 'w'), indent=1); print(f'\n→ {opt("--json")}')
