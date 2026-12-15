"""Three habits seen in real play (2026-12-12): equipping an item from past the 5-slot equipment row, reward
offers lost to a full 整备区, and 拟态物质 held for rounds. Counts them in a formal run's SH_DETAIL log (stronghold-rs ≥ the commit
that logs `items`, `offers` and the equip overflow flag).

python3 item_offer_stats.py <run dir> [more …]   → one JSON object per run on stdout
"""
import sys, os, json, gzip, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import eval_stats as ES  # noqa: E402

MIMIC = '拟态物质'


def opened(p):
    return gzip.open(p, 'rt', encoding='utf-8') if p.endswith('.gz') else open(p, encoding='utf-8')


def first(d, *names):
    for n in names:
        if os.path.exists(os.path.join(d, n)): return os.path.join(d, n)
    raise FileNotFoundError(d)


def stats(d, C, I):
    iname = lambda k: (I.get(k) or {}).get('name', k)
    base = lambda k: (C.get(k) or {}).get('charId', k)
    golden = lambda k: bool((C.get(k) or {}).get('isGolden'))
    n = 0
    ov_eq = collections.Counter(); ov_games = 0; ov_rounds = 0; eq_all = 0; ov_items = collections.Counter(); ov_row = 0; rounds_all = 0
    offers_end = 0; blocked = 0; lapsed = 0; lapsed_blocked = 0; lapsed_by = collections.Counter(); taken = 0; skips = 0
    mim_games = 0; mim_uses = 0; mim_hold = []; mim_unused = 0; mim_rounds_held = 0; mim_rounds_pair = 0; mim_use_pair = [0, 0]
    with opened(first(d, 'detail.jsonl', 'detail.jsonl.gz')) as f:
        for line in f:
            g = json.loads(line); n += 1
            rs = g['rounds']
            got = False; held_since = None; n_ov = 0
            for k, r in enumerate(rs):
                rounds_all += 1
                acts = r.get('acts') or []
                for a in acts:
                    if a[0] == 'equip':
                        eq_all += 1
                        if len(a) > 3 and a[3] == 1: n_ov += 1; ov_items[iname(a[1])] += 1
                    elif a[0] == 'offer': taken += 1
                    elif a[0] == 'skipOffer': skips += 1
                items = r.get('items') or []
                if any(s >= 5 for _, s in items): ov_row += 1
                for o in r.get('offers') or []:
                    offers_end += 1; blocked += bool(o.get('blocked'))
                    if o.get('lapse'):
                        lapsed += 1; lapsed_blocked += bool(o.get('blocked'))
                        lapsed_by[f"{o.get('src')}:{o.get('tier')}:{'blocked' if o.get('blocked') else 'open'}"] += 1
                # 拟态物质: held at this prep's end? used this prep (equip act)? a pair (2 normal copies of one operator) on board + 整备区?
                used = [a for a in acts if a[0] == 'equip' and iname(a[1]) == MIMIC]
                held = sum(1 for it, _ in items if iname(it) == MIMIC) + sum(1 for p in (r.get('hand') or []) if iname(p[0]) == MIMIC)
                cnt = collections.Counter(base(p[0]) for p in (r.get('board') or []) + (r.get('hand') or []) if p[0] in C and not golden(p[0]))
                pair = any(v == 2 for v in cnt.values())
                if used:
                    mim_uses += len(used)
                    if held_since is not None: mim_hold.append(r['r'] - held_since)
                    else: mim_hold.append(0)
                    # the pair before the use: the previous round's lineup (this round's record is after the use)
                    prev = rs[k - 1] if k else None
                    if prev is not None:
                        pc = collections.Counter(base(p[0]) for p in (prev.get('board') or []) + (prev.get('hand') or []) if p[0] in C and not golden(p[0]))
                        tgt = base(used[0][2]) if used[0][2] else None
                        mim_use_pair[0] += 1; mim_use_pair[1] += pc.get(tgt, 0) >= 2
                    held_since = r['r'] if held else None
                if held:
                    got = True; mim_rounds_held += 1; mim_rounds_pair += pair
                    if held_since is None: held_since = r['r']
                elif not used: held_since = None
            if got or any(a[0] == 'equip' and iname(a[1]) == MIMIC for r in rs for a in (r.get('acts') or [])): mim_games += 1
            last = rs[-1] if rs else {}
            mim_unused += sum(1 for it, _ in (last.get('items') or []) if iname(it) == MIMIC) + sum(1 for p in (last.get('hand') or []) if iname(p[0]) == MIMIC)
            ov_games += n_ov > 0; ov_eq[min(n_ov, 3)] += 1; ov_rounds += n_ov
    R = lambda x: round(x, 4)
    return {
        'dir': d, 'games': n,
        'overflowEquip': {'equips': eq_all, 'fromOverflow': ov_rounds, 'share': R(ov_rounds / max(1, eq_all)), 'gamesWithAny': R(ov_games / max(1, n)),
                          'perGame': {str(k): v for k, v in sorted(ov_eq.items())}, 'items': ov_items.most_common(10),
                          'roundsWithOverflowRow': R(ov_row / max(1, rounds_all))},
        'offers': {'taken': taken, 'skipOffer': skips, 'pendingAtPrepEnd': offers_end, 'blocked': blocked, 'lapsed': lapsed,
                   'lapsedBlocked': lapsed_blocked, 'lapsedPerGame': R(lapsed / max(1, n)), 'lapsedBy': lapsed_by.most_common(12)},
        'mimic': {'games': mim_games, 'uses': mim_uses, 'unusedAtEnd': mim_unused,
                  'holdRounds': {str(k): v for k, v in sorted(collections.Counter(mim_hold).items())},
                  'roundsHeld': mim_rounds_held, 'roundsHeldWithPair': mim_rounds_pair,
                  'usesOnAPair': mim_use_pair},
    }


if __name__ == '__main__':
    dd = ES.ver.data_dir()
    C = json.load(open(os.path.join(dd, 'chess.json'), encoding='utf-8'))
    I = json.load(open(os.path.join(dd, 'items.json'), encoding='utf-8'))
    res = [stats(d, C, I) for d in sys.argv[1:]]
    print(json.dumps(res[0] if len(res) == 1 else res, ensure_ascii=False, indent=1))
