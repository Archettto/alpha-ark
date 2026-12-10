"""Layer-cap report over every fight of real games (sh_env layercap, `fight` / `prepEnd` / `settle` / `game` lines).

    python layercap_rounds.py out.jsonl [--json summary.json]

What it prints (all per game unless said otherwise):
  1. Where the layers come from: prep (shop, merges, prep-start traits), the prep end (traits that trigger there), the
     normal fights (committed at the settle), the Final Assault's fight (added to the hidden sum).
  2. Per fight kind (normal / final / hidden): in-battle gains, the bounded part (garrison traits) against its bound,
     and what the shortfall is made of: held by the trait's own cap, or triggers that did not happen / did not reach.
  3. Per round: the same for that round's fight.
  4. Per source (garrison trait, by operator): fights fielded, actual / bound per fight, held by cap, missed — sorted by
     what normal rounds miss.
  5. The unbounded sources (bond effects, kits, items, temp layers): actual only.

The bound of an event trait is ex post and field-wide: as if every kill / stun / freeze / burst / deployment this fight
had happened inside the trait's range (layercap.rs note_event). Casts are bounded by the SP the unit got (casts_bound).
"""
import argparse
import collections
import json
import sys


def num(x):
    return x if isinstance(x, (int, float)) else 0.0


def load(path):
    fights, prep_end, settle, games = [], [], [], {}
    for line in open(path):
        o = json.loads(line)
        k = o.get("line")
        if k == "fight":
            fights.append(o)
        elif k == "prepEnd":
            prep_end.append(o)
        elif k == "settle":
            settle.append(o)
        elif k == "game":
            games[o["seed"]] = o
    return fights, prep_end, settle, games


def total(d):
    return sum(num(v[0] if isinstance(v, list) else v) for v in (d or {}).values())


def inst_rows(f):
    """per garrison instance of a fight: (source key, operator, event, actual, bound or None, held, events-bound)"""
    names = {u["u"]: u["name"] for u in f["units"]}
    rows = []
    for i in f["insts"]:
        act = sum(num(v[0]) for v in (i.get("actual") or {}).values())
        nt = len(i.get("targets") or [])
        bpb = i.get("boundPerBond")
        bound = None if bpb is None else bpb * nt
        rows.append(dict(key=f'{names.get(i["u"], "?")}·{i["gid"]}', op=names.get(i["u"], "?"), gid=i["gid"], event=i["event"],
                         desc=i.get("desc", ""), actual=act, bound=bound, held=num(i.get("heldByCap")), targets=nt))
    return rows


def ledger(prep_end, settle, fights, games):
    """per game: prep / prepEnd / normal battle / FA battle layer sums (active and inactive bonds alike)"""
    by_seed = collections.defaultdict(list)
    for o in prep_end + settle:
        by_seed[o["seed"]].append(o)
    out = collections.Counter()
    order = {"prepEnd": 0, "settle": 1}
    for seed, L in by_seed.items():
        L.sort(key=lambda o: (o["round"], order[o["line"]]))
        prev = {}
        for o in L:
            before = {b: v[0] for b, v in o["before"].items()}
            after = {b: v[0] for b, v in o["after"].items()}
            if o["line"] == "prepEnd":
                out["prep"] += sum(before.values()) - sum(prev.values())
                out["prepEnd"] += sum(after.values()) - sum(before.values())
            else:
                out["settle"] += sum(after.values()) - sum(before.values())
                out["normalFight"] += total(o.get("battle"))
            prev = after
    for f in fights:
        if f["kind"] == "final":
            out["finalFight"] += total(f.get("layerGains"))
        if f["kind"] == "hidden":
            out["hiddenFight"] += total(f.get("layerGains"))
    n = max(1, len(games))
    return {k: v / n for k, v in out.items()}


def summarize(fights):
    agg = collections.defaultdict(lambda: collections.Counter())
    for f in fights:
        a = agg[f["kind"]]
        a["fights"] += 1
        a["gains"] += total(f.get("layerGains"))
        a["temp"] += total(f.get("tempLayerGains"))
        a["other"] += sum(num(v.get("other")) for v in f["byBond"].values())
        for r in inst_rows(f):
            a["garrison"] += r["actual"]
            if r["bound"] is None:
                a["unboundedActual"] += r["actual"]
            else:
                a["boundedActual"] += r["actual"]
                a["bound"] += r["bound"]
                a["held"] += r["held"]
    return agg


def by_round(fights):
    rr = collections.defaultdict(lambda: collections.Counter())
    for f in fights:
        a = rr[(f["kind"], f["round"])]
        a["fights"] += 1
        a["gains"] += total(f.get("layerGains"))
        for r in inst_rows(f):
            if r["bound"] is not None:
                a["boundedActual"] += r["actual"]
                a["bound"] += r["bound"]
                a["held"] += r["held"]
    return rr


def by_source(fights):
    src = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.Counter()))
    meta = {}
    for f in fights:
        grp = "normal" if f["kind"] == "normal" else "leader"
        for r in inst_rows(f):
            k = (r["op"], r["gid"])
            meta[k] = (r["event"], r["desc"])
            c = src[k][grp]
            c["fights"] += 1
            c["actual"] += r["actual"]
            c["held"] += r["held"]
            if r["bound"] is None:
                c["unbounded"] += 1
            else:
                c["bound"] += r["bound"]
    return src, meta


def other_sources(fights):
    o = collections.defaultdict(lambda: collections.Counter())
    for f in fights:
        grp = "normal" if f["kind"] == "normal" else "leader"
        for k, v in (f.get("other") or {}).items():
            o[k][grp] += num(v)
        o["(temp layers)"][grp] += total(f.get("tempLayerGains"))
    return o


def alternatives(fights):
    """the layout alternatives layercap.rs computes per fight (the same lineup, another placement): 华法琳's grant to the
    best operator (grant_useskill), 阿米娅's extra on the best operator (extra_per_gain), and what a cap raiser would
    let through of the requests the caps cut (cap_raise: the operators it would reach in the best case)"""
    out = collections.defaultdict(lambda: collections.Counter())
    for f in fights:
        grp = "normal" if f["kind"] == "normal" else "leader"
        for x in f.get("alts") or []:
            k = x["kind"]
            c = out[k]
            c[grp + "Fights"] += 1
            if k == "cap_raise":
                c[grp + "Gain"] += num(x.get("gain"))
            else:
                c[grp + "Cur"] += num(x.get("cur"))
                c[grp + "Gain"] += num(x.get("gain"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    fights, prep_end, settle, games = load(a.path)
    G = max(1, len(games))
    print(f"{len(games)} games, {len(fights)} fights ({collections.Counter(f['kind'] for f in fights)})")

    led = ledger(prep_end, settle, fights, games)
    print("\n== 1. layers per game, by where they come from")
    for k in ["prep", "prepEnd", "normalFight", "settle", "finalFight", "hiddenFight"]:
        print(f"  {k:12s} {led.get(k, 0):8.1f}")
    print("  (settle = committed at the normal settle, ≈ normalFight; finalFight goes to the hidden sum)")

    agg = summarize(fights)
    print("\n== 2. per fight kind (per fight)")
    print(f"  {'kind':7s} {'fights':>6s} {'gains':>7s} {'garr':>7s} {'other':>7s} {'temp':>6s} | {'boundAct':>8s} {'bound':>8s} {'act/bd':>6s} {'held':>6s} {'missed':>7s} | {'unbdAct':>7s}")
    for k in ["normal", "final", "hidden"]:
        x = agg.get(k)
        if not x:
            continue
        n = x["fights"]
        ba, bd, held = x["boundedActual"] / n, x["bound"] / n, x["held"] / n
        print(f"  {k:7s} {n:6d} {x['gains']/n:7.1f} {x['garrison']/n:7.1f} {x['other']/n:7.1f} {x['temp']/n:6.1f} | {ba:8.1f} {bd:8.1f} {ba/max(bd,1e-9):6.2f} {held:6.1f} {bd-ba:7.1f} | {x['unboundedActual']/n:7.1f}")
    print("  held = requests the trait's own cap cut; missed = bound − actual (triggers that did not happen or did not reach)")

    rr = by_round(fights)
    print("\n== 3. normal rounds by round (per fight)")
    print(f"  {'r':>3s} {'fights':>6s} {'gains':>7s} {'boundAct':>8s} {'bound':>8s} {'act/bd':>6s}")
    for (k, r), x in sorted(rr.items(), key=lambda t: (t[0][0] != "normal", t[0][1])):
        n = x["fights"]
        print(f"  {r:3d} {n:6d} {x['gains']/n:7.1f} {x['boundedActual']/n:8.1f} {x['bound']/n:8.1f} {x['boundedActual']/max(x['bound'],1e-9):6.2f}  {k if k != 'normal' else ''}")

    src, meta = by_source(fights)
    print(f"\n== 4. sources (garrison traits): per game totals, sorted by what normal rounds miss (top {a.top})")
    print(f"  {'operator·trait':34s} {'event':30s} | {'nF':>5s} {'act':>6s} {'bound':>6s} {'held':>5s} {'miss':>6s} | {'lF':>4s} {'act':>5s} {'bound':>6s} {'miss':>5s}")
    def miss(c):
        return c["bound"] - (c["actual"] if not c["unbounded"] else 0)
    rows = sorted(src.items(), key=lambda t: -(t[1]["normal"]["bound"] - t[1]["normal"]["actual"]))
    for (op, gid), d in rows[:a.top]:
        nn, ll = d["normal"], d["leader"]
        ub = " (∞ in some)" if nn["unbounded"] or ll["unbounded"] else ""
        print(f"  {op + '·' + gid:34s} {meta[(op, gid)][0][:30]:30s} | {nn['fights']/G:5.2f} {nn['actual']/G:6.1f} {nn['bound']/G:6.1f} {nn['held']/G:5.1f} {(nn['bound']-nn['actual'])/G:6.1f} | {ll['fights']/G:4.2f} {ll['actual']/G:5.1f} {ll['bound']/G:6.1f} {(ll['bound']-ll['actual'])/G:5.1f}{ub}")

    oth = other_sources(fights)
    print("\n== 5. unbounded sources (per game): bond effects, kits, items, temp layers")
    for k, c in sorted(oth.items(), key=lambda t: -(t[1]["normal"] + t[1]["leader"]))[:15]:
        print(f"  {k:60s} normal {c['normal']/G:7.1f}  leader {c['leader']/G:6.1f}")

    alt = alternatives(fights)
    print("\n== 6. layout alternatives (per game): the same lineup placed otherwise")
    for k, c in alt.items():
        print(f"  {k:15s} normal: fights {c['normalFights']/G:5.2f} now {c['normalCur']/G:6.1f} +{c['normalGain']/G:6.1f} | leader: fights {c['leaderFights']/G:4.2f} now {c['leaderCur']/G:5.1f} +{c['leaderGain']/G:5.1f}")
    print("  grant_useskill: 华法琳's grant moved to the best operator; extra_per_gain: 阿米娅's extra on the operator with the most gain")
    print("  events; cap_raise: its free reach slots filled with the eligible operators whose caps cut most (what they would let through)")

    if a.json:
        json.dump({"games": len(games), "ledger": led,
                   "kinds": {k: dict(v) for k, v in agg.items()},
                   "rounds": {f"{k}:{r}": dict(v) for (k, r), v in rr.items()},
                   "sources": {f"{op}·{gid}": {"event": meta[(op, gid)][0], "desc": meta[(op, gid)][1], **{g: dict(c) for g, c in d.items()}} for (op, gid), d in src.items()},
                   "other": {k: dict(v) for k, v in oth.items()}, "alts": {k: dict(v) for k, v in alt.items()}}, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
