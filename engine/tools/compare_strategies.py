"""Compare the six existing solo strategies on two builds. Source env.sh first."""
import argparse
import filecmp
import json
import os
import subprocess
import tempfile
from pathlib import Path

BANDS = ("band_bonus", "band_amiya", "band_takecare", "band_fund", "band_jesica", "band_damaztic")
ARRAYS = (
    "kc.i32", "round.i16", "a.i16", "ct.u8", "cA.u16", "cB.u16", "cI.u16",
    "cY.u8", "cd.f16", "cp.i16", "tn.u8", "ti.i16", "tf.f16", "lg.f32", "value.f32",
)
RESULTS = ("bans", "lp", "win", "hid", "hcl", "hcBoss", "hcSec")


def collect(binary, out, band, args):
    out.mkdir()
    env = dict(os.environ, ECON_BAND=band, ECON_MODE="mode_single_20", ECON_REAL="1",
               ECON_CMD_CAND="1", SH_EQUIP_BAN="chess_item_5_06:chess_", SH_STRATEGY_V3="0",
               SH_TOK="1", SH_LITE="0", SH_BOSSES="1")
    for name in ("SH_CURRICULUM", "SH_ONLY_CORE", "SH_BOND_BANS", "SH_HC_BRANCH",
                 "SH_SCENARIO", "SH_EXTREME_STACK", "ECON_OFFER_DETAIL", "ECON_TRAIT_FEAT"):
        env.pop(name, None)
    subprocess.run([binary, out, "policy", str(args.games), str(args.seed),
                    args.net, "1", str(args.jobs)], env=env, check=True)
    data = json.loads((out / "games.json").read_bytes())
    games = data["games"]
    if [g["seed"] for g in games] != list(range(args.seed, args.seed + args.games)):
        raise RuntimeError(f"unexpected seed order or game count for {band}")
    result = []
    for g in games:
        if g["err"] or g["band"] != band or not g["n"]:
            raise RuntimeError(f"invalid rollout for {band} seed {g['seed']} ({g['err']})")
        r = g["real"]
        result.append((g["n"], g["k"], g["diy"], *(r.get(key) for key in RESULTS)))
    return result, data["N"], sum(bool(g["real"]["hcl"]) for g in games)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("net", type=Path, help="exported economics net prefix")
    p.add_argument("--games", type=int, default=8, help="games per strategy")
    p.add_argument("--seed", type=int, default=13401280)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if min(args.games, args.jobs) < 1:
        p.error("games and jobs must be positive")
    for band in BANDS:
        with tempfile.TemporaryDirectory(prefix="strategy-check-", dir=Path.cwd()) as tmp:
            a, b = Path(tmp) / "base", Path(tmp) / "candidate"
            left, n, wins = collect(args.base.resolve(), a, band, args)
            right, _, _ = collect(args.candidate.resolve(), b, band, args)
            bad = [args.seed + i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]]
            changed = [f for f in ARRAYS if not filecmp.cmp(a / f, b / f, shallow=False)]
            if bad or changed:
                raise SystemExit(f"{band} differs in games {bad}, arrays {changed}")
            print(f"{band} matched {args.games} games, {n} decisions, {wins} hidden clears", flush=True)


if __name__ == "__main__":
    main()
