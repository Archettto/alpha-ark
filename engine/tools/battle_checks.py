"""Offline replay checks. Accept isolated fields only, never connect to a client."""

from collections import Counter
import struct


def bond_rows(block):
    """Decode a length-prefixed list of active, permanent, temporary, id, unit count."""
    if len(block) < 2 or len(block) != 2 + int.from_bytes(block[:2], "big") * 7:
        raise ValueError("invalid bond table length")
    rows = {}
    for active, permanent, temporary, ident, units in struct.iter_unpack(
        ">BHHBB", block[2:]
    ):
        if active > 1 or not ident or ident in rows:
            raise ValueError("invalid or duplicate bond")
        rows[ident] = dict(
            active=bool(active),
            stack_count=permanent + temporary,
            stack_tmp=temporary,
            char_count=units,
        )
    return rows


def wave_counts(seats, seat, extras):
    """Validate one normal-wave export before using the local seat as ground truth."""
    if seat not in seats or not seats[seat]:
        raise ValueError("missing seat")
    seen = set()
    for who, batch in seats.items():
        if not 1 <= who <= 4:
            raise ValueError("unknown seat")
        for row in batch:
            ids = row["uids"]
            if (
                not 0 < len(ids) == row["count"]
                or len(set(ids)) != len(ids)
                or seen.intersection(ids)
                or min(ids) <= 0
            ):
                raise ValueError("invalid enemy instances")
            seen.update(ids)
    extra = Counter(
        (r["id"], r["count"], r["inst"]) for r in seats[seat] if r["index"] == 255
    )
    if extra != Counter((r["enemyKey"], r["count"], r["inst"]) for r in extras):
        raise ValueError("extra spawn mismatch")
    counts = Counter()
    for r in seats[seat]:
        counts[r["id"]] += r["count"]
    return counts


def buildable_cells(t):
    """Board coordinates, including visible blockers and added platforms."""
    gameset = {}
    for y in range(4):
        for x in range(7):
            tile = t["legend"][t["rows"][12 - y][3 + x]]
            if tile["buildable"] != "NONE":
                gameset[x, y] = tile["tileKey"]
    for d in t["devices"]:
        if not d.get("active", not d.get("hidden")):
            continue
        r, c = d["row"], d["col"]
        if not (9 <= r <= 12 and 3 <= c <= 9):
            continue
        k = c - 3, 12 - r
        if d["role"] in ("crate", "mound"):
            gameset.pop(k, None)
        if d["role"] in ("platform", "waterPlatform"):
            gameset[k] = d["key"]
    return gameset


def summarize(rows):
    """Integer totals preserve the 128-seed means and the exact rounding rule."""
    n = len(rows)
    if not n:
        raise ValueError("empty sample")
    misses = false_alarms = majority_errors = exact = within = 0
    abs_error = brier = 0
    for actual, leaking, total in rows:
        if (
            not 0 <= leaking <= 128
            or actual < 0
            or total < leaking
            or (leaking == 0 and total != 0)
        ):
            raise ValueError("invalid result")
        misses += actual > 0 and leaking == 0
        false_alarms += actual == 0 and leaking > 0
        majority_errors += (leaking >= 64) != (actual > 0)
        abs_error += abs(total / 128 - actual)
        brier += (leaking / 128 - (actual > 0)) ** 2
        error = abs((total + 64) // 128 - actual)
        exact += error == 0
        within += error <= 1
    return dict(
        rounds=n,
        misses=misses,
        false_alarms=false_alarms,
        errors=misses + false_alarms,
        majority_errors=majority_errors,
        exact=exact,
        within_one=within,
        mae=abs_error / n,
        brier=brier / n,
    )


if __name__ == "__main__":
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tests/data/act3_leaks.csv"
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for variant in ["base", "pr", "extended"]:
        values = [
            (int(r["actual"]), int(r[variant + "_leaking"]), int(r[variant + "_total"]))
            for r in rows
        ]
        print(variant, summarize(values))
