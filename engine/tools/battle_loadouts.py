"""Build optional battle-only loadouts from matching local tables. Python 3.10+."""

import argparse
import collections
import copy
import json
import math
from pathlib import Path

fields = {
    0: "maxHp",
    1: "atk",
    2: "def",
    3: "res",
    4: "cost",
    7: "aspd",
    21: "respawnTime",
}


def enrich(d, base):
    table = json.loads((base / "character_table.json").read_bytes())["Characters"]
    table.update(
        json.loads((base / "char_patch_table.json").read_bytes())["PatchChars"]
    )
    totals = collections.Counter()
    for key, u in d["chess"].items():
        if key.endswith("|default") or not u["raw"].get("visible"):
            continue
        k = u["id"]
        v = d["chess"][k + "|default"]
        a = table[u["charId"]]
        assert u["loadout"]["potential"] == 1 and v["loadout"]["potential"] == 6
        same = u["loadout"]["moduleId"] == v["loadout"]["moduleId"]
        if not same:
            assert all(
                x["bb"] == (y.get("potBelow") or y)["bb"]
                for x, y in zip(u["raw"]["talents"], v["raw"]["talents"], strict=True)
            )
        mods = a["PotentialRanks"] or []
        stats = u["stats"].copy()
        variants = []
        assert len(u["talents"]) == len(v["talents"])
        for rank in range(6):
            if 0 < rank <= len(mods):
                effect = mods[rank - 1]
                for m in ((effect.get("Buff") or {}).get("Attributes") or {}).get(
                    "AttributeModifiers"
                ) or []:
                    assert (
                        m["FormulaItem"] == 0
                        and not m["LoadFromBlackboard"]
                        and not m["FetchBaseValueFromSourceEntity"]
                    )
                    field = fields[m["AttributeType"]]
                    stats[field] += m["Value"]
                    totals[field] += 1
            talents = []
            for i, (before, after) in enumerate(zip(u["talents"], v["talents"])):
                if before == after:
                    talents.append(before)
                    continue
                raw = v["raw"]["talents"][i]
                threshold = raw.get("potMin")
                if not threshold:
                    (threshold,) = [j + 1 for j, r in enumerate(mods) if r["Type"] == 1]
                    assert before["bb"] == after["bb"]
                assert mods[threshold - 1]["Type"] == 1, (k, i, threshold)
                talents.append(after if rank >= threshold else before)
                if rank == threshold:
                    totals["talents"] += 1
            variants.append(dict(stats=stats.copy(), talents=talents))
        if same:
            assert stats == v["stats"], (
                k,
                {j: (n, v["stats"][j]) for j, n in stats.items() if n != v["stats"][j]},
            )
        assert variants[-1]["talents"] == v["talents"]
        u["rankVariants"] = variants
        totals["variants"] += 6

    return totals


# Extra choices exercised by the replay set, without changing the bot's defaults.
available = {
    "skchr_frostl_1",
    "skchr_alga_1",
    "skchr_vvana_1",
    "skchr_pallas_3",
    "skchr_monstr_3",
    "skchr_hodrer_1",
    "skchr_mcnist_2",
    "skchr_buildr_2",
    "skchr_pasngr_3",
    "skchr_highmo_1",
    "skchr_judge_1",
    "skchr_swllow_1",
    "skchr_ebnhlz_2",
}


def build(simdata, table, base):
    d = json.loads(simdata.read_bytes())
    table = json.loads(table.read_bytes())
    ch = d["chess"]
    sk = json.loads((base / "skill_table.json").read_bytes())["Skills"]
    checks = []
    for k, key in d["loadouts"].items():
        if k not in table or not table[k].get("visible"):
            continue
        for r in table[k]["skills"]:
            if r["skillId"] not in available:
                continue
            level = r["level"]
            t = sk[r["skillId"]]["Levels"][level - 1]
            assert t["Name"] == r["name"] and t["Duration"] == r["duration"]
            assert all(
                t["SpData"][a] == r[b]
                for a, b in [
                    ("SpCost", "spCost"),
                    ("InitSp", "initSp"),
                    ("MaxChargeTime", "maxChargeTime"),
                ]
            )
            assert r["trigger"]["rule"] in (
                "DEFAULT",
                "TAKE_DAMAGE",
                "SP_FULL",
            ) and not r["trigger"].get("customRangeGrid")
            for a, v in r["bb"].items():
                assert math.isclose(t["Blackboard"][a], v, abs_tol=1e-5), (k, a, v)
            u = copy.deepcopy(ch[k + "|" + key])
            u["loadout"].update(skillIndex=r["index"], skillIsDefault=r["isDefault"])
            u["raw"]["skill"] = r
            s = {
                f: r[f]
                for f in [
                    "name",
                    "index",
                    "skillType",
                    "durationType",
                    "duration",
                    "spCost",
                    "initSp",
                    "rangeGrid",
                    "bb",
                ]
            }
            s.update(
                id=r["skillId"],
                spType={"INCREASE_WITH_TIME": "time", "INCREASE_WHEN_ATTACK": "attack"}[
                    r["spType"]
                ],
                maxCharges=max(1, r["maxChargeTime"]),
                description=r["desc"],
                trigger={"rule": "DEFAULT", "grid": None},
                kind=None,
            )
            s["trigger"]["rule"] = r["trigger"]["rule"]
            u["skill"] = s
            new = k + "|" + str(r["index"]) + "|" + (u["loadout"]["moduleId"] or "")
            if new in ch:
                assert ch[new]["skill"]["id"] == s["id"]
            else:
                ch[new] = u
            checks.append([new, r["skillId"], level, r["name"]])

    assert len(checks) == 2 * len(available) and {r[1] for r in checks} == available
    print(len(checks), "skill choices verified")
    print(enrich(d, base))
    return d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simdata", type=Path)
    parser.add_argument(
        "chess", type=Path, help="Full chess.json including skills at selected levels"
    )
    parser.add_argument(
        "tables",
        type=Path,
        help="Directory with character_table, char_patch_table and skill_table JSON files",
    )
    parser.add_argument(
        "output", type=Path, help="New file; will not replace an existing export"
    )
    args = parser.parse_args()
    data = build(args.simdata, args.chess, args.tables)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
