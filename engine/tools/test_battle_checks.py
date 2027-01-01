import unittest
from battle_checks import bond_rows, buildable_cells, wave_counts, summarize


class BattleChecks(unittest.TestCase):
    def test_temporary(self):
        row = bond_rows(bytes.fromhex("0001 01 0140 0008 01 03"))[1]
        self.assertEqual((row["stack_count"], row["stack_tmp"]), (328, 8))
        with self.assertRaises(ValueError):
            bond_rows(bytes.fromhex("0001 01"))

    def test_instances(self):
        r = dict(id="a", uids=[1], count=1, index=255, inst=3)
        ex = [dict(enemyKey="a", count=1, inst=3)]
        self.assertEqual(wave_counts({1: [r]}, 1, ex), {"a": 1})
        with self.assertRaises(ValueError):
            wave_counts({1: [r], 2: [r]}, 1, ex)
        with self.assertRaises(ValueError):
            wave_counts({1: [r]}, 1, [])

    def test_cells(self):
        t = dict(
            rows=["a" * 10] * 13,
            legend={"a": dict(buildable="ALL", tileKey="ground")},
            devices=[
                dict(row=12, col=3, role="crate"),
                dict(row=9, col=9, role="platform", key="raised"),
            ],
        )
        c = buildable_cells(t)
        self.assertNotIn((0, 0), c)
        self.assertEqual(c[6, 3], "raised")

    def test_thresholds(self):
        r = summarize([(1, 64, 64), (0, 1, 1), (2, 0, 0)])
        self.assertEqual(
            (r["misses"], r["false_alarms"], r["majority_errors"], r["exact"]),
            (1, 1, 1, 2),
        )
