import unittest
from dataclasses import replace
from functools import partial

from calibrate import calibration
from grading import STANDARDS, _points, grade
from score_v2 import Fixed, evaluate


class Grading(unittest.TestCase):
    def test_piecewise_linear_and_caps(self):
        values = [-1, 10, 20, 30, 35, 40, 100]
        self.assertEqual([_points(x, 10, 30, 40) for x in values], [0, 0, 30, 60, 80, 100, 100])
        for bad in (30, 29, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _points(40, 10, 30, bad)

    def test_official_papers(self):
        for seed, repeats in [(42, 4), (42, 64), (20261218, 64)]:
            with self.subTest(seed=seed, repeats=repeats):
                low = evaluate(partial(Fixed, ratio=100), seed=seed, repeats=repeats)
                mid = evaluate(partial(Fixed, ratio=15), seed=seed, repeats=repeats)
                self.assertEqual(grade(low).score, 0)
                self.assertEqual(grade(mid).score, 60)
                target = STANDARDS[mid.fingerprint]
                self.assertEqual(grade(replace(mid, player_means=target)).score, 100)
                # A single high payout family can move 60 to at most 70.
                mixed = replace(mid, player_means=(*mid.fixed_means[:3], 10000))
                result = grade(mixed)
                self.assertEqual(result.score, 70)
                self.assertGreater(result.margins["稀有高奖"], 0)

    def test_custom_paper_requires_matching_profile(self):
        mid = evaluate(partial(Fixed, ratio=15), seed=77, repeats=4)
        high = replace(mid, player_means=tuple(x+100 for x in mid.fixed_means))
        custom = calibration(high)
        self.assertEqual(grade(mid, custom).score, 60)
        self.assertEqual(grade(high, custom).score, 100)
        for profile in (None, "broken", "bad:1,2,3,4", mid.fingerprint+":1,2"):
            with self.assertRaises(ValueError):
                grade(mid, profile)
        with self.assertRaises(ValueError):
            calibration(mid)
        other = evaluate(partial(Fixed, ratio=15), seed=77, repeats=5)
        with self.assertRaises(ValueError):
            grade(other, custom)
