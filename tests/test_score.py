import unittest
from functools import partial
import numpy as np
from score_v2 import evaluate, Fixed, Adaptive, _Casino, _play, FAMILIES


class Scoring(unittest.TestCase):
    def test_anchor(self):
        r = evaluate(partial(Fixed, ratio=15))
        self.assertEqual(r.games, 768)
        self.assertEqual((r.gain, r.low, r.high, r.without_best), (0, 0, 0, 0))

    def test_tape(self):
        c = _Casino([40, 8, 1])
        self.assertEqual([c.play_machine(i) for i in (2, 2, 0)], [40, 40, 8])
        for bad in (-1, 3, 0.5):
            with self.assertRaises((ValueError, TypeError)):
                c.play_machine(bad)

    def test_exactly_one(self):
        class Bad:
            def __init__(self, casino, n):
                self.casino = casino
            def play(self):
                for _ in range(calls):
                    self.casino.play_machine(0)
        for calls in (0, 2):
            with self.assertRaises(ValueError):
                _play(Bad, [1, 2])

    def test_reference_order_independent(self):
        class Reverse(Fixed):
            def __init__(self, casino, total_play):
                super().__init__(casino, total_play, 15)
                self.n = total_play
            def play(self):
                mid = self.n-1-self.t if self.t < self.k else self.mid
                x = self.casino.play_machine(mid)
                if x > self.best:
                    self.best, self.mid = x, mid
                self.t += 1
        self.assertEqual(evaluate(Reverse, repeats=4).gain, 0)

    def test_repeatability_and_progress(self):
        events = []
        r = evaluate(Adaptive, repeats=4, on_progress=lambda d, t: events.append((d, t)))
        self.assertEqual(events[-1], (48, 48))
        self.assertEqual(r, evaluate(Adaptive, repeats=4))
        self.assertNotEqual(r.by_family, evaluate(Adaptive, repeats=4, seed=100).by_family)
        self.assertAlmostEqual(r.gain, r.coins_per_100 - r.reference_per_100)
        self.assertAlmostEqual(r.gain, np.mean(list(r.by_family.values())))
        self.assertEqual(tuple(r.by_family), FAMILIES)
        self.assertLessEqual(r.low, r.gain)
        self.assertGreaterEqual(r.high, r.gain)
