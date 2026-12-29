import unittest
from pathlib import Path
from benchmark import analyze, compare


class TestScaling(unittest.TestCase):
    def test_ideal(self):
        self.assertEqual(compare(4, 400, 8, 800), (0.5, 1, 0))

    def test_saturation(self):
        self.assertEqual(compare(4, 800, 8, 800), (1, 0, 0.5))

    def test_negative_savings(self):
        self.assertLess(compare(4, 300, 8, 800)[2], 0)

    def test_bad_rates(self):
        for value in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                compare(4, value, 8, 800)

    def test_published_pair(self):
        rows = list(analyze(Path("zeco.csv"), True))
        self.assertEqual(len(rows), 30)
        self.assertAlmostEqual(rows[4][-1], 32.1, places=1)

    def test_no_holdout_leakage(self):
        from study import evaluate
        x = [8, 16, 32, 64, 128, 256]
        a, _ = evaluate(x, [100, 90, 85, 75, 65, 50])
        b, _ = evaluate(x, [100, 90, 85, 75, 65, 999])
        self.assertEqual(a, b)

    def test_known_usl(self):
        from study import forecast
        def speed(n):
            return n / (1 + .1*(n-1) + .002*n*(n-1))
        x = [1, 2, 4, 8, 16]
        self.assertAlmostEqual(forecast(x, list(map(speed, x)), 32)['USL'], speed(32))

    def test_known_amdahl(self):
        from study import forecast
        x = [1, 2, 4, 8, 16]
        y = [n / (1 + .05*(n-1)) for n in x]
        self.assertAlmostEqual(forecast(x, y, 32)['Amdahl'], 32/2.55)
