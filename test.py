import unittest

import numpy as np

from aco import aco_r
from functions import himmelblau, HIMMELBLAU_BOUNDS
from nelder_mead import nelder_mead
from optimizer import optimize


class OptimizerTests(unittest.TestCase):
    def test_budget_and_history(self):
        # Проверяем соответствие счётчика NFE фактическому количеству вызовов целевой функции
        for method in (aco_r, optimize, self.local):
            for budget in (1, 2, 3, 4, 39, 60, 61, 100, 10000):
                points = []

                def f(x):
                    points.append(x.copy())
                    return himmelblau(x)

                result = method(f, HIMMELBLAU_BOUNDS, max_nfe=budget, seed=42)
                self.assertEqual(len(points), result['nfe'])
                self.assertLessEqual(result['nfe'], budget)
                self.assertTrue(np.all(np.abs(points) <= 5))
                self.assertEqual(len(result['history']), result['nfe'])
                self.assertTrue(np.all(np.diff(result['history']) <= 0))
                self.assertEqual(result['f'], min(map(himmelblau, points)))
                self.assertEqual(result['f'], himmelblau(result['x']))
                self.assertEqual(len(result['trajectory']), len(result['trajectory_nfe']))
                self.assertTrue(np.all(np.diff(result['trajectory_nfe']) > 0))

    @staticmethod
    def local(f, bounds, max_nfe, seed):
        lower, upper = np.asarray(bounds).T
        x0 = np.random.default_rng(seed).uniform(lower, upper)
        return nelder_mead(f, x0, bounds, max_nfe)

    def test_reproducibility(self):
        for method in (aco_r, optimize, self.local):
            first = method(himmelblau, HIMMELBLAU_BOUNDS, max_nfe=1000, seed=42)
            second = method(himmelblau, HIMMELBLAU_BOUNDS, max_nfe=1000, seed=42)
            np.testing.assert_array_equal(first['x'], second['x'])
            self.assertEqual(first['history'], second['history'])
            self.assertEqual(first['nfe'], second['nfe'])

    def test_hybrid_switch(self):
        result = optimize(himmelblau, HIMMELBLAU_BOUNDS, seed=42)
        self.assertEqual(result['switches'], [60])
        self.assertEqual(result['snapshot_nfe'], [40, 60])
        self.assertLessEqual(result['f'], 1e-4)

    def test_other_function(self):
        def sphere(x):
            return np.sum((x - np.array([0.3, -0.2]))**2)

        result = optimize(sphere, [(-1, 1), (-1, 1)], seed=7)
        self.assertLess(result['f'], 1e-12)

    def test_narrow_bounds(self):
        result = nelder_mead(lambda x: np.sum(x**2), [0.1, 0.1],
                             [(-0.1, 0.1), (-0.1, 0.1)], step=0.5)
        self.assertLess(result['f'], 1e-12)


if __name__ == '__main__':
    unittest.main()
