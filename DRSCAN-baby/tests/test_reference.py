"""Fast regression checks against the archived reduced result, not full transport."""
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reduced_map import solve, MASS, TH

class ReducedTests(unittest.TestCase):
    def test_reference_slice(self):
        with np.load(ROOT/'reference_rates/mass_40.npz', allow_pickle=False) as data:
            x, table = data['x'], data['rates']
            for i in [0, 8, 16, 24]:
                actual = solve(x, table, float(TH[i]))
                np.testing.assert_allclose(actual[:3], data['values'][i,:3], rtol=3e-3, atol=1e-12)
            # With no initial hidden particles and zero mixing, no production.
            np.testing.assert_allclose(solve(x, table, 0)[:3], 0, atol=1e-14)
            with self.assertRaises(ValueError):
                solve(x[::-1], table, 1e-7)

    def test_archived_grid(self):
        for mass in MASS:
            with np.load(ROOT/f'reference_rates/mass_{mass:g}.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['theta'], TH)
                self.assertEqual(data['values'].shape, (25,4))
                self.assertTrue(np.all(np.isfinite(data['values'])))
                self.assertTrue(np.all(data['values'][:,0]>=0))

if __name__ == '__main__':
    unittest.main()
