#!/usr/bin/env python3
"""Compare a computed reference scan to its archive, ignoring RHS call counts."""
import argparse
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--rtol', type=float, default=3e-3)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    if not np.isfinite(args.rtol) or args.rtol<=0: p.error('invalid rtol')
    reference = {f.name: f for f in (ROOT/'reference_rates').glob('mass_*.npz')}
    files = sorted(args.directory.glob('mass_*.npz'))
    names = {f.name for f in files}
    if not names or not names<=reference.keys() or (not args.allow_partial and names!=reference.keys()):
        p.error('expected the eight archived mass tables (or --allow-partial)')
    result = {}
    for f in files:
        with np.load(f, allow_pickle=False) as got, np.load(reference[f.name], allow_pickle=False) as ref:
            np.testing.assert_array_equal(got['theta'], ref['theta'])
            np.testing.assert_allclose(got['values'][:,:3], ref['values'][:,:3], rtol=args.rtol, atol=1e-12)
            result[f.name] = {'all_values_exact':bool(np.array_equal(got['values'],ref['values'])),
                              'rates_exact':bool(np.array_equal(got['rates'],ref['rates'])),
                              'grid_exact':bool(np.array_equal(got['x'],ref['x'])),
                              'max_relative_DeltaNeff':float(np.max(np.abs(got['values'][:,0]/ref['values'][:,0]-1)))}
    b = args.directory/'boundaries.json'
    if b.exists():
        actual = json.loads(b.read_text())['rows']
        ref = json.loads((ROOT/'reference_boundaries.json').read_text())['rows']
        np.testing.assert_array_equal([r['M_K_GeV'] for r in actual],[r['M_K_GeV'] for r in ref])
        result['boundaries'] = {}
        for key in ('sin_theta_tau_mix_1','sin_theta_tau_late_1'):
            a = np.array([r[key] for r in actual]); r = np.array([v[key] for v in ref])
            np.testing.assert_allclose(a,r,rtol=args.rtol,atol=0)
            result['boundaries'][key] = float(np.max(np.abs(a/r-1)))
    print(json.dumps(result, indent=2))

if __name__=='__main__': main()
