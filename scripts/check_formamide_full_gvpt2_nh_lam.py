"""Ablate the same physical N-H--LAM terms in the full GVPT2 field."""
import json
from pathlib import Path
import sys

import numpy as np

from check_formamide_nh_lam import LAM, NH
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2


def switch(tensor):
    indices = np.indices(tensor.shape)
    selected = np.isin(indices, LAM).any(axis=0) & np.isin(indices, NH).any(axis=0)
    return np.where(selected, 0., tensor)


def main(root):
    host = require_compute_host()
    with np.load(root / 'harmonic_baseline/mixed_gf.npz') as data:
        m = data['mapping']
    im = np.linalg.inv(m)
    with np.load(root / 'common_curvilinear_field.npz') as d:
        f2 = m.T @ d['f2'] @ m
        f3 = np.einsum('abc,ai,bj,ck->ijk',d['f3'],m,m,m,optimize=True)
        f4 = np.einsum('abcd,ai,bj,ck,dl->ijkl',d['f4'],m,m,m,m,optimize=True)
        g0 = im @ d['g0'] @ im.T
        g1 = np.einsum('ia,jb,abc,ck->ijk',im,im,d['g1'],m,optimize=True)
        g2 = np.einsum('ia,jb,abcd,ck,dl->ijkl',im,im,d['g2'],m,m,optimize=True)
    with np.load(root / 'full_metric.npz') as d:
        scalar = float(d['scalar0'])
    cases = []
    for coupled in (True, False):
        third, fourth, first_metric, second_metric = (
            (f3,f4,g1,g2) if coupled else tuple(map(switch,(f3,f4,g1,g2))))
        result = solve_sonic_gvpt2(SonicVPT2Input(f2,third,fourth,g0,first_metric,second_metric,scalar),
                                  max_quanta=3,resonance_policy='gdv')
        pair = result.fundamentals_cm[-2:].tolist()
        if coupled:
            expected = json.loads((root / 'gvpt2_complete_metric.json').read_text())['cases'][0]['fundamentals_cm'][-2:]
            np.testing.assert_allclose(expected, pair, atol=1e-7, rtol=0)
        cases.append(dict(coupled=coupled, origins_cm=pair, harmonic_cm=result.frequencies_cm[-2:].tolist()))
    report = dict(host=host, cases=cases,
                  shift_cm=(np.array(cases[0]['origins_cm'])-cases[1]['origins_cm']).tolist())
    (root / 'nh_quadratic_reference/full_gvpt2_lam_switch.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
