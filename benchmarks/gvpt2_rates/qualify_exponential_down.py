"""Compare log-domain normalization with a pinned public RMG source fragment.

The independently fetched reference is executed only after its exact SHA256
has been checked. Extended precision allows the reference's density ratios
to span the full production DOS without double-precision overflow.
"""
from pathlib import Path
import argparse, hashlib, json, platform, sys, textwrap
import numpy as np
import mpmath as mp
from scipy.constants import Boltzmann, c, h
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.collisional_energy_transfer import single_exponential_down_generator

REFERENCE_SHA256 = '6b21e03d613e6de1382807aae3ee5870206c4d09212bd38ae6ba55d5095aa37e'
REFERENCE_URL = 'https://raw.githubusercontent.com/ReactionMechanismGenerator/RMG-Py/main/rmgpy/pdep/collision.pyx'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('reference-source', 'density-reference', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--compute-host', required=True)
    a = parser.parse_args()
    if platform.node() != a.compute_host:
        raise RuntimeError('unqualified compute host')
    source = a.reference_source.read_bytes()
    if hashlib.sha256(source).hexdigest() != REFERENCE_SHA256:
        raise ValueError('unreviewed reference-source version')
    source = source.decode()
    fragment = textwrap.dedent(source[source.index('        # Determine unnormalized entries'):source.index('        # This method is described')])
    with np.load(a.density_reference) as z:
        energy = z['energy_cm']; logrho = np.log(np.maximum(z['state_mass'], np.finfo(float).tiny))
    cases = [('uniform', np.arange(0., 5001., 100.), np.zeros(51), 313., 300.),
        ('growing_DOS', np.arange(0., 5001., 100.), np.log1p(np.arange(0., 5001., 100.))**2, 500., 1000.)]
    cases += [(f'production_DOS_scale_{scale:g}', energy, logrho, 313., scale) for scale in (100., 300., 1000.)]
    rows = []
    mp.mp.dps = 50
    for name, e, logdensity, temperature, scale in cases:
        environment = dict(start=0, n_grains=len(e), p0=np.full((len(e), len(e)), mp.mpf(0), dtype=object),
            e_list=np.array([mp.mpf(float(v)) for v in e], dtype=object),
            rho=np.array([mp.exp(mp.mpf(float(v))) for v in logdensity], dtype=object),
            alpha=mp.mpf(1)/scale, beta=mp.mpf(h*c*100/(Boltzmann*temperature)), exp=mp.exp, CollisionError=ArithmeticError)
        exec(compile(fragment, '<pinned RMG collision normalization>', 'exec'), environment)
        expected = np.asarray(environment['p0'], float)
        calculated = single_exponential_down_generator(e, logdensity, bath_temperature_K=temperature,
            downward_scale_cm=scale, collision_frequency_s_inverse=1.).toarray()
        error = float(np.max(abs(expected-calculated)))
        if not np.isfinite(error) or error > 2e-12:
            raise AssertionError((name, error))
        probability = calculated+np.eye(len(e))
        logpi = logdensity-h*c*100*e/(Boltzmann*temperature)
        pi = np.exp(logpi-logpi.max()); pi /= pi.sum()
        rows.append(dict(case=name, grains=len(e), scale_cm=scale, maximum_absolute_reference_difference=error,
            maximum_column_sum_error=float(abs(calculated.sum(0)).max()),
            minimum_collision_probability=float(probability.min()),
            maximum_detailed_balance_flux_error=float(abs(probability*pi[None, :]-probability.T*pi[:, None]).max())))
    result = dict(qualified=True, host=platform.node(), reference_URL=REFERENCE_URL,
        reference_SHA256=REFERENCE_SHA256, reference_arithmetic='mpmath 50 decimal digits; pinned RMG normalization code unchanged',
        density_reference_SHA256=hashlib.sha256(a.density_reference.read_bytes()).hexdigest(), records=rows)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
