"""Scientific equivalence/zero-jet audit of the stable periodic evaluator."""
from pathlib import Path
from math import factorial
import json, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_hermite import angular_features, _laurent


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific audit only')
    theta = np.array([.1, .4, 1., 2., 3.]); zero = equivalence = leading = reflection = periodicity = 0.
    for power in range(13):
        for order in range(5):
            stable = angular_features(theta[:, None], [[power]], [1.], [order])[:, 0]
            reference = np.real(sum(c*(1j*n)**order*np.exp(1j*n*theta) for n, c in _laurent(power)))
            equivalence = max(equivalence, float(np.max(abs(stable-reference)/np.maximum(1., abs(reference)))))
            at_zero = angular_features(np.zeros((1, 1)), [[power]], [1.], [order])[0, 0]
            if power > order: zero = max(zero, float(abs(at_zero)))
            if power == order: leading = max(leading, float(abs(at_zero-factorial(power))))
            negative = angular_features(-theta[:, None], [[power]], [1.], [order])[:, 0]
            reflection = max(reflection, float(np.max(abs(negative-(-1)**(power+order)*stable)/np.maximum(1., abs(stable)))))
            shifted = angular_features((theta+2*np.pi)[:, None], [[power]], [1.], [order])[:, 0]
            periodicity = max(periodicity, float(np.max(abs(shifted-stable)/np.maximum(1., abs(stable)))))
    report = dict(schema='matrix.benchmark.periodic_feature_equivalence.v1', new_QM=0, powers_through=12, derivatives_through=4,
        reference_zero_jet_error=zero, leading_derivative_error=leading, Laurent_equivalence_relative_error=equivalence,
        reflection_relative_error=reflection, periodicity_relative_error=periodicity,
        qualified=bool(zero == 0 and leading == 0 and equivalence < 1e-8 and reflection < 1e-10 and periodicity < 1e-10))
    (ROOT/'global_angular_chart'/'periodic_feature_audit.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report), flush=True)
    if not report['qualified']: raise ValueError('Periodic feature equivalence audit failed')


if __name__ == '__main__': main()
