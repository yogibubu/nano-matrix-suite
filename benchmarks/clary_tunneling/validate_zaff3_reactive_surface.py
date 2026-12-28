"""Unit-aware derivative and rigid-invariance checks of the complete scalar."""
from pathlib import Path
import argparse
import socket
import sys
import numpy as np

from refit_stationary_zaff_hierarchy import configure, save


def validate(job, data, shared_code, case):
    configure(job, data, shared_code)
    sys.path.insert(0, str(job/'kinetic_code/benchmarks/clary_tunneling'))
    from rebuild_zaff3_reactive_surfaces import build_surface
    import qualify_native_transverse_response as response
    from scipy.spatial.transform import Rotation
    from matrix_chem import BOHR_TO_ANGSTROM as B
    model, raw, rows, e0, owner, rx, folder = build_surface(job, data, case)
    fitted, _, _, _, _, _ = response.build(case,
        prepared=(model, raw, rows, e0, owner, rx), output_directory=folder)
    selected = [r for r in rows if float(r['arc_A_sqrt_amu']) in (-.3, 0., .3)]
    checks = []
    rotation = Rotation.from_rotvec([.19, -.11, .07]).as_matrix()
    transform = np.kron(np.eye(len(owner.MASS)), rotation.T)
    for row in selected:
        x = np.asarray(row['xyz_A'])
        p = fitted(x)
        gradient, hessian = np.zeros(x.size), np.zeros((x.size, x.size))
        for i, delta in enumerate(np.eye(x.size)*2e-5):
            plus, minus = fitted(x+delta.reshape(x.shape)), fitted(x-delta.reshape(x.shape))
            gradient[i] = (plus.energy_hartree-minus.energy_hartree)/(4e-5)*B
            hessian[:, i] = (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(4e-5)*B
        rotated = fitted(x@rotation+[.4, -.2, .3])
        checks.append(dict(arc=row['arc_A_sqrt_amu'],
            gradient_error_hartree_per_bohr=float(np.max(abs(gradient-p.gradient_hartree_per_bohr))),
            Hessian_error_hartree_per_bohr2=float(np.max(abs(hessian-p.hessian_hartree_per_bohr2))),
            rotation_energy_error_cm=float(abs(rotated.energy_hartree-p.energy_hartree)*219474.6313632),
            rotation_gradient_error=float(np.max(abs(rotated.gradient_hartree_per_bohr-transform@p.gradient_hartree_per_bohr))),
            rotation_Hessian_error=float(np.max(abs(rotated.hessian_hartree_per_bohr2-transform@p.hessian_hartree_per_bohr2@transform.T)))))
    passed = all(r['gradient_error_hartree_per_bohr'] < 5e-9
        and r['Hessian_error_hartree_per_bohr2'] < 5e-7
        and r['rotation_energy_error_cm'] < 1e-5
        and r['rotation_gradient_error'] < 1e-8
        and r['rotation_Hessian_error'] < 1e-7 for r in checks)
    report = dict(case=case, passed=passed, checks=checks, source_PES_calls=0,
                  geometry_unit='angstrom', output_derivative_length_unit='bohr')
    save(folder/'scalar_numerical_validation.json', report)
    print('ZAFF3_SCALAR_VALIDATION', case, report, flush=True)
    if not passed:
        raise ValueError('complete scalar derivative or invariance check failed')


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'data', 'shared-code'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--case', choices=['OH_CH4', 'H_NH3'], required=True)
    args = parser.parse_args()
    validate(args.job, args.data, args.shared_code, args.case)
