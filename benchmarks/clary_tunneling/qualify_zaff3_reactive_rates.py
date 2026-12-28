"""Same-statistics kinetic qualification of newly certified ZAFF3 parents.

Run only on Oracle. Preserve the measured stationary quartics, finite LAM
spectra and converged Wang--Landau measure, and reacquire only fitted-potential
path derivatives. Source PES rates are computed with the identical protocol.
"""
from pathlib import Path
import argparse
import socket
import sys

from refit_stationary_zaff_hierarchy import configure


def run(job, data, shared_code, case):
    configure(job, data, shared_code)
    sys.path.insert(0, str(job/'kinetic_code/benchmarks/clary_tunneling'))
    from rebuild_zaff3_reactive_surfaces import build_surface
    import qualify_native_transverse_response as response
    import qualify_oh_ch4_local_native_rates as comparison

    model, raw, rows, e0, owner, rx, folder = build_surface(job, data, case)
    print('ZAFF3_SURFACE_READY', case, len(rows), flush=True)
    fitted, _, raw, owner, folder, _ = response.build(case,
        prepared=(model, raw, rows, e0, owner, rx), output_directory=folder)
    print('ZAFF3_TRANSVERSE_RESPONSE_READY', case, flush=True)
    # Use the benchmark root's lexical path through its docs symlink. The
    # archived node protocol stores paths relative to that root.
    folder = comparison.ROOT/'docs/reports/zaff3_reactive_kinetics_20261028'/case
    comparison.CASE, comparison.MASS, comparison.FOLDER = case, owner.MASS, folder
    comparison.identity_extra_files = [
        Path(__file__).resolve(),
        job/'rebuild_zaff3_reactive_surfaces.py',
        job/'refit_stationary_zaff_hierarchy.py',
        job/'shared_geometry/matrix_zaff/primitive_second_derivative.py',
        job/'shared_geometry/matrix_smith/frozen_gic_realization.py',
        job/'consumer/stationary_zaff_refit.py',
        job/'consumer/irc_hessian_refinement.py',
        job/'kinetics_zaff_owner_20261028_sha256.json']
    roles = ['reactant', 'TS', 'OH', 'CH3', 'H2O'] if case == 'OH_CH4' else ['reactant', 'TS', 'NH2', 'H2']
    for role in roles:
        comparison.identity_extra_files.extend(job/'output'/case/role/name for name in
            ('ZAFF0.json', 'ZAFF_refit_coefficients.npz', 'qualification.json'))
    fields = comparison.acquire_fields(fitted, raw)
    if fields['failed']:
        raise ValueError('all original kinetic nodes required: '+str(fields['failed']))
    import compute_reference_lam_rates as statistics
    from qualify_adiabatic_lam_sam_oracle import portable_frozen_measure
    original_measure = statistics.frozen_measure
    def checked_measure(model, states, shell, source_folder):
        try:
            return original_measure(model, states, shell, source_folder)
        except ValueError as error:
            if str(error) != 'frozen WL input identity differs':
                raise
            return portable_frozen_measure(model, states, shell, source_folder,
                reference_path=source_folder/'wagner_request.npz',
                validation_path=folder/'portable_WL_identity.json')
    statistics.frozen_measure = checked_measure
    comparison.rates()


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'data', 'shared-code'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--case', choices=['OH_CH4', 'H_NH3'], required=True)
    args = parser.parse_args()
    run(args.job, args.data, args.shared_code, args.case)
