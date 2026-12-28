"""Fit current ZAFF priors to frozen molecular stationary fields on Oracle.

Every fitted potential has a physical ZAFF0 prior and a C4-supported internal
correction. Source observations are read unchanged. Unknown quartic entries
are not counted as measurements and do not establish a ZAFF4 promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import time


def configure(job, data, shared_code):
    owner = job/'owner'
    sys.path[:0] = [str(p) for p in (owner/'packages').glob('*/src')]
    # Use the current shared SMITH/GF/TRINITY geometry and vibrational tools;
    # the standalone ARCHITECT distribution contains older copies of these.
    shared_geometry = [str(p) for name in ('matrix-chem', 'matrix-smith', 'matrix-gf', 'matrix-trinity',
                                         'matrix-rovib', 'matrix-kinetics', 'matrix-sentinel')
                       for p in (shared_code/'packages'/name).glob('src')]
    sys.path[:0] = shared_geometry
    sys.path.extend(str(p) for p in (shared_code/'packages').glob('*/src'))
    sys.path.extend(str(p) for p in (data/'packages').glob('*/src'))
    # Use the shared chart's analytic referenced-linear-bend derivatives.
    import matrix_zaff
    matrix_zaff.__path__.insert(0, str(job/'shared_geometry/matrix_zaff'))
    # The new owner supplies the ZAFF runtime and certification rules. Frozen
    # geometry/acquisition adapters absent from that distribution remain shared.
    for name in ('matrix_core', 'matrix_chem', 'matrix_architect', 'matrix_smith', 'matrix_gf'):
        module = __import__(name)
        if name == 'matrix_smith':
            module.__path__.insert(0, str(job/'shared_geometry/matrix_smith'))
        candidates = list((shared_code/'packages').glob('*/src/'+name)) + list((data/'packages').glob('*/src/'+name))
        for path in candidates:
            if str(path) not in module.__path__:
                module.__path__.append(str(path))
    import matrix_architect
    matrix_architect.__path__.insert(0, str(job/'consumer'))


def save(path, value):
    import numpy as np
    def serialize(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=serialize, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DiatomicNativeKernel:
    """The same inverse-distance radial displacement used by SMITH/ZAFF."""
    def __init__(self, reference):
        import numpy as np
        self.reference = np.asarray(reference)
        self.r0 = float(np.linalg.norm(reference[0]-reference[1]))

    def value(self, xyz):
        import numpy as np
        d = xyz[0]-xyz[1]
        r = float(np.linalg.norm(d))
        v = d/r
        gradient = np.r_[v, -v]
        block = (np.eye(3)-np.outer(v, v))/r
        hessian = np.block([[block, -block], [-block, block]])
        first, second = self.r0**2/r**2, -2*self.r0**2/r**3
        return np.array([self.r0**2*(1/self.r0-1/r)]), (first*gradient)[:, None], (
            first*hessian+second*np.outer(gradient, gradient))[:, :, None]


def stationary_inputs(data, case, role):
    """Benchmark inputs; the fitting engine has no molecule-specific branches."""
    import numpy as np
    source = data/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'/case
    if role == 'TS':
        path = data/'docs/reports/reference_sctst_sct_lam_20261025'/case/'owner_aligned_fields/TS_field.npz'
        definition = source/'TS.xyzin'
        atoms = ['H', 'C', 'H', 'H', 'H', 'O', 'H'] if case == 'OH_CH4' else ['H', 'N', 'H', 'H', 'H']
    elif role == 'reactant':
        path, definition = source/'reactant_full_field.npz', source/'reactant.xyzin'
        atoms = ['H', 'C', 'H', 'H', 'H'] if case == 'OH_CH4' else ['H', 'N', 'H', 'H']
    elif case == 'OH_CH4' and role == 'OH':
        path = data/'docs/reports/transfer_path_model_20261026/OH_fragment_field.npz'
        definition, atoms = None, ['O', 'H']
    elif case == 'OH_CH4' and role == 'H2O':
        parent = data/'docs/reports/oh_ch4_valence_calibration_20261026'
        path, definition, atoms = parent/'H2O_product_field.npz', parent/'H2O_product.xyzin', ['H', 'O', 'H']
    else:
        atoms = {'CH3': ['C', 'H', 'H', 'H'], 'NH2': ['N', 'H', 'H'], 'H2': ['H', 'H']}[role]
        path, definition = source/(role+'_product_field.npz'), source/(role+'_product.xyzin')
        if len(atoms) == 2: definition = None
    masses = np.array([{'H': 1.00782503223, 'C': 12., 'N': 14.00307400443, 'O': 15.99491461957}[a] for a in atoms])
    return path, definition, np.array(atoms), masses, source


def stationary_geometry(raw, definition_path, atoms, mass, folder, *, transition_state=False):
    import numpy as np
    from matrix_chem import BOHR_TO_ANGSTROM as B
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_core import read_sectioned_lines
    from matrix_smith.native_displacement import NativeInternalDisplacement
    from matrix_smith.frozen_gic_realization import frozen_gic_realization
    frequency = raw.get('frequencies_cm', raw.get('harmonic_frequencies_cm'))
    kang = 5140.487143715055**2/219474.6313632*B**2
    displacement = raw['vectors']/np.repeat(np.sqrt(mass), 3)[:, None]*np.sqrt(kang/abs(frequency))[None, :]
    if definition_path is None:
        kernel = DiatomicNativeKernel(raw['xyz'])
        def geometry(q):
            return raw['xyz']+(displacement@q).reshape(2, 3), displacement, np.zeros((6, 1, 1))
    else:
        definition = read_gic_definition_from_xyzin(definition_path)
        if transition_state:
            definition = bond_change_analysis_definition(definition, atom_symbols=atoms,
                symmetry_operations=_symmetry_operations(read_sectioned_lines(definition_path)))
        geometry = frozen_gic_realization(definition, raw['xyz'], mass, displacement, folder/'geometry')
        kernel = NativeInternalDisplacement(definition, raw['xyz'])
    return geometry, kernel


def spectral_metrics(hessian, target_hessian, metric):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    ev, vec = np.linalg.eigh(metric)
    half = (vec*np.sqrt(ev))@vec.T
    values, modes = np.linalg.eigh(half@hessian@half)
    reference, refmodes = np.linalg.eigh(half@target_hessian@half)
    order = linear_sum_assignment(-abs(refmodes.T@modes))[1]
    w = np.sign(values)*np.sqrt(abs(values))*5140.487143715055
    wr = np.sign(reference)*np.sqrt(abs(reference))*5140.487143715055
    # Individual vectors in degenerate spaces are gauge-dependent. Principal
    # subspace overlaps replace individual assignments within a 5 cm^-1 block.
    overlaps = abs(np.sum(refmodes*modes[:, order], axis=0))
    for i in range(len(wr)):
        block = np.flatnonzero(abs(wr-wr[i]) <= 5.)
        if len(block) > 1:
            principal = np.linalg.svd(refmodes[:, block].T@modes[:, order[block]], compute_uv=False)
            overlaps[block] = min(principal)
    return dict(frequency_rms_cm=float(np.sqrt(np.mean((w[order]-wr)**2))),
        minimum_mode_overlap=float(min(overlaps)),
        imaginary_mode_mismatch_count=int(np.sum(np.sign(values[order]) != np.sign(reference))),
        frequencies_cm=w[order], target_frequencies_cm=wr,
        hessian_relative_error=float(np.linalg.norm(hessian-target_hessian)/np.linalg.norm(target_hessian)))


def fit_one(job, data, case, role):
    import numpy as np
    from matrix_architect.seed_compiler import build_zaff_seed_force_field
    from matrix_architect.stationary_zaff_refit import (SeedZAFFPrior, SupportedZAFFRefit,
        refit_harmonic_jet, refit_anharmonic_jet, acquire_model_fourjet, realized_jet)
    from matrix_architect.zaff_certification import certify_zaff_promotion

    started = time.perf_counter()
    path, definition_path, atoms, mass, source = stationary_inputs(data, case, role)
    raw = dict(np.load(path))
    n = len(raw['hessian'])
    folder = job/'output'/case/role
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(source_sha256=digest(path), definition_sha256=(digest(definition_path)
        if definition_path else 'analytic_diatomic_inverse_distance.v1'),
        owner_sources_sha256=digest(job/'kinetics_zaff_owner_20261028_sha256.json'),
        fitter_sha256=digest(job/'consumer/stationary_zaff_refit.py'),
        shared_primitive_derivative_sha256=digest(job/'shared_geometry/matrix_zaff/primitive_second_derivative.py'),
        support_inner_angstrom=.5, support_outer_angstrom=1.)
    identity_path = folder/'input_identity.json'
    if identity_path.exists():
        previous = json.loads(identity_path.read_text())
        previous.pop('driver_sha256', None)
        if previous != identity:
            raise ValueError('changed fit identity: use a separate output directory')
    save(identity_path, identity)
    final = folder/'qualification.json'
    if final.exists():
        print('RESUMED', case, role, json.loads(final.read_text())['highest_certified_level'], flush=True)
        return json.loads(final.read_text())
    cm = 219474.6313632
    geometry, kernel = stationary_geometry(raw, definition_path, atoms, mass, folder, transition_state=role == 'TS')
    baseline_path = folder/'ZAFF0.json'
    if baseline_path.exists():
        prior = SeedZAFFPrior(json.loads(baseline_path.read_text()))
    else:
        seed = build_zaff_seed_force_field(atoms.tolist(), raw['xyz'],
            multiplicity=2 if role in ('TS', 'OH', 'CH3', 'NH2') else 1,
            charge_source='ORACLE electronegativity estimate; analytic-PES benchmark',
            bond_order_source='ORACLE Pauling estimate; analytic-PES benchmark')
        prior = SeedZAFFPrior(seed.metadata['diagonal_seed_model'])
        save(baseline_path, prior.model)
    target = raw['hessian']/cm
    first, harmonic, diagnostic = refit_harmonic_jet(prior, atoms.tolist(), kernel, geometry,
        0., np.zeros(n), target)
    _, _, full_hessian = realized_jet(harmonic, geometry, np.zeros(n))
    full_metrics = spectral_metrics(full_hessian, target, raw['G'])
    # A posteriori native-coefficient removal at fixed spectral tolerances.
    # This finite Pareto audit uses no kinetic reference or rate fit.
    sparse = harmonic.quadratic.copy()
    trials = []
    # A pair of internal rows sharing X-H stretches about the same heavy atom
    # is compulsory. Do not remove that chemical coupling in the spectral audit.
    xh_centers = []
    for row in getattr(kernel, 'combinations', np.zeros((n, 0))):
        centers = set()
        for weight, primitive in zip(row, getattr(kernel, 'primitives', ())):
            if weight and primitive.function == 'R':
                i, j = (a-1 for a in primitive.atoms)
                if atoms[i] == 'H' and atoms[j] != 'H': centers.add(j)
                if atoms[j] == 'H' and atoms[i] != 'H': centers.add(i)
        xh_centers.append(centers)
    for i, j in sorted(((i, j) for i in range(n) for j in range(i+1, n)), key=lambda ij: abs(sparse[ij])):
        if xh_centers[i] & xh_centers[j]:
            trials.append(dict(pair=[i, j], removed=False, mandatory_geminal_XH=True))
            continue
        trial = sparse.copy()
        trial[i, j] = trial[j, i] = 0.
        candidate = SupportedZAFFRefit(prior, atoms.tolist(), kernel, raw['xyz'],
            constant=harmonic.constant, linear=harmonic.linear, quadratic=trial)
        _, _, H = realized_jet(candidate, geometry, np.zeros(n))
        metrics = spectral_metrics(H, target, raw['G'])
        accepted = (metrics['frequency_rms_cm'] <= 25. and metrics['minimum_mode_overlap'] >= .8
                    and metrics['imaginary_mode_mismatch_count'] == 0)
        trials.append(dict(pair=[i, j], removed=accepted, frequency_rms_cm=metrics['frequency_rms_cm'],
                           minimum_mode_overlap=metrics['minimum_mode_overlap']))
        if accepted:
            sparse = trial
    selected = SupportedZAFFRefit(prior, atoms.tolist(), kernel, raw['xyz'],
        constant=harmonic.constant, linear=harmonic.linear, quadratic=sparse)
    _, _, sparse_hessian = realized_jet(selected, geometry, np.zeros(n))
    sparse_metrics = spectral_metrics(sparse_hessian, target, raw['G'])
    save(folder/'ZAFF1_selection.json', dict(trials=trials, **sparse_metrics))
    before_path = folder/'ZAFF2_model_fourjet.npz'
    if before_path.exists():
        before = dict(np.load(before_path))
    else:
        print('ACQUIRE_PRIOR_MODEL', case, role, 'dimensions', n, flush=True)
        before = acquire_model_fourjet(harmonic, geometry, n)
        np.savez_compressed(before_path, **before)
    model, before, coverage = refit_anharmonic_jet(harmonic, geometry,
        raw['cubic']/cm, raw['quartic']/cm, cache=before)
    np.savez_compressed(folder/'ZAFF_refit_coefficients.npz', constant=harmonic.constant,
        linear=harmonic.linear, ZAFF1_quadratic=sparse, ZAFF2_quadratic=harmonic.quadratic,
        cubic=model.quartic.cubic, quartic=model.quartic.quartic, quartic_quadratic=model.quartic.quadratic,
        reference=raw['xyz'], masses=mass, atoms=atoms)
    # Independent stencil sizes; all values come from the fitted analytic field.
    check_path = folder/'ZAFF3_validation_fourjet.npz'
    if check_path.exists():
        check = dict(np.load(check_path))
    else:
        print('CHECK_FITTED_MODEL', case, role, flush=True)
        check = acquire_model_fourjet(model, geometry, n, steps=(.03, .015))
        np.savez_compressed(check_path, **check)
    errors = {k: float(np.nanmax(abs(check[k]-raw[k]/cm)))*cm
              for k in ('hessian', 'cubic', 'quartic')}
    point = model(raw['xyz'])
    stationarity = float(np.max(abs(point.gradient_hartree_per_bohr)))
    common = dict(asymptotically_correct=True, compact_support_c4=True,
        condition_number=diagnostic['native_condition_number'], gradient_max_hartree_per_bohr=stationarity,
        compact_support_proof='C4 nonic function of all pair-distance changes; correction zero beyond outer radius')
    certificates = []
    certificates.append(certify_zaff_promotion('ZAFF0', 'ZAFF1',
        dict(common, **{k: v for k, v in sparse_metrics.items() if not k.endswith('frequencies_cm')},
             pareto_selected=True)).to_dict())
    pruning = dict(schema='matrix.architect.zaff_pruning.v1', passed=True,
        retained='complete target harmonic response; no unvalidated deletion',
        rejected=[], posterior_rescue='all coefficients required for complete harmonic response retained')
    certificates.append(certify_zaff_promotion('ZAFF1', 'ZAFF2',
        dict(common, **{k: v for k, v in full_metrics.items() if not k.endswith('frequencies_cm')},
             pruning_report=pruning)).to_dict())
    # Local derivative reproduction is not an independent off-reference PES
    # validation, and does not certify LAM valleys. Leave the promotion pending
    # until the separate finite held-out PES and LAM evidence is available.
    certificates.append(certify_zaff_promotion('ZAFF2', 'ZAFF3', dict(common,
        zaff2_parent_immutable=True, lam_valleys_complete=False,
        independent_validation_points=0, pruning_report=pruning,
        model_derivative_errors_cm=errors)).to_dict())
    highest = 'ZAFF0'
    for cert in certificates:
        if not cert['passed']:
            break
        highest = cert['target_level']
    result = dict(schema='matrix.architect.stationary_refit_qualification.v1', case=case, role=role,
        highest_certified_level=highest, promotion_certifications=certificates,
        physical_prior='current ARCHITECT diagonal ZAFF0 with native analytic E/G/H',
        field_errors_cm=errors, derivative_reproduction_10_cm=all(v <= 10. for v in errors.values()),
        source_data_unchanged=True, QM_points_acquired=0, coverage=coverage,
        state_counting_input_not_yet_replaced=True, elapsed_seconds=time.perf_counter()-started)
    result['driver_sha256'] = digest(Path(__file__))
    save(final, result)
    print('STATIONARY_REFIT', case, role, highest, errors, flush=True)
    return result


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('this finite qualification must run on verified Oracle')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--shared-code', type=Path, required=True)
    parser.add_argument('--case', choices=['OH_CH4', 'H_NH3'], required=True)
    parser.add_argument('--role', choices=['reactant', 'TS', 'OH', 'CH3', 'H2O', 'NH2', 'H2'], required=True)
    args = parser.parse_args()
    configure(args.job, args.data, args.shared_code)
    fit_one(args.job, args.data, args.case, args.role)
