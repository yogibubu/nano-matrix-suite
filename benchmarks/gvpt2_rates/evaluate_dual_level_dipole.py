"""Replace Cartesian D1 in a composite property and evaluate saved polyads.

D2 and D3 are retained in the rectilinear source frame. The complete surface
is then transported to curvilinear coordinates and the final fitted modes.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / 'packages').glob('*/src'))]
from matrix_gaussian.parsers import read_gaussian_log_dipole_derivatives, read_gaussian_log_geometry
from matrix_chem.topology.elements import atomic_number
from matrix_trinity.property_basis_transfer import linear_matched_basis_transfer, transport_cartesian_dipole_derivatives
from matrix_trinity.curvilinear_rechart import rechart_rectilinear_field, rechart_property_derivatives
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives, IR_TRANSITION_FACTOR
from matrix_trinity.spectroscopic_inference import transform_property_derivatives, SelectedTransitionWorkspace, electric_dipole_rates
from matrix_trinity.field_symmetry import canonical_actions, invariant_tensor
from matrix_trinity.targeted_polyads import _decode
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from infer_scaled_transitions import ScaledTransitionEvaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-field', 'coordinate-jets', 'fit-directory', 'comparison-directory', 'dipole-log', 'atom-map', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--maximum-geometry-rms-angstrom', type=float, default=.05)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    source = np.load(args.source_field)
    jets = np.load(args.coordinate_jets)
    permutation = np.asarray(json.loads(args.atom_map.read_text())['atom_map_one_based'], int) - 1
    n = len(source['atomic_numbers'])
    if permutation.shape != (n,) or sorted(permutation.tolist()) != list(range(n)):
        raise ValueError('bijective atom correspondence required')
    geometry = read_gaussian_log_geometry(args.dipole_log)
    numbers = np.array([atomic_number(s) for s in geometry.atoms])
    if not np.array_equal(numbers[permutation], source['atomic_numbers']):
        raise ValueError('atom correspondence changes chemical elements')
    high = np.asarray(geometry.coordinates_angstrom)[permutation]
    low = source['geometry_bohr'] * .529177210903
    masses = source['masses_amu']
    hc, lc = (np.average(x, axis=0, weights=masses) for x in (high, low))
    u, _, vt = np.linalg.svd((high-hc).T @ (masses[:, None]*(low-lc)))
    rotation = u @ np.diag([1., 1., np.linalg.det(u@vt)]) @ vt
    rms = float(np.sqrt(np.average(np.sum(((high-hc)@rotation-(low-lc))**2, axis=1), weights=masses)))
    if rms > args.maximum_geometry_rms_angstrom:
        raise ValueError('geometry mismatch exceeds shared-tangent tolerance')
    cartesian = transport_cartesian_dipole_derivatives(
        read_gaussian_log_dipole_derivatives(args.dipole_log), permutation, rotation)
    first = cartesian @ source['mass_normal_modes']
    gamma = np.sqrt(source['frequencies_cm']*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    small = SonicPropertyDerivatives(source['d1']*gamma,
        source['d2']*gamma[None, :, None]*gamma[None, None, :],
        source['d3']*gamma[None, :, None, None]*gamma[None, None, :, None]*gamma[None, None, None, :])
    ev = ScaledTransitionEvaluation(args.fit_directory, out/'reference_context')
    _, field, oldprop, modal, _, _ = ev.context(ev.theta)
    symmetry = canonical_actions(ev.data['symmetry_actions'], tolerance=1e-7)
    rect = SonicVPT2Input(*(source[k] for k in ('f2', 'f3', 'f4', 'g0', 'g1', 'g2')),
        float(source.get('pseudopotential_cm', 0)), quartic_coverage='semidiagonal', symmetry_actions=symmetry)
    _, details = rechart_rectilinear_field(rect,
        invariant_tensor(jets['second'], symmetry), invariant_tensor(jets['third'], symmetry))
    native = linear_matched_basis_transfer(small, first, 1.,
        inverse_second=details['inverse_second'], inverse_third=details['inverse_third'])
    qmap = modal[1]/(np.sqrt(modal[0]*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM)[None, :]
    prop = transform_property_derivatives(native, qmap)
    original = transform_property_derivatives(SonicPropertyDerivatives(*rechart_property_derivatives(
        small.first, small.second, small.third, details['inverse_second'], details['inverse_third'])), qmap)
    residuals = [float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-300))
        for a, b in zip((original.first, original.second, original.third), (oldprop.first, oldprop.second, oldprop.third))]
    if max(residuals) > 1e-5:
        raise ValueError('source reconstruction differs from archived property')
    from matrix_chem import MolecularGeometry
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_chem.symmetry import analyze_molecular_symmetry, cartesian_operation_matrix
    from matrix_trinity.spectroscopic_inference import project_property_representation
    molecular_geometry = MolecularGeometry(
        atoms=tuple(atomic_symbol(int(z)) for z in source['atomic_numbers']), coordinates_angstrom=low)
    group = analyze_molecular_symmetry(molecular_geometry, distance_tolerance=1e-5,
        inertia_tolerance=1e-5, max_rotation_order=12)
    jacobian = ev.data['coordinate_cartesian_jacobian']
    weights = np.repeat(masses, 3)
    gram = jacobian.T @ (weights[:, None]*jacobian)
    actions = [None]*len(ev.ev.modal_actions)
    for operation in group.operations:
        indices = np.asarray(operation.permutation)-1
        if not np.allclose(masses, masses[indices], atol=1e-12, rtol=0):
            continue
        cart = cartesian_operation_matrix(operation.rotation, indices)
        native_action = np.linalg.solve(gram, jacobian.T @ (weights[:, None]*(cart@jacobian)))
        modal_action = np.linalg.solve(modal[1], native_action@modal[1])
        errors = [np.max(abs(modal_action-a)) for a in ev.ev.modal_actions]
        index = int(np.argmin(errors))
        if errors[index] < 1e-7:
            actions[index] = operation.rotation
    if any(a is None for a in actions):
        raise ValueError('physical dipole symmetry actions do not cover coordinate group')
    # Normalize only after projection in the unscaled oscillator frame.
    unscale = np.diag(np.exp(ev.theta/2))
    prescaled = transform_property_derivatives(prop, unscale)
    projected, symmetry_residuals = project_property_representation(prescaled, ev.ev.modal_actions, actions)
    if max(symmetry_residuals) > 1e-5:
        raise ValueError('composite dipole breaks physical molecular symmetry')
    prop = transform_property_derivatives(projected, np.diag(np.exp(-ev.theta/2)))
    np.savez_compressed(out/'dipole.npz', D1=prop.first, D2=prop.second, D3=prop.third,
                        cartesian_jacobian_reference_frame=cartesian, rotation=rotation)
    composite_arrays = dict(ev.data)
    stored_gamma = np.sqrt(ev.data['frequencies_cm']*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    for rank, (name, value) in enumerate(zip(('d1', 'd2', 'd3'),
            (native.first, native.second, native.third)), 1):
        for axis in range(1, rank+1):
            shape = [1]*(rank+1)
            shape[axis] = len(stored_gamma)
            value = value/stored_gamma.reshape(shape)
        composite_arrays[name] = value
    np.savez_compressed(out/'dual_level_field.npz', **composite_arrays)
    saved = json.loads((args.comparison_directory/'polyads.json').read_text(), object_hook=_decode)['result']
    saved['states'] = tuple(map(tuple, saved['states']))
    for k in ('blocks', 'resonances'):
        saved[k] = tuple(saved[k])
    for k in ('frequencies_cm', 'deperturbed_cm', 'energies_cm', 'fundamentals_cm'):
        saved[k] = np.asarray(saved[k])
    result = SonicGVPT2Result(**saved)
    if not np.allclose(result.frequencies_cm, modal[0], atol=1e-7, rtol=1e-10):
        raise ValueError('saved polyads and supplied mechanical field have different frequencies')
    base = np.load(args.comparison_directory/'comparison.npz')
    pairs = base['pairs']
    workspace = SelectedTransitionWorkspace(result, field, prop, modalized=modal, cache_path=out/'bare.npz')
    orders = workspace.moments(pairs, progress=lambda x: print(x, flush=True))
    rates = electric_dipole_rates(result.energies_cm, pairs, orders)
    absorption = IR_TRANSITION_FACTOR*rates['gaps_cm']*rates['strengths_au']
    cold = base['families'] == 'cold'
    metrics = {}
    for lo, hi in ((2800, 3300), (2400, 3600)):
        selected = cold & (rates['gaps_cm'] >= lo) & (rates['gaps_cm'] <= hi)
        metrics[f'{lo}-{hi}'] = {'cold_integral_km_mol': float(absorption[selected].sum()),
            'reference_integral_km_mol': float((IR_TRANSITION_FACTOR*rates['gaps_cm'][selected]*base['strengths_au'][0, selected]).sum())}
    np.savez_compressed(out/'comparison.npz', pairs=pairs, families=base['families'],
        gaps_cm=rates['gaps_cm'], moment_orders_au=orders, absorption_km_mol=absorption,
        rates_s_inverse=rates['rates_s_inverse'])
    paths = [args.source_field, args.coordinate_jets, args.dipole_log, args.atom_map,
             args.comparison_directory/'comparison.npz', args.comparison_directory/'polyads.json',
             args.fit_directory/'fit_summary.json', Path(ev.request['source_field']),
             Path(__file__), CODE/'packages/matrix-gaussian/src/matrix_gaussian/archive.py',
             CODE/'packages/matrix-trinity/src/matrix_trinity/property_basis_transfer.py']
    report = dict(model='High-level Cartesian D1 + unchanged low-level rectilinear D2/D3; full curvilinear chain rule',
        geometry_rms_angstrom=rms, rotation_high_to_low=rotation.tolist(),
        atom_map_target_to_source_one_based=(permutation+1).tolist(),
        source_reconstruction_relative_residuals=residuals,
        first_derivative_match_max_abs=float(np.max(abs(prop.first-cartesian@source['mass_normal_modes']@qmap))),
        mechanical_field_and_states='unchanged', higher_derivative_scale=1., metrics=metrics,
        property_symmetry_relative_residuals=symmetry_residuals,
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
