"""Audit finite S2 TDA points and rank observed Hessian responses.

This is an acquisition diagnostic, not a VCI result or a derivative force
field. All Hessians are restored to their actual input frame before projection.
"""
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data
from matrix_trinity.vibronic_gaussian import gaussian_force_field_in_esalc
from matrix_smith import build_vibronic_esalc_chart, build_gic_b_matrix

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
CM = 219474.6313705
BOHR = .529177210903
AMU = 1822.888486209


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    request = json.loads((ROOT/'request.json').read_text())
    source = Path(request['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != request['source_sha256']:
        raise ValueError('Frozen reference changed')
    reference = read_gaussian_vibronic_data(source)
    raw = read_gaussian_fchk(source)
    path = np.load(ROOT/'path.npz')
    displacement = path['displacement_angstrom'].ravel()/BOHR
    modes = gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes, reference['masses_amu'])
    masses = np.repeat(reference['masses_amu'], 3)
    projection = modes@(displacement*np.sqrt(masses))
    primary = int(np.argmax(abs(projection)))
    transform = modes.T/np.sqrt(masses)[:, None]/np.sqrt(2*AMU*raw.harmonic_frequencies_cm/CM)[None, :]
    h0 = transform.T@reference['hessian_hartree_per_bohr2']@transform*CM
    definition = build_vibronic_esalc_chart(ROOT/'planar-chart.xyzin')
    b = np.asarray(build_gic_b_matrix(definition,
        coordinates_angstrom=reference['coordinates_bohr']*BOHR).rows)*BOHR
    internal_transform = b@transform
    internal_reference, _, _ = gaussian_force_field_in_esalc(reference, definition)
    internal_h0 = internal_transform.T@internal_reference.force_constants_hartree@internal_transform*CM
    summaries = []
    arrays = []
    for row in [dict(name='reference', t=1.)]+request['jobs']:
        if row['name'] == 'reference':
            data = reference
            frame_error = 0.
        else:
            directory = ROOT/row['name']
            status = json.loads((directory/'execution.json').read_text())
            if status['status'] != 'completed':
                raise ValueError('All four qualified electronic points required')
            point = read_gaussian_vibronic_data(directory/'point.fchk')
            intended = (path['planar_projection_angstrom']+row['t']*path['displacement_angstrom'])/BOHR
            data = align_gaussian_vibronic_data(point, dict(point, coordinates_bohr=intended))
            frame_error = float(np.max(abs(data['coordinates_bohr']-intended))*BOHR)
            if frame_error > 1e-6:
                raise ValueError('Checkpoint does not match frozen path input after rigid alignment')
        hessian = data['hessian_hartree_per_bohr2']
        gradient = data['gradient_hartree_per_bohr']
        matrix = transform.T@hessian@transform*CM
        internal, _, diagnostics = gaussian_force_field_in_esalc(data, definition)
        internal_matrix = internal_transform.T@internal.force_constants_hartree@internal_transform*CM
        records = dict(name=row['name'], t=row['t'],
            relative_energy_cm=float((data['energy_hartree']-reference['energy_hartree'])*CM),
            gradient_along_t_cm=float(gradient@displacement*CM),
            curvature_along_t_cm=float(displacement@hessian@displacement*CM),
            restored_input_frame_max_error_angstrom=frame_error,
            modal_primary_cross_response_cm=abs(matrix[primary]-h0[primary]).tolist(),
            modal_diagonal_response_cm=abs(np.diag(matrix-h0)).tolist(),
            internal_primary_cross_response_cm=abs(internal_matrix[primary]-internal_h0[primary]).tolist(),
            internal_diagonal_response_cm=abs(np.diag(internal_matrix-internal_h0)).tolist(),
            internal_chain_rule_diagnostics=diagnostics)
        summaries.append(records)
        arrays.append(dict(coordinates_bohr=data['coordinates_bohr'],
            energy_hartree=data['energy_hartree'], gradient_hartree_per_bohr=gradient,
            hessian_hartree_per_bohr2=hessian, modal_quadratic_cm=matrix,
            internal_modal_quadratic_cm=internal_matrix))
    cross = np.max([row['modal_primary_cross_response_cm'] for row in summaries], axis=0)
    diagonal = np.max([row['modal_diagonal_response_cm'] for row in summaries], axis=0)
    internal_cross = np.max([row['internal_primary_cross_response_cm'] for row in summaries], axis=0)
    internal_diagonal = np.max([row['internal_diagonal_response_cm'] for row in summaries], axis=0)
    ranking = sorted([dict(mode_1based=i+1, frequency_cm=float(w),
        squared_path_projection_fraction=float(projection[i]**2/(projection@projection)),
        maximum_primary_cross_response_cm=float(cross[i]),
        maximum_diagonal_response_cm=float(diagonal[i]),
        maximum_internal_primary_cross_response_cm=float(internal_cross[i]),
        maximum_internal_diagonal_response_cm=float(internal_diagonal[i]),
        screening_score_cm=float(max(internal_cross[i], internal_diagonal[i])))
        for i, w in enumerate(raw.harmonic_frequencies_cm)], key=lambda row: -row['screening_score_cm'])
    report = dict(host=socket.getfqdn(), source_sha256=request['source_sha256'],
        electronic_model='TDA-B3LYP/6-31+G(d)', primary_mode_1based=primary+1,
        normalization='Cartesian displacement of (a+a†) with harmonic zero-point scale for each TDA minimum mode',
        internal_screen='frozen complete ESALC valence chart; gradient-times-coordinate-curvature subtracted by resident Gaussian force-field owner; expressed in reference-mode zero-point scales',
        chart_sha256=hashlib.sha256((ROOT/'planar-chart.xyzin').read_bytes()).hexdigest(),
        scope='finite Hessian response screening along one frozen chord, not isolated cubic/quartic constants, converged VCI or an anharmonic spectrum',
        planar_point_is_optimized_saddle=False, acquired_new_points=4, total_points=5,
        observations=summaries, ranked_modes=ranking,
        missing_transverse_anharmonic_terms_not_determined=True,
        no_dense_QM_grid=True, additional_acquisition_automatic=False)
    (ROOT/'coupling-screen.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(ROOT/'finite-observations.npz', t=np.array([row['t'] for row in summaries]),
        **{key:np.array([row[key] for row in arrays]) for key in arrays[0]},
        cartesian_zero_point_transform=transform)
    print(json.dumps(dict(primary_mode_1based=primary+1,
        energies=[dict(name=row['name'],relative_energy_cm=row['relative_energy_cm'],
            curvature_along_t_cm=row['curvature_along_t_cm']) for row in summaries],
        ranked_modes=ranking[:8]),indent=2))


if __name__ == '__main__':
    main()
