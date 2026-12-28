"""Finite independent published-PES checks of refitted stationary ZAFF fields."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import socket
import subprocess

import numpy as np

from refit_stationary_zaff_hierarchy import configure, save, digest, stationary_inputs, stationary_geometry


def load_fit(job, data, case, role):
    from matrix_architect.stationary_zaff_refit import SeedZAFFPrior, SupportedZAFFRefit
    from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
    folder = job/'output'/case/role
    coefficients = dict(np.load(folder/'ZAFF_refit_coefficients.npz'))
    path, definition_path, atoms, mass, source = stationary_inputs(data, case, role)
    raw = dict(np.load(path))
    identity = json.loads((folder/'input_identity.json').read_text())
    definition_sha = digest(definition_path) if definition_path else 'analytic_diatomic_inverse_distance.v1'
    if digest(path) != identity['source_sha256'] or definition_sha != identity['definition_sha256']:
        raise ValueError('frozen stationary input changed')
    if identity.get('shared_primitive_derivative_sha256') != digest(job/'shared_geometry/matrix_zaff/primitive_second_derivative.py'):
        raise ValueError('stationary field belongs to a different internal-coordinate derivative kernel')
    geometry, kernel = stationary_geometry(raw, definition_path, atoms, mass, folder, transition_state=role == 'TS')
    quartic = NativeCoordinateQuartic(coefficients['quartic_quadratic'], coefficients['cubic'], coefficients['quartic'])
    model = SupportedZAFFRefit(SeedZAFFPrior(json.loads((folder/'ZAFF0.json').read_text())), atoms,
        kernel, raw['xyz'], constant=float(coefficients['constant']), linear=coefficients['linear'],
        quadratic=coefficients['ZAFF2_quadratic'], quartic=quartic)
    return model, geometry, raw, source, folder


def source_pes(job, data, case):
    directory = data/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'
    filename = {'H_NH3': 'NH4_VBMM_2010.f', 'OH_CH4': 'CH4OH_VBMM_2015.f'}[case]
    path = directory/'alternative_public_PES'/filename
    metadata = json.loads((directory/'alternative_cases.json').read_text())
    sha = next(x['sha256'] for x in metadata['sources'] if x['file'] == filename)
    if digest(path) != sha:
        raise ValueError('published PES source hash mismatch')
    build = job/'PES_build'
    build.mkdir(exist_ok=True)
    library = build/(Path(filename).stem+'_'+sha[:12]+'.so')
    if not library.exists():
        version = int(subprocess.check_output(['gfortran', '-dumpversion'], text=True).split('.')[0])
        compatibility = ['-fallow-argument-mismatch'] if version >= 10 else []
        subprocess.run(['gfortran', '-O2', '-std=legacy', *compatibility,
            '-fno-align-commons', '-ffixed-line-length-72', '-shared', '-fPIC',
            str(path), '-o', str(library)], check=True, capture_output=True, text=True)
    dll = ctypes.CDLL(str(library))
    function = dll.pes_
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='F_CONTIGUOUS')
    function.argtypes = [array, ctypes.POINTER(ctypes.c_int), array, array, array]
    n = 5 if case == 'H_NH3' else 7
    def energy(xyz):
        p, g, d = np.empty(1, order='F'), np.empty((1, n, 3), order='F'), np.empty((1, 1, n, 3), order='F')
        function(np.asfortranarray(xyz), ctypes.byref(ctypes.c_int(0)), p, g, d)
        return float(p[0]/27.211386)
    energy.library = dll
    return energy, sha


def validate_one(job, data, case, role):
    from matrix_architect.zaff_certification import certify_zaff_promotion
    model, geometry, raw, source, folder = load_fit(job, data, case, role)
    reference, sha = source_pes(job, data, case)
    n = len(raw['hessian'])
    if role == 'TS':
        embedding = lambda x: x
    else:
        refs = json.loads((source/'references.json').read_text())
        if role in ('reactant', 'OH'):
            whole = np.asarray(refs['reactant_embedded_xyz_A'])
            indices = np.asarray(refs['reactant_molecular_indices'] if role == 'reactant' else [5, 6])
        elif case == 'H_NH3':
            whole = np.asarray(json.loads((source/'product_references.json').read_text())['product_embedding_xyz_A'])
            indices = np.asarray(raw['source_atom_indices'], int)
        else:
            parent = data/'docs/reports/oh_ch4_valence_calibration_20261026'
            whole = np.asarray(json.loads((parent/'product_geometry_checkpoint.json').read_text())['xyz_angstrom'])
            indices = np.asarray([1, 2, 3, 4] if role == 'CH3' else [0, 5, 6])
        origin, destination = raw['xyz'].mean(axis=0), whole[indices].mean(axis=0)
        u, _, vt = np.linalg.svd((raw['xyz']-origin).T@(whole[indices]-destination))
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u@vt)
        rotation = u@sign@vt
        if np.max(abs((raw['xyz']-origin)@rotation+destination-whole[indices])) > 2e-6:
            raise ValueError('source reactant embedding does not preserve the reference geometry')
        def embedding(x):
            result = whole.copy()
            result[indices] = (x-origin)@rotation+destination
            return result
    # The deterministic finite plan is independent of coefficients and rates.
    # These are analytical-PES checks, not new QM, IRC, or DVR acquisitions.
    directions = list(np.eye(n))
    directions += [np.cos(np.arange(n)+phase) for phase in (0., 1., 2.)]
    points = [sign*.12*d/np.linalg.norm(d) for d in directions for sign in (-1, 1)]
    reference0, model0 = reference(embedding(raw['xyz'])), model(raw['xyz']).energy_hartree
    rows = []
    for q in points:
        xyz, _, _ = geometry(q)
        error = ((model(xyz).energy_hartree-model0)-(reference(embedding(xyz))-reference0))*219474.6313632
        rows.append(dict(displacement=q, energy_error_cm=error))
    max_error = float(max(abs(x['energy_error_cm']) for x in rows))
    # The kinetic Hamiltonian has explicit measured LAM sectors. Their
    # qualified potentials remain separate from the fitted local SAM field.
    lam_name = ('inversion_DVR.json' if case == 'H_NH3' and role == 'reactant'
                else 'TS_torsion_DVR.json' if case == 'OH_CH4' and role == 'TS' else None)
    lam = None if lam_name is None else json.loads((source/lam_name).read_text())
    lam_pass = lam is None or (float(lam['held_out_error_cm']) <= 10.
                              and lam.get('dense_DVR_PES_calls') == 0)
    result = json.loads((folder/'qualification.json').read_text())
    parent = result['promotion_certifications'][1]
    diagnostics = dict(parent['diagnostics'], zaff2_parent_immutable=parent['passed'],
        lam_valleys_complete=lam_pass, independent_validation_points=len(points) if max_error <= 10. else 0,
        independent_PES_maximum_energy_error_cm=max_error,
        independent_PES_sha256=sha,
        local_model_derivative_reproduction_passed=result['derivative_reproduction_10_cm'],
        LAM_representation='separate measured and qualified DVR potential' if lam_name else 'no assigned LAM',
        LAM_source_sha256=digest(source/lam_name) if lam_name else None,
        scope='local SAM field plus explicitly separate measured LAM sector; not a fitted global LAM potential')
    certificate = certify_zaff_promotion('ZAFF2', 'ZAFF3', diagnostics).to_dict()
    # Preserve an explicit failure if a local derivative failed even though
    # the owner's general promotion interface has no derivative-size limit.
    if not result['derivative_reproduction_10_cm']:
        certificate['passed'] = False
        certificate['failures'].append('local_derivative_reproduction_10_cm')
    result['promotion_certifications'][2] = certificate
    if all(c['passed'] for c in result['promotion_certifications']):
        result['highest_certified_level'] = 'ZAFF3'
    result['independent_PES_validation'] = dict(points=len(points), maximum_energy_error_cm=max_error,
        source_sha256=sha, fitted_parameters_unchanged=True)
    result['conditional_SAM_field_with_separate_LAM_sector'] = True
    save(folder/'independent_PES_validation.json', dict(rows=rows, source_sha256=sha,
        support_radii_fixed_before_validation=True, fit_not_changed_after_comparison=True,
        independent_points=len(points), maximum_energy_error_cm=max_error))
    save(folder/'qualification.json', result)
    print('INDEPENDENT_STATIONARY_CHECK', case, role, result['highest_certified_level'],
          max_error, certificate['failures'], flush=True)
    return result


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--shared-code', type=Path, required=True)
    args = parser.parse_args()
    configure(args.job, args.data, args.shared_code)
    for case in ('H_NH3', 'OH_CH4'):
        for role in ('reactant', 'TS'):
            validate_one(args.job, args.data, case, role)
