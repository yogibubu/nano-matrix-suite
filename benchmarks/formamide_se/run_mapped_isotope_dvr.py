"""Mass-specific DVR on a shared cached BO path, with canonical Eckart jets."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
import traceback
import numpy as np
from scipy.spatial import ConvexHull
from fit_three_hydrogen_surface import ROOT, BASE, save
from refine_three_hydrogen_surface import energy
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
from matrix_dvr.coordinate_domains import TriangularGaussianDomain, surface_from_cartesian_jet_grid, physical_coordinate_momentum_actions
from matrix_dvr.analytic_bath import AnalyticHarmonicBath
from matrix_dvr.hermite_kernel import HermiteKernelResidual
from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid
from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation
from matrix_rovib.lam_rotation import read_lam_rotation_surface, write_lam_rotation_surface, prepare_lam_rotation_workspace
from matrix_rovib.lam_rotational_observables import lam_rotational_observables

REQUEST = Path(os.environ['FAM_ISOTOPE_REQUEST'])
request = json.loads(REQUEST.read_text())
OUT = BASE / request['output_directory']
CM = 29979.2458
ROT = 505379.0090099937


def state(stage, **kw):
    row = dict(stage=stage, host=os.uname().nodename,
               updated_utc=datetime.now(timezone.utc).isoformat(), **kw)
    save(OUT/'status.json', row)
    print(json.dumps(row), flush=True)


def main():
    if os.uname().nodename != 'Mac.homenet.telecomitalia.it' and 'oracle' not in os.uname().nodename:
        raise RuntimeError('Remote numerical work only')
    if request['schema'] != 'matrix.fam.mapped_isotope_request.v1' or not OUT.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Unsupported or unscoped isotope request')
    source = BASE/request['source_case']
    cachepath = source/'native_geometry.npz'
    parent = read_lam_rotation_surface(source/'surface.npz')
    cache = np.load(cachepath)
    cfg = np.load(BASE/'chart_3D.npz')
    label = request['isotopologue']
    fieldpath = ROOT/'isotope_fields/transformed'/f'{label}.npz'
    masses = np.load(fieldpath)['masses_amu']
    ref = cfg['reference_A']
    domain = TriangularGaussianDomain.from_dict(parent.metadata['domain'])
    t = np.stack(np.meshgrid(*parent.coordinates, indexing='ij'), axis=-1).reshape(-1, 3)
    q, jacobian = domain.evaluate(t)
    if not np.allclose(q, cache['q'], atol=1e-13, rtol=0):
        raise ValueError('Cached physical path mismatch')
    shape = parent.grid_shape
    modelpath = Path(request.get('potential_model_path', BASE/'analytic_fit_lowenergy/selected_potential.json'))
    model = json.loads(modelpath.read_text())
    potential = energy(model, q)
    if not model.get('qualified_for_DVR') or not np.all(np.isfinite(potential)) or potential.min() < -1e-3:
        raise ValueError('Unqualified or unstable potential')
    provenance = dict(isotopologue=label, source_case=request['source_case'],
        potential_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
        field_sha256=hashlib.sha256(fieldpath.read_bytes()).hexdigest(),
        native_path_sha256=hashlib.sha256(cachepath.read_bytes()).hexdigest(),
        eckart_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(mass_eckart_cartesian_jet)).read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        domain=domain.to_dict(), new_QM_jobs=0)
    adiabatic = bool(request.get('adiabatic_response', False))
    mixed = None
    if adiabatic:
        bathpath = source/'bath_model.json'
        bathhash = hashlib.sha256(bathpath.read_bytes()).hexdigest()
        if bathhash != parent.metadata['bath_model_sha256'] or bathhash != request['bath_model_sha256']:
            raise ValueError('Native response model identity mismatch')
        bath = AnalyticHarmonicBath.from_dict(json.loads(bathpath.read_text())['model'])
        zpath = BASE/'adiabatic_3D'/f'ZPE_{label}.json'
        zmodel = json.loads(zpath.read_text())
        if not zmodel['qualified'] or zmodel['bath_model_sha256'] != bathhash:
            raise ValueError('Unqualified or mismatched isotope ZPE model')
        baseline = transverse_zero_point_energy_grid(cache['geometry_A'], masses,
            cache['transverse_tangents_A_per_bath'],
            bath.evaluate(q)['hessian'].reshape(shape+(9,9))/219474.6313632).zero_point_cm
        potential = (parent.potential_MHz.reshape(-1)/CM + baseline.reshape(-1)
            - zmodel['baseline_reference_ZPE_cm']
            + HermiteKernelResidual.from_dict(zmodel['kernel_residual']).evaluate(q))
        if not np.all(np.isfinite(potential)):
            raise ValueError('Nonfinite adiabatic potential')
        mixed = np.load(BASE/'adiabatic_3D'/f'mixed_origin_{label}.npz')
        if str(mixed['bath_model_sha256']) != bathhash:
            raise ValueError('Mixed-rotation response model identity mismatch')
        provenance.update(bath_model_sha256=bathhash,
            zpe_model_sha256=hashlib.sha256(zpath.read_bytes()).hexdigest(),
            bath_approximation='Local harmonic response and ZPE; fixed-origin paired rotational dressing')
    save(OUT/'provenance.json', provenance)
    xyz, tangent, dipole = [], [], []
    max_eckart = 0.
    for i, (x, d, mu) in enumerate(zip(cache['geometry_A'].reshape(-1, 6, 3),
            cache['tangents_A_per_q'].reshape(-1, 6, 3, 3), parent.dipole_au.reshape(-1, 3))):
        jet = mass_eckart_cartesian_jet(x, ref, masses, d)
        xyz.append(jet['coordinates_angstrom'])
        tangent.append(jet['tangents'])
        dipole.append(mu @ jet['rotation'])
        max_eckart = max(max_eckart, jet['eckart_residual'])
        if i % 5000 == 0:
            state('mass_eckart_transport', completed=i, total=len(q))
    if max_eckart > 1e-9:
        raise RuntimeError('Isotope Eckart identity failed')
    surface = surface_from_cartesian_jet_grid(parent.coordinates, potential.reshape(shape)*CM,
        masses, np.array(xyz).reshape(shape+(6, 3)), np.array(tangent).reshape(shape+(6, 3, 3)),
        coordinate_jacobian=jacobian.reshape(shape+(3, 3)), periodic=parent.periodic,
        labels=parent.labels, dipole_au=np.array(dipole).reshape(shape+(3,)),
        metadata=dict(provenance, protocol_id='dvr-sparse-analytic-fit.v1', frozen_in_plane_modes=0 if adiabatic else 9))
    write_lam_rotation_surface(OUT/'surface.npz', surface)
    centered = ref-np.average(ref, axis=0, weights=masses)
    inertia = sum(m*((x@x)*np.eye(3)-np.outer(x, x)) for m, x in zip(masses, centered))
    Be = ROT*np.linalg.inv(inertia)
    rows = []
    retained = max(request.get('retained_states', [80, 120]))
    state('solving_basis', retained_states=retained, grid_shape=shape)
    workspace = prepare_lam_rotation_workspace(surface, lam_state_count=retained,
        diagonalizer_backend='arpack', primitive_basis='dvr')
    vectors = workspace.basis.vectors
    momenta = None
    if adiabatic:
        state('physical_momentum_actions')
        momenta = physical_coordinate_momentum_actions(surface, jacobian.reshape(shape+(3,3)), vectors)
    prob = abs(vectors[:, 0])**2
    prob /= prob.sum()
    sampled = np.load(BASE/'native_modal_source_3D.npz')['q']
    hull = ConvexHull(np.concatenate([sampled, -sampled])).equations
    outside = np.any(q @ hull[:, :3].T + hull[:, 3] > 1e-10, axis=1)
    for n in request.get('retained_states', [80, 120]):
        state('rotational_observables', retained_states=n)
        obs = lam_rotational_observables(surface,
            dict(variables=[], lam_states=n, options=dict(primitive_basis='dvr')), workspace=workspace)
        tensor = np.array(obs['tensor_MHz'])
        paired = {}
        if adiabatic:
            correction = dress_lam_fixed_quadratic_bath_rotation(
                workspace.basis.energies_MHz[:n]/CM, vectors[:,:n], momenta[:,:,:n],
                mixed['Ga'], mixed['Gb'], mixed['Hb'], mixed['a'],
                np.einsum('gs,sbr->gbr',q,mixed['dc']))
            paired = dict(paired_DVR_tensor_MHz=(correction['paired_tensor_cm']*CM).tolist(),
                paired_harmonic_tensor_MHz=(mixed['harmonic_paired_tensor_cm']*CM).tolist(),
                paired_replacement_tensor_MHz=((correction['paired_tensor_cm']-mixed['harmonic_paired_tensor_cm'])*CM).tolist(),
                paired_model=correction['model'])
            tensor += (correction['paired_tensor_cm']-mixed['harmonic_paired_tensor_cm'])*CM
        rows.append(dict(retained_states=n, grid_shape=list(shape),
            ground_energy_cm=float(workspace.basis.energies_MHz[0]/CM),
            outside_source_hull_probability=float(prob[outside].sum()),
            computational_face_probability=[float(prob[abs(t[:, i]) > .85].sum()) for i in range(3)],
            rotational_tensor_MHz=tensor.tolist(), isolated_band_ABC_MHz=obs['constants_MHz'],
            equilibrium_tensor_MHz=Be.tolist(),
            reduced_DVR_correction_tensor_MHz=(tensor-Be).tolist(),
            reduced_DVR_minus_Be_MHz=(np.array(obs['constants_MHz'])-np.linalg.eigvalsh(Be)[::-1]).tolist(),
            maximum_eckart_residual=max_eckart, new_QM_jobs=0, **paired))
        save(OUT/'results.json', rows)
    moments = vectors.conj().T @ (surface.dipole_au.reshape(-1, 3)*vectors[:, 0, None])
    gaps = (workspace.basis.energies_MHz-workspace.basis.energies_MHz[0])/CM
    save(OUT/'IR_active.json', dict(gaps_cm=gaps[1:].tolist(),
        strengths_au2=np.sum(abs(moments[1:])**2, axis=1).tolist(),
        scope='Three active odd-mode transitions; not complete IR spectrum',
        source_dipole_derivatives_retained=True))
    np.savez_compressed(OUT/'ground_probability.npz', probability=prob, q=q, t=t)
    state('diagnostic_complete', final_DeltaVib_ready=False, new_QM_jobs=0)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error), traceback=traceback.format_exc())
        raise
