"""Recompute the formamide three-LAM IR model after fixed-mode H2 replacement.

Uses the accepted native chart/domain and existing analytic surfaces only.
The scalar residual of the original transverse ZPE interpolation is retained;
the analytic bath Hessian, relaxation, native path, metric and dipole are
recomputed. No experimental energies enter the Hamiltonian.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'reference', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--states', type=int, default=80)
    p.add_argument('--isotopologue', default='parent')
    p.add_argument('--geometry-cache', type=Path,
        help='Completed composite BO path cache shared across isotope masses')
    a = p.parse_args()
    if os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Verified Mac Studio required')
    from matrix_dvr.harmonic_reference import fixed_modal_hessian_increment, QuadraticShiftedBath
    from matrix_dvr.analytic_bath import AnalyticHarmonicBath, polynomial_basis
    from matrix_dvr.coordinate_domains import TriangularGaussianDomain, surface_from_cartesian_jet_grid
    from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid
    from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart
    from matrix_smith.response_path import AdiabaticResponseChart
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    from matrix_rovib.lam_rotation import read_lam_rotation_surface, write_lam_rotation_surface, solve_lam_basis
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    a.output.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        tmp = a.output/(name+'.tmp')
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
        tmp.replace(a.output/name)
    def status(stage, **kw):
        row = dict(stage=stage, host=os.uname().nodename, time=time.time(), **kw)
        save('status.json', row); print(json.dumps(row), flush=True)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    d = a.root/'DVR_three_H'
    ad = d/'adiabatic_3D'
    native = ad/'native/Sbig_k4'
    original = ad/f'isotopes/{a.isotopologue}/Sbig_k4/surface.npz'
    cfg = np.load(a.root/'DVR_NH2/chart.npz')
    bath_data = json.loads((ad/'bath_model.json').read_text())
    request = dict(reference_sha256=sha(a.reference), source_surface_sha256=sha(original),
        bath_sha256=sha(ad/'bath_model.json'), driver_sha256=sha(Path(__file__)),
        correction_owner_sha256=sha(Path(__import__('inspect').getsourcefile(fixed_modal_hessian_increment))),
        states=a.states, isotopologue=a.isotopologue, fixed_source_modes=True, nonlinear_continuation='Original ESALC-I dimensionless modal chart',
        preserved='Nonquadratic BO potential, force/Cholesky bath fields, dipole functions and scalar ZPE interpolation residual',
        recomputed='Quadratic potential, transverse minimization, bath ZPE baseline, path, kinetic metric, DVR states and IR moments',
        new_QM_jobs=0, experimental_input=False)
    if a.geometry_cache:
        request['shared_BO_geometry_sha256'] = sha(a.geometry_cache)
    if (a.output/'request.json').exists() and json.loads((a.output/'request.json').read_text()) != request:
        raise ValueError('Changed immutable calculation request')
    save('request.json', request)
    if (a.output/'IR_active.json').exists():
        status('complete_preserved'); return
    rows = json.loads(a.reference.read_text())['rows']
    old = cfg['frequencies_cm']
    if np.max(abs(old-np.array([r['revDSD_harmonic_cm'] for r in rows]))) > .001:
        raise ValueError('Harmonic source order mismatch')
    target = np.array([r['harmonic_cm'] for r in rows])
    delta = fixed_modal_hessian_increment(old, target)
    active, fast = np.array(bath_data['active_modes']), np.array(bath_data['bath_modes'])
    bath_old = AnalyticHarmonicBath.from_dict(bath_data['model'])
    bath = QuadraticShiftedBath(bath_old, delta[np.ix_(fast, fast)])
    original_surface = read_lam_rotation_surface(original)
    shape = original_surface.grid_shape
    domain = TriangularGaussianDomain.from_dict(original_surface.metadata['domain'])
    t = np.stack(np.meshgrid(*original_surface.coordinates, indexing='ij'), axis=-1).reshape(-1, 3)
    q, jacobian = domain.evaluate(t)
    cached = np.load(native/'native_geometry.npz')
    if not np.allclose(q, cached['q'], atol=1e-12, rtol=0):
        raise ValueError('Original accepted domain differs from native cache')
    ms = np.load(a.root/f'isotope_fields/transformed/{a.isotopologue}.npz')['masses_amu']
    ref = cfg['reference_A']
    response = bath.evaluate(q); previous = bath_old.evaluate(q)
    check = np.sqrt(old*(old+np.diag(delta)))
    save('harmonic_replacement.json', dict(source_cm=old.tolist(), target_cm=target.tolist(),
        increment_cm=np.diag(delta).tolist(), algebraic_frequency_closure_max_cm=float(max(abs(check-target))),
        domain=domain.to_dict(), grid_shape=list(shape), residual_ZPE_policy='Original scalar residual retained in native active coordinates'))
    surface_path = a.output/'surface.npz'
    if surface_path.exists():
        surface = read_lam_rotation_surface(surface_path)
    else:
        cachepath = a.geometry_cache if a.geometry_cache else a.output/'native_geometry.npz'
        if cachepath.exists():
            c = np.load(cachepath); xyz, tangent, transverse = [c[k] for k in ('geometry_A','tangents_A_per_q','transverse_tangents_A_per_bath')]
        else:
            definition = read_gic_definition_from_xyzin(a.root/'DVR_NH2/smith.xyzin')
            chart = build_eckart_constrained_gic_chart(definition, ref, cfg['masses_amu'], tolerance=1e-12, max_iterations=80)
            path = AdiabaticResponseChart(chart, definition, cfg['sonic_displacement_per_q'], active, fast, bath)
            xyz, tangent, transverse = [], [], []
            for i, point in enumerate(q):
                jet = path.cartesian_jet(point, include_transverse=True)
                xyz.append(jet['coordinates_angstrom']); tangent.append(jet['tangents'][:,:,:3])
                transverse.append(jet['tangents'][:,:,3:].reshape(18, len(fast)))
                if i % 5000 == 0: status('native_path', completed=i, total=len(q))
            xyz, tangent, transverse = map(np.array, (xyz, tangent, transverse))
            np.savez_compressed(cachepath, geometry_A=xyz, tangents_A_per_q=tangent, transverse_tangents_A_per_bath=transverse)
        CM = 219474.6313632; MHZ = 29979.2458
        old_zpe = transverse_zero_point_energy_grid(cached['geometry_A'], ms,
            cached['transverse_tangents_A_per_bath'], previous['hessian'].reshape(shape+(9,9))/CM).zero_point_cm.reshape(-1)
        new_zpe = transverse_zero_point_energy_grid(xyz, ms, transverse, response['hessian']/CM).zero_point_cm
        z = np.argmin(np.linalg.norm(q, axis=1))
        if np.linalg.norm(q[z]) > 1e-10: raise ValueError('Origin missing from accepted grid')
        potential = (original_surface.potential_MHz.reshape(-1)/MHZ
            + .5*np.einsum('ni,ij,nj->n',q,delta[np.ix_(active,active)],q)
            + response['energy_lowering']-previous['energy_lowering']
            + new_zpe-new_zpe[z]-old_zpe+old_zpe[z])
        props = json.loads((ad/'dipole_bath_response.json').read_text())
        mub = np.stack([polynomial_basis(q, f['powers'], f['scale'])@np.array(f['coefficients']).T for f in props['fields']],axis=1)
        dipole_model = json.loads((d/'analytic_fit_lowenergy/dipole_model.json').read_text())
        frame = np.array(dipole_model['frame_columns_in_chart'])
        # Native surface owns the same untransported frame as the native cache.
        native_surface = read_lam_rotation_surface(native/'surface.npz')
        mu = native_surface.dipole_au.reshape(-1,3) + np.einsum('ncj,nj->nc',mub,response['response']-previous['response'])@frame.T
        xx, dd, mm = [], [], []
        for x, j, m in zip(xyz.reshape(-1,6,3), tangent.reshape(-1,6,3,3), mu):
            jet = mass_eckart_cartesian_jet(x, ref, ms, j)
            xx.append(jet['coordinates_angstrom']); dd.append(jet['tangents']); mm.append(m@jet['rotation'])
        surface = surface_from_cartesian_jet_grid(original_surface.coordinates, potential.reshape(shape)*MHZ,
            ms, np.array(xx).reshape(shape+(6,3)), np.array(dd).reshape(shape+(6,3,3)),
            coordinate_jacobian=jacobian.reshape(shape+(3,3)), periodic=original_surface.periodic,
            labels=original_surface.labels, dipole_au=np.array(mm).reshape(shape+(3,)),
            metadata=dict(request, domain=domain.to_dict()))
        if not np.all(np.isfinite(potential)): raise ValueError('Nonfinite corrected potential')
        write_lam_rotation_surface(surface_path, surface)
        save('surface_diagnostics.json',dict(minimum_potential_cm=float(potential.min()),
            minimum_bath_eigenvalue_cm=float(np.linalg.eigvalsh(response['hessian']).min()),
            maximum_path_change_A=float(np.max(abs(xyz.reshape(shape+(6,3))-cached['geometry_A']))),
            origin_bath_ZPE_shift_cm=float(new_zpe[z]-old_zpe[z])))
    checkpoint = a.output/'states.npz'
    if checkpoint.exists():
        c = np.load(checkpoint); energies, vectors = c['energies_MHz'], c['vectors']
    else:
        status('solving_DVR', states=a.states, grid_shape=list(shape))
        basis = solve_lam_basis(surface, state_count=a.states, primitive_basis='dvr', diagonalizer_backend='arpack')
        energies, vectors = basis.energies_MHz, basis.vectors
        np.savez_compressed(checkpoint, energies_MHz=energies, vectors=vectors)
    gaps = (energies-energies[0])/29979.2458
    moments = vectors.conj().T@(surface.dipole_au.reshape(-1,3)*vectors[:,0,None])
    strength = np.sum(abs(moments)**2,axis=1)
    prob = abs(vectors[:,0])**2; prob /= prob.sum()
    save('IR_active.json',dict(gaps_cm=gaps[1:].tolist(), strengths_au2=strength[1:].tolist(),
        intensities_km_mol=(IR_TRANSITION_FACTOR*gaps[1:]*strength[1:]).tolist(),
        ground_energy_cm=float(energies[0]/29979.2458),
        computational_face_probability=[float(prob[abs(t[:,i])>.85].sum()) for i in range(3)],
        scope='Fixed-mode CCSD(T)-F12 harmonic replacement in native revDSD three-LAM model; original ZPE interpolation residual retained',
        new_QM_jobs=0))
    status('complete', first_gaps_cm=gaps[1:6].tolist())


if __name__ == '__main__': main()
