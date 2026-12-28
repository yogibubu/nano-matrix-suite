"""Permutation-correct periodic path with all transverse harmonic coordinates.

Uses the original acquired Cartesian torsion path (including its terminal-H
profile), the finite archived electronic energies and the complete parent
force field. The transported Cartesian normal frame carries its actual bath
reflection. Every exchange-odd parent force block is retained with the proper
odd Fourier factor. Metric fields come from the same moving Cartesian chart.

This qualification calculation freezes intrinsic displacements in the metric
and retains only the complete quadratic parent potential off the torsion path.
It is not a final four-LAM anharmonic field or an SE rotational correction.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('frame', 'potential', 'field', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--degree', type=int, default=2)
    p.add_argument('--bath-total', type=int, default=1)
    p.add_argument('--fourier', type=int, default=6)
    p.add_argument('--potential-degree', type=int, default=5)
    p.add_argument('--states', type=int, default=3)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_trinity.covariance_adapted_bath import coupled_number_hamiltonian
    from matrix_trinity.periodic_coupled_bath import DisplacedOscillatorPolynomials, fourier_tensor_operator
    from matrix_trinity.twisted_rotor_basis import exchange_adapted_frame, restrict_exchange_sector
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('Completed twisted-sector calculation is preserved')
    archive = np.load(a.frame); field = np.load(a.field); fit = json.loads(a.potential.read_text())
    status_frame = json.loads((a.frame.parent/'result.json').read_text())
    if not status_frame.get('preserve_terminal_profile'):
        raise ValueError('Acquired torsion energies require their original complete terminal-H path profile')
    if status_frame.get('full_Cartesian_harmonic_closure_cm', float('inf')) > 1e-4:
        raise ValueError('A qualified full Cartesian parent-field reference is required')
    if status_frame.get('bath_basis') != 'parent_normal_modes':
        raise ValueError('Transport the complete parent bath normal modes; a primitive atomic direction is not a normal-mode force continuation')
    mass = field['masses_amu']; permutation = np.arange(len(mass))
    # Recover the exact declared permutation from the independent endpoint
    # geometry rather than silently guessing a water atom numbering.
    first, last = archive['geometry_A'][0], archive['geometry_A'][-1]
    for i, point in enumerate(last):
        matches = np.flatnonzero(np.linalg.norm(first-point, axis=1)<1e-7)
        if len(matches) != 1:
            raise ValueError('Independent frame endpoint does not determine a unique atom permutation')
        permutation[i] = matches[0]
    sb = archive['bath_exchange']; nb_phys = len(sb); nv = nb_phys+4
    h = archive['parent_force_cm']; fast = np.delete(np.arange(nv), 3)
    sfast = np.eye(nv-1); sfast[3:, 3:] = sb
    samples = len(archive['theta_rad'])-1; nwater = 2*samples
    theta = 2*np.pi*np.arange(nwater)/nwater
    xhalf = archive['geometry_A'][:-1]; dhalf = archive['active_tangents'][:-1]
    qhalf = archive['mass_weighted_frames'][:-1]
    x = np.concatenate([xhalf, xhalf[:, permutation]])
    d = np.concatenate([dhalf, dhalf[:, permutation]])
    qpartner = np.einsum('pia,ab->pib', qhalf.reshape(samples, len(mass)*3, nb_phys).reshape(samples, len(mass), 3, nb_phys)[:, permutation].reshape(samples, len(mass)*3, nb_phys), sb)
    q = np.concatenate([qhalf, qpartner])/np.sqrt(np.repeat(mass, 3))[None, :, None]
    kinetic, logvolume = [], []
    for geometry, active, bath in zip(x, d, q):
        derivative = np.concatenate([active, bath.reshape(len(mass), 3, nb_phys)], axis=-1)
        result = cartesian_internal_rotation_metric(geometry, mass, derivative)
        kinetic.append(result['kinetic_cm'][:nv, :nv])
        sign, determinant = np.linalg.slogdet(result['covariant_metric'])
        if sign <= 0:
            raise ValueError('Moving Cartesian chart has a nonpositive complete metric')
        logvolume.append(determinant/2)
    kinetic = np.array(kinetic); logvolume = np.array(logvolume)
    gfast = kinetic[0][np.ix_(fast, fast)]; hfast = h[np.ix_(fast, fast)]
    frame = exchange_adapted_frame(gfast, hfast, sfast, 3)
    harmonic = coupled_number_hamiltonian(frame, a.degree, a.bath_total)
    astates, bstates = harmonic['active_occupations'], harmonic['bath_occupations']
    na, nb = harmonic['active_dimension'], harmonic['bath_dimension']
    qmap, pmap = frame['coordinate_map'], frame['momentum_map']
    he = frame['force_basis']; ho = frame['parent_force_odd']
    force = he[None]+np.cos(theta)[:, None, None]*ho
    water_force = h[fast, 3]
    plus = (water_force+sfast.T@water_force)/2
    minus = (water_force-sfast.T@water_force)/2
    linear = np.sin(2*theta)[:, None]*plus/2+np.sin(theta)[:, None]*minus
    # Parent E/G/H constrained finite Fourier fit. The same finite electronic
    # energies are used; all denser values below are evaluations of a function.
    points = fit['points']; energies = np.array([v['energy_hartree'] for v in points])
    angle = np.radians([v['phi_deg'] for v in points])
    parent = np.flatnonzero(abs(angle)<1e-12)
    if len(parent) != 1:
        raise ValueError('One parent energy is required')
    target = (energies-energies[parent[0]])*219474.6313705
    observation = np.zeros((3, len(points))); observation[0] = target
    observed_mask = np.zeros_like(observation, bool); observed_mask[0] = True
    validation = np.flatnonzero(np.isclose(abs(angle), np.pi/8)).tolist()
    if len(validation) != 2:
        raise ValueError('The finite path archive must contain both reserved +/-22.5-degree energies')
    analytic_request = dict(schema='matrix.dvr.analytic_surface_request.v1', family='affine_periodic_hermite',
        coordinate_unit='radian', energy_unit='cm^-1', coordinates_radian=(2*angle[:, None]).tolist(),
        observations_E_G_H=observation.tolist(), observation_mask=observed_mask.tolist(),
        reference_hessian_cm_per_rad2=[[float(h[3, 3]/4)]], feature_scales_radian=[1.], reflection_offset_radian=[0.],
        sample_budget=len(points), adaptive_qm=False, validation_indices=validation,
        max_validation_error_cm=2., output_directory='keymaker_torsion_fit',
        candidates=[dict(name=f'degree{degree}_ridge{ridge}', powers=[[2*j] for j in range(degree+1)], ridge=ridge)
                    for degree in range(2, a.potential_degree+2) for ridge in (0., 1e-8, 1e-5)])
    analytic_path = out/'keymaker_torsion_request.json'
    if analytic_path.exists() and json.loads(analytic_path.read_text()) != analytic_request:
        raise ValueError('Immutable finite analytic-fit request changed')
    analytic_path.write_text(json.dumps(analytic_request, indent=2)+'\n')
    result_path = out/'keymaker_torsion_fit/analytic_surface_result.json'
    if not result_path.exists():
        run_analytic_surface_request(analytic_path)
    analytic_report = json.loads(result_path.read_text())
    if analytic_report.get('status') != 'fit_validated' or analytic_report['request_sha256'] != hashlib.sha256(analytic_path.read_bytes()).hexdigest():
        raise ValueError('Registered KeyMaker analytic function is not qualified for this immutable source request')
    model_path = Path(analytic_report['artifact'])
    model = periodic_surface_from_dict(json.loads(model_path.read_text()))
    vwater = model.evaluate(2*theta[:, None])
    fit_residual = model.evaluate(2*angle[:, None])-target
    if min(vwater) < -1e-4 or np.max(abs(fit_residual)) > 2.:
        raise ValueError('Parent-anchored finite torsion function fails energy or lower-bound qualification')
    frequency = np.fft.fftfreq(nwater, 1/nwater)
    derivative = lambda values: np.fft.ifft((1j*frequency)*np.fft.fft(values)).real
    volume_first = derivative(logvolume)
    vvolume = .25*derivative(kinetic[:, 3, 3]*volume_first)+.125*kinetic[:, 3, 3]*volume_first**2
    delta_g = np.einsum('ia,pij,jb->pab', pmap, kinetic[:, fast[:, None], fast[None, :]]-frame['kinetic_basis'], pmap, optimize=True)
    delta_h = np.einsum('ia,pij,jb->pab', qmap, force-frame['force_basis'], qmap, optimize=True)
    lin = linear@qmap
    mixed = kinetic[:, fast, 3]@pmap
    fft = lambda v: np.fft.fft(v, axis=0)/nwater
    coefficients = dict(scalar=fft(vwater+vvolume), linear=fft(lin),
        force=fft(delta_h), kinetic=fft(delta_g), mixed=fft(mixed), rotor=fft(kinetic[:, 3, 3]/2))
    def save(name, value):
        temporary = out/(name+'.tmp'); temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(out/name)
    def status(stage, **kw):
        save('status.json', dict(stage=stage, new_QM=0, **kw)); print(stage, kw, flush=True)
    request = dict(schema='matrix.benchmark.twisted_path_bath.v1', new_QM=0,
        degree=a.degree, bath_total=a.bath_total, fourier=a.fourier, potential_degree=a.potential_degree,
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('frame', 'field', 'potential')},
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(owner)).name:
            hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
            for owner in (exchange_adapted_frame, DisplacedOscillatorPolynomials, cartesian_internal_rotation_metric)},
        modes_retained=nv, bath_exchange_signs=frame['bath_exchange_signs'].tolist(),
        sector_rule='(-1)^m times transverse oscillator permutation parity',
        field_scope='Complete parent harmonic field and torsional coupling, original acquired periodic path; harmonic intrinsic-H and transverse displacement potential')
    request.update(protocol_id=analytic_report['policy_id'],
        analytic_request_sha256=analytic_report['request_sha256'], analytic_artifact_sha256=analytic_report['artifact_sha256'])
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text()) != request:
        raise ValueError('Immutable twisted-sector request changed')
    save('request.json', request)
    audit = dict(parent_harmonic_frequencies_cm=np.sqrt(eigh(h, np.linalg.inv(kinetic[0]), eigvals_only=True)).tolist(),
        potential_fit_residuals_cm=fit_residual.tolist(), potential_fit_RMS_cm=float(np.sqrt(np.mean(fit_residual**2))),
        potential_reference_jet_error=float(abs(4*model.evaluate(np.zeros((1, 1)), [2])[0]-h[3, 3])),
        potential_validation_error_cm=analytic_report['selected']['validation_energy_max_cm'],
        potential_minimum_cm=float(min(vwater)), potential_barrier_cm=float(max(vwater)-min(vwater)),
        basis_exchange_error=frame['exchange_closure_error'],
        exchange_odd_parent_force_retained=True,
        parent_odd_force_norm=float(np.linalg.norm(ho)))
    save('reference_audit.json', audit)
    np.savez_compressed(out/'coefficient_fields.npz', theta_rad=theta, complete_kinetic=kinetic,
        volume_potential_cm=vvolume, torsion_potential_cm=vwater, torsion_coefficients=model.coefficients,
        torsion_powers=model.powers, torsion_coordinate_multiplier=np.array(2.),
        parent_force=h, frame_Q=qmap, frame_P=pmap, **coefficients)
    polynomial = DisplacedOscillatorPolynomials(3, nb_phys, a.degree, a.bath_total, np.zeros(nv-1))
    common, average, product = {}, {}, {}
    for k in range(-2*a.fourier, 2*a.fourier+1):
        index = k % nwater
        common[k] = polynomial.terms(constant=coefficients['scalar'][index], linear=coefficients['linear'][index],
            second=coefficients['force'][index], momentum_second=coefficients['kinetic'][index])
        average[k] = polynomial.terms(momentum_linear=coefficients['mixed'][index])
        product[k] = polynomial.terms(constant=coefficients['rotor'][index])
    modes = np.arange(-a.fourier, a.fourier+1)
    operator = fourier_tensor_operator(modes, na, nb, common, average_blocks=average,
        product_blocks=product, fast_terms=harmonic['hamiltonian'].terms)
    rows = []
    for sign in (1, -1):
        target_file = out/f'sector_{sign}.json'
        if target_file.exists():
            rows.append(json.loads(target_file.read_text())); continue
        sector = restrict_exchange_sector(operator, modes, astates, bstates, frame['bath_exchange_signs'], sign)
        op = sector['operator']; rng = np.random.default_rng(20261027+sign)
        x = rng.normal(size=op.shape[0])+1j*rng.normal(size=op.shape[0]); x /= np.linalg.norm(x)
        y = rng.normal(size=len(x))+1j*rng.normal(size=len(x)); y /= np.linalg.norm(y)
        complete = operator@sector['embed'](x); exterior = complete.copy(); exterior[sector['indices']] = 0
        leakage = float(np.linalg.norm(exterior))
        hermitian = float(abs(np.vdot(x, op@y)-np.vdot(op@x, y)))
        if leakage > 1e-7 or hermitian > 1e-8:
            raise ValueError('Hamiltonian fails the full permutation sector or Hermitian closure')
        status('solving_physical_exchange_sector', exchange=sign, dimension=op.shape[0])
        energy, vector = eigsh(op, k=a.states, which='SA', tol=1e-10, v0=x)
        order = np.argsort(energy); energy = energy[order]; vector = vector[:, order]
        residual = np.linalg.norm(op@vector-vector*energy, axis=0)
        if max(residual) > 1e-6:
            raise ValueError('Twisted-sector eigensystem failed its residual')
        row = dict(exchange_eigenvalue=sign, energies_relative_to_basis_ZPE_cm=energy.tolist(),
            energies_cm=(energy+frame['zero_point_cm']).tolist(), eigen_residual_cm=residual.tolist(),
            sector_leakage_cm=leakage, hermiticity_error_cm=hermitian, dimension=op.shape[0])
        np.savez_compressed(out/f'sector_{sign}_states.npz', energies_cm=energy, vectors=vector,
            indices=sector['indices'], modes=modes, active_occupations=np.array(astates), bath_occupations=np.array(bstates))
        save(target_file.name, row); rows.append(row); print(json.dumps(row), flush=True)
    gap = rows[1]['energies_relative_to_basis_ZPE_cm'][0]-rows[0]['energies_relative_to_basis_ZPE_cm'][0]
    save('result.json', dict(request=request, reference_audit=audit, sectors=rows,
        signed_minus_plus_zero_J_gap_cm=gap, final_DeltaVib_ready=False, SE_ready=False,
        limitations=['Harmonic intrinsic-H displacement potential', 'Parent transverse force continuation, not a qualified global anharmonic field',
                     'No finite-J rotational transitions or experimental A/B assignment']))
    status('complete', physical_zero_J_gap_cm=gap)


if __name__ == '__main__':
    main()
