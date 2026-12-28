"""Identity-fiber numerical control; not a physical full-bath exchange model.

The scalar is the archived analytic surface evaluated on the archived closed
Cartesian path and projected onto its verified water-H exchange. All seventeen
transverse coordinates remain explicit harmonic oscillators; no separate
transverse ZPE function is added. The full reference kinetic mixing is kept.
The mass metric and bath force field are frozen in a co-moving bath chart.
This declared approximation is a nuclear control, not a final SE correction.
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
    for key in ('reference', 'chart', 'path', 'surface', 'potential-reference', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--permutation', required=True)
    p.add_argument('--degree', type=int, default=3)
    p.add_argument('--bath-total', type=int, default=1)
    p.add_argument('--fourier', type=int, default=6)
    p.add_argument('--quadrature', type=int, default=11)
    p.add_argument('--water-nodes', type=int, default=64)
    p.add_argument('--states', type=int, default=3)
    p.add_argument('--identity-fiber-control', action='store_true')
    a = p.parse_args()
    if not a.identity_fiber_control:
        raise ValueError('A complete physical bath requires its transported exchange action. This legacy identity-fiber calculation may run only as an explicit numerical control.')
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh
    from scipy.special import eval_hermite, gammaln
    from numpy.polynomial.hermite import hermgauss
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    from matrix_trinity.covariance_adapted_bath import coupled_number_hamiltonian
    from matrix_trinity.periodic_coupled_bath import (
        periodic_momentum_frame, one_axis_displacement,
        oscillator_displacement, PeriodicCoupledBath)
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('Completed periodic model is preserved')
    def save(name, value):
        tmp = out/(name+'.tmp'); tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(out/name)
    def status(stage, **kw):
        save('status.json', dict(stage=stage, new_QM=0, **kw)); print(stage, kw, flush=True)
    if a.quadrature <= a.degree or a.water_nodes <= 4*a.fourier or a.water_nodes % 2:
        raise ValueError('Adequate Hermite quadrature and even unaliased water quadrature required')
    cfg = json.loads(a.chart.read_text())
    tree = InternalTreeChart(tuple(cfg['tree']['order']), tuple(map(tuple, cfg['tree']['references'])))
    q0 = np.array(cfg['reference_values']); active = np.array(cfg['active_indices'])
    archived = np.load(a.path)
    path = TerminalAnglePath.from_samples(tree, q0, active, archived['phi_rad'], archived['coordinates_A'])
    permutation = np.array(json.loads(a.permutation), int)
    if sorted(permutation.tolist()) != list(range(len(tree.order))):
        raise ValueError('Explicit complete atom permutation required')
    probe = np.array([[.2, -.1, .15, .7], [0., 0., 0., 0.]])
    shifted = probe.copy(); shifted[:, 3] += np.pi
    exchange_error = float(abs(path.evaluate(shifted)['geometry_A']-path.evaluate(probe)['geometry_A'][:, permutation]).max())
    if exchange_error > 1e-8:
        raise ValueError('The supplied half-period does not realize the declared atom exchange')
    origin = path.evaluate(np.zeros((1, 4)), second=True)
    cj = tree.coordinate_jet(origin['geometry_A'][0])
    jacobian = cj['first'][active] @ origin['tangents'][0].reshape(-1, 4)
    if abs(jacobian[3, 3]) < .01 or abs(jacobian[:3]-np.eye(4)[:3]).max() > 1e-8 or abs(jacobian[3, :3]).max() > 1e-8:
        raise ValueError('Path and source active coordinates have incompatible reference tangents')
    source = np.load(a.reference); h0 = source['full_force_cm']; mass = source['full_covariant_mass_metric']
    transform = np.eye(len(h0)); transform[:4, :4] = jacobian
    h = transform.T @ h0 @ transform; m = transform.T @ mass @ transform
    g = KINETIC_CM_AMU_ANGSTROM2*np.linalg.inv(m)
    frame = periodic_momentum_frame(g, h, 3, 3)
    harmonic = coupled_number_hamiltonian(frame, a.degree, a.bath_total)
    astates = harmonic['active_occupations']; bstates = harmonic['bath_occupations']
    na, nb = harmonic['active_dimension'], harmonic['bath_dimension']
    request = dict(schema='matrix.benchmark.periodic_complete_bath.v1', new_QM=0,
        active_intrinsic_count=3, explicit_transverse_count=len(h)-4,
        degree=a.degree, bath_total=a.bath_total, fourier=a.fourier,
        quadrature=a.quadrature, water_nodes=a.water_nodes, states=a.states,
        permutation=permutation.tolist(), exchange_geometry_error_A=exchange_error,
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('reference', 'chart', 'path', 'surface', 'potential_reference')},
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(owner)).name:
            hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
            for owner in (periodic_momentum_frame, coupled_number_hamiltonian, TerminalAnglePath)},
        model='Complete frozen reference kinetic matrix, constant full transverse harmonic force field, physical periodic scalar; co-moving bath labels invariant under the verified exchange',
        volume='Constant reference measure; no variable metric or volume correction',
        experimental_substate_assignment='No A/B or nuclear-spin assignment inferred')
    request['physical_bath_exchange_included'] = False
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text()) != request:
        raise ValueError('Immutable periodic request changed')
    save('request.json', request)
    # The linear reparameterization must conserve every source harmonic mode.
    wsource = np.sqrt(eigh(h0, mass/KINETIC_CM_AMU_ANGSTROM2, eigvals_only=True))
    wnew = np.sqrt(eigh(h, m/KINETIC_CM_AMU_ANGSTROM2, eigvals_only=True))
    local_h = h.copy(); local_h[:4, :4] = np.load(a.potential_reference)['path_H_cm']
    local_eigenvalues = eigh(local_h, m/KINETIC_CM_AMU_ANGSTROM2, eigvals_only=True)
    if min(local_eigenvalues) <= 0:
        raise ValueError('Exchange-projected scalar and complete bath have an unstable local reference')
    wlocal = np.sqrt(local_eigenvalues)
    audit = dict(complete_source_frequencies_cm=wsource.tolist(),
        coordinate_reparameterization_frequency_error_cm=float(abs(wsource-wnew).max()),
        model_local_frequencies_cm=wlocal.tolist(),
        scalar_projection_reference_frequency_change_cm=float(abs(wlocal-wsource).max()),
        reference_water_native_angle_speed=float(jacobian[3, 3]),
        complete_rotor_momentum_coefficient_cm=float(g[3, 3]),
        unitary_completed_rotor_momentum_coefficient_cm=frame['rotor_kinetic_cm'],
        gauge_bath_leakage=frame['gauge_bath_leakage'], all_modes_retained=True)
    save('reference_audit.json', audit)
    if audit['coordinate_reparameterization_frequency_error_cm'] > 1e-7:
        raise ValueError('Full source field changed in the reference coordinate transformation')
    node, weight = hermgauss(a.quadrature)
    meshes = np.meshgrid(node, node, node, indexing='ij')
    points = np.stack([v.ravel() for v in meshes], axis=1)
    wm = np.meshgrid(*([weight/np.sqrt(np.pi)]*3), indexing='ij')
    weights = np.prod(np.stack(wm), axis=0).ravel()
    values = np.ones((len(points), na))
    for axis in range(3):
        for column, occupation in enumerate(astates):
            n = occupation[axis]
            values[:, column] *= eval_hermite(n, points[:, axis])*np.exp(-.5*(n*np.log(2)+gammaln(n+1)))
    u = values*np.sqrt(weights)[:, None]
    gram_error = float(abs(u.T@u-np.eye(na)).max())
    if gram_error > 1e-8:
        raise ValueError('Intrinsic quadrature loses orthogonality')
    intrinsic = points @ frame['active_map'].T
    theta = np.arange(a.water_nodes)*2*np.pi/a.water_nodes
    water_geometry = path.evaluate(np.column_stack([np.zeros((len(theta), 3)), theta]))['geometry_A']
    water_native = np.array([np.angle(np.exp(1j*(tree.values(x)[active[3]]-q0[active[3]]))) for x in water_geometry])
    surface = periodic_surface_from_dict(json.loads(a.surface.read_text()))
    cache = out/'fourier_potential.npz'
    if cache.exists():
        z = np.load(cache)
        if not np.array_equal(z['intrinsic'], intrinsic) or not np.array_equal(z['theta'], theta):
            raise ValueError('Cached Fourier quadrature changed')
        fourier = z['fourier']; scalar_offset = float(z['scalar_offset'])
    else:
        status('evaluating_archived_analytic_potential', intrinsic_nodes=len(points), water_nodes=len(theta))
        q = np.zeros((len(points)*len(theta), 4))
        q[:, :3] = np.repeat(intrinsic, len(theta), axis=0)
        q[:, 3] = np.tile(water_native, len(points))
        potential = np.concatenate([surface.evaluate(q[i:i+256], allow_extrapolation=True)
                                    for i in range(0, len(q), 256)]).reshape(len(points), len(theta))
        potential = .5*(potential+np.roll(potential, len(theta)//2, axis=1))
        zero = np.zeros((2, 4)); zero[:, 3] = water_native[[0, len(theta)//2]]
        scalar_offset = float(np.mean(surface.evaluate(zero, allow_extrapolation=True)))
        potential -= scalar_offset
        potential -= .5*np.einsum('gi,ij,gj->g', intrinsic, h[:3, :3], intrinsic)[:, None]
        fourier = np.fft.fft(potential, axis=1)/len(theta)
        np.savez_compressed(cache, intrinsic=intrinsic, theta=theta, fourier=fourier, scalar_offset=scalar_offset)
    odd_fourier = float(abs(fourier[:, 1::2]).max())
    if odd_fourier > 1e-9:
        raise ValueError('Exchange-projected scalar mixes water permutation sectors')
    status('contracting_periodic_gauge_blocks', active_basis=na, bath_basis=nb)
    blocks = {}; phase_active = points @ frame['gauge_phase'][:3]
    for k in range(-2*a.fourier, 2*a.fourier+1, 2):
        f = fourier[:, k % len(theta)]*np.exp(1j*k*phase_active)
        aa = u.T @ (f[:, None]*u)
        bb = one_axis_displacement(bstates, k*frame['gauge_phase'][3])
        blocks[k] = (aa, bb)
    block_error = max(float(abs(blocks[-k][0]-blocks[k][0].conj().T).max()) for k in blocks)
    if block_error > 1e-8:
        raise ValueError('Gauge potential blocks fail Hermitian conjugacy')
    np.savez_compressed(out/'reference_frame.npz', **{k: v for k, v in frame.items() if isinstance(v, np.ndarray)})
    rows = []
    all_modes = np.arange(-a.fourier, a.fourier+1)
    for parity in (0, 1):
        modes = all_modes[all_modes % 2 == parity]
        state_file = out/f'sector_{parity}_states.npz'
        result_file = out/f'sector_{parity}.json'
        if state_file.exists() and result_file.exists():
            rows.append(json.loads(result_file.read_text())); continue
        model = PeriodicCoupledBath(modes, harmonic['hamiltonian'].terms, blocks,
                                   frame['rotor_kinetic_cm'], na, nb)
        operator = model.operator()
        rng = np.random.default_rng(20261027+parity)
        x = rng.normal(size=operator.shape[0])+1j*rng.normal(size=operator.shape[0]); x /= np.linalg.norm(x)
        y = rng.normal(size=len(x))+1j*rng.normal(size=len(x)); y /= np.linalg.norm(y)
        hermitian_error = float(abs(np.vdot(x, operator@y)-np.vdot(operator@x, y)))
        if hermitian_error > 1e-8:
            raise ValueError('Periodic coupled operator is not Hermitian')
        status('solving_periodic_exchange_sector', sector=parity, dimension=operator.shape[0])
        e, v = eigsh(operator, k=a.states, which='SA', tol=1e-10, v0=x)
        order = np.argsort(e); e, v = e[order], v[:, order]
        residual = np.linalg.norm(operator@v-v*e, axis=0)
        if max(residual) > 1e-6:
            raise ValueError('Periodic coupled eigensystem failed its residual criterion')
        ground = v[:, 0].reshape(len(modes), na, nb)
        sampled = np.einsum('ga,mab->gmb', u, ground, optimize=True)
        prob = np.sum(abs(sampled)**2, axis=(1, 2)); prob /= prob.sum()
        rms = np.sqrt(np.einsum('g,gi,gi->i', prob, intrinsic, intrinsic))
        angular_coefficients = {}
        for k in range(-2*a.fourier, 2*a.fourier+1):
            da = oscillator_displacement(astates, -k*frame['gauge_phase'][:3])
            db = one_axis_displacement(bstates, -k*frame['gauge_phase'][3])
            coefficient = 0j
            for i, mi in enumerate(modes):
                targets = np.flatnonzero(modes == mi-k)
                if len(targets):
                    transformed = da @ (db @ ground[i].T).T
                    coefficient += np.vdot(ground[targets[0]], transformed)
            angular_coefficients[k] = coefficient
        theta_plot = np.linspace(0, 2*np.pi, 257)
        density = sum(c*np.exp(1j*k*theta_plot) for k, c in angular_coefficients.items()).real/(2*np.pi)
        if min(density) < -1e-8 or abs(angular_coefficients[0]-1) > 1e-8:
            raise ValueError('Gauge-completed physical angular density failed')
        row = dict(sector=parity, exchange_eigenvalue=1 if parity == 0 else -1,
            energies_relative_to_fast_reference_ZPE_cm=e.tolist(),
            complete_model_energies_cm=(e+frame['zero_point_cm']).tolist(),
            eigen_residual_cm=residual.tolist(), hermiticity_error_cm=hermitian_error,
            dimension=operator.shape[0], intrinsic_rms_radian=rms.tolist(),
            intrinsic_probability_outside_one_radian=[float(prob[abs(intrinsic[:, j])>1].sum()) for j in range(3)],
            outer_fourier_mode_probability=float(np.sum(abs(ground[abs(modes) >= a.fourier-1])**2)),
            minimum_physical_angular_density=float(min(density)))
        np.savez_compressed(state_file, energies_cm=e, vectors=v, modes=modes,
            active_occupations=np.array(astates), bath_occupations=np.array(bstates),
            theta_rad=theta_plot, physical_angular_probability_density=density)
        save(result_file.name, row); rows.append(row)
        print(json.dumps(row), flush=True)
    gap = rows[1]['energies_relative_to_fast_reference_ZPE_cm'][0]-rows[0]['energies_relative_to_fast_reference_ZPE_cm'][0]
    result = dict(request=request, reference_audit=audit, sectors=rows,
        signed_minus_plus_zero_J_gap_cm=gap, quadrature_gram_error=gram_error,
        gauge_potential_conjugacy_error_cm=block_error, odd_scalar_fourier_error_cm=odd_fourier,
        fast_reference_ZPE_cm=frame['zero_point_cm'], new_QM=0,
        final_DeltaVib_ready=False, SE_ready=False,
        limitations=['Frozen complete reference mass metric and harmonic bath force field',
                     'Three intrinsic H angles remain a local oscillator representation',
                     'No finite-J rovibrational response or experimental A/B assignment'])
    save('result.json', result); status('complete', zero_J_gap_cm=gap, final_DeltaVib_ready=False)


if __name__ == '__main__':
    main()
