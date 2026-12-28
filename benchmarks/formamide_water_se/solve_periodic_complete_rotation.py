"""Matched full-tensor response for a saved periodic coupled nuclear control.

Rotational metric reference jets are continued by the lowest pi-periodic
functions matching their value, gradient and curvature. All fast coordinate
and Coriolis polynomial terms are retained. This is an explicitly declared
reference-jet continuation, not an acquired global rotational metric surface.
The harmonic subtraction matches this very model, not a separate 4D path.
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
    for key in ('reference', 'pilot', 'rotational-jets', 'partition', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--geometric-profile', type=Path)
    p.add_argument('--identity-fiber-control', action='store_true')
    a = p.parse_args()
    if not a.identity_fiber_control:
        raise ValueError('This identity-fiber rotational extension is a rejected diagnostic, not the physical transported-bath model')
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.sparse.linalg import LinearOperator, gmres
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    from matrix_trinity.covariance_adapted_bath import coupled_number_hamiltonian
    from matrix_trinity.periodic_coupled_bath import (periodic_momentum_frame,
        one_axis_displacement, PeriodicCoupledBath,
        DisplacedOscillatorPolynomials, fourier_tensor_operator)
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('Completed periodic response is preserved')
    def save(name, value):
        tmp = out/(name+'.tmp'); tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(out/name)
    def status(stage, **kw):
        save('status.json', dict(stage=stage, new_QM=0, **kw)); print(stage, kw, flush=True)
    report = json.loads((a.pilot/'result.json').read_text()); request = report['request']
    if request['degree'] < 2 or request['bath_total'] < 2:
        raise ValueError('Complete two-quantum reference response required in both oscillator factors')
    source = np.load(a.reference); jets = np.load(a.rotational_jets); partition = np.load(a.partition)
    n = len(source['full_force_cm']); theta_index = 3
    jacobian = np.eye(n)
    jacobian[3, 3] = report['reference_audit']['reference_water_native_angle_speed']
    inverse = np.linalg.inv(jacobian)
    h = jacobian.T @ source['full_force_cm'] @ jacobian
    mass = jacobian.T @ source['full_covariant_mass_metric'] @ jacobian
    g = KINETIC_CM_AMU_ANGSTROM2*np.linalg.inv(mass)
    frame = periodic_momentum_frame(g, h, theta_index, 3)
    qmap, pmap = frame['coordinate_map'], frame['momentum_map']
    fast = frame['fast_indices']; nf = len(fast)
    b0 = jets['equilibrium_tensor_cm']
    b1 = np.einsum('abi,ij->abj', jets['rotation_first_cm'], jacobian)
    b2 = np.einsum('abij,is,jt->abst', jets['rotation_second_cm'], jacobian, jacobian)
    cross = np.einsum('si,iaj,jt->sat', inverse, jets['coriolis_first_cm'], jacobian)
    # The constant nuclear metric and only these supplied rotational jets
    # define the exact local perturbative counterpart of the periodic model.
    hm = h.copy(); hm[:4, :4] = partition['path_H_cm']
    cubic = np.zeros((n, n, n)); cubic[:4, :4, :4] = partition['path_C_cm']
    g0 = np.zeros((n+3, n+3)); g0[:n, :n] = g; g0[n:, n:] = 2*b0
    g1 = np.zeros((n+3, n+3, n)); g1[:n, n:, :] = cross; g1[n:, :n, :] = cross.transpose(1, 0, 2)
    g1[n:, n:, :] = 2*b1
    counterpart = alpha_from_coordinate_metric(hm, cubic, g0, g1, 2*b2)
    model_delta = retained_alpha_tensor(counterpart, ())
    axes = jets['reference_axes']
    full_delta = axes.T @ partition['full_delta_tensor_MHz'] @ axes
    original_full = np.load(a.pilot/'fourier_potential.npz')
    intrinsic = original_full['intrinsic']
    from scipy.special import eval_hermite, gammaln
    from numpy.polynomial.hermite import hermgauss
    node, weight = hermgauss(request['quadrature'])
    meshes = np.meshgrid(node, node, node, indexing='ij')
    points = np.stack([v.ravel() for v in meshes], axis=1)
    wm = np.meshgrid(*([weight/np.sqrt(np.pi)]*3), indexing='ij')
    weights = np.prod(np.stack(wm), axis=0).ravel()
    harmonic = coupled_number_hamiltonian(frame, request['degree'], request['bath_total'])
    astates, bstates = harmonic['active_occupations'], harmonic['bath_occupations']
    na, nb = harmonic['active_dimension'], harmonic['bath_dimension']
    if not np.array_equal(points @ frame['active_map'].T, intrinsic):
        raise ValueError('Nuclear and rotational gauge quadratures differ')
    u = np.ones((len(points), na))
    for axis in range(3):
        for column, occupation in enumerate(astates):
            m = occupation[axis]
            u[:, column] *= eval_hermite(m, points[:, axis])*np.exp(-.5*(m*np.log(2)+gammaln(m+1)))
    u *= np.sqrt(weights)[:, None]
    potential_blocks = {}; phase_active = points @ frame['gauge_phase'][:3]
    fourier = original_full['fourier']; kmax = 2*request['fourier']
    for k in range(-kmax, kmax+1, 2):
        f = fourier[:, k % fourier.shape[1]]*np.exp(1j*k*phase_active)
        potential_blocks[k] = (u.T @ (f[:, None]*u), one_axis_displacement(bstates, k*frame['gauge_phase'][3]))
    status('constructing_gauge_completed_rotational_operators', active_basis=na, bath_basis=nb)
    linear_common = [dict() for _ in range(3)]
    linear_average = [dict() for _ in range(3)]
    quadratic = [[dict() for _ in range(3)] for _ in range(3)]
    c = frame['gauge_coordinate']
    profile = None; profile_matching = None
    if a.geometric_profile is not None:
        profile = np.load(a.geometric_profile)
        kvalues = tuple(range(-kmax, kmax+1, 2))
        indices = {int(k): i for i, k in enumerate(profile['frequencies'])}
        fc = {k: profile['coriolis_constant'][indices[k]].copy() for k in kvalues}
        bc = {k: profile['rotation_constant'][indices[k]].copy() for k in kvalues}
        bl = {k: profile['rotation_linear'][indices[k]].copy() for k in kvalues}
        def match_jets(coefficients, value, first, second=None):
            current = {order: sum((1j*k)**order*v for k, v in coefficients.items()) for order in range(3)}
            delta0 = value-current[0]; delta1 = first-current[1]
            coefficients[0] += delta0
            coefficients[2] += delta1/(4j); coefficients[-2] -= delta1/(4j)
            magnitude = max(float(abs(delta0).max()), float(abs(delta1).max()))
            if second is not None:
                delta2 = second-current[2]
                coefficients[0] += delta2/4
                coefficients[2] -= delta2/8; coefficients[-2] -= delta2/8
                magnitude = max(magnitude, float(abs(delta2).max()))
            return magnitude
        profile_matching = dict(
            maximum_coriolis_truncation_reference_correction_cm=match_jets(fc, np.zeros((n, 3)), cross[:, :, 3]),
            maximum_rotation_truncation_reference_correction_cm=match_jets(bc, b0, b1[:, :, 3], b2[:, :, 3, 3]),
            maximum_rotation_fast_truncation_reference_correction_cm=match_jets(bl, b1[:, :, fast], b2[:, :, fast, 3]))
    else:
        kvalues = (0, 2, -2)
    for k in kvalues:
        polynomials = DisplacedOscillatorPolynomials(3, nf-3, request['degree'], request['bath_total'],
                                                     k*frame['gauge_phase'])
        sine = 0. if k == 0 else (1/(4j) if k == 2 else -1/(4j))
        for axis in range(3):
            cf = cross[fast, axis][:, fast]
            constant_vertex = fc[k][:, axis] if profile is not None else sine*cross[:, axis, theta_index]
            common = dict(momentum_linear=pmap.T @ constant_vertex[fast])
            average = dict(constant=constant_vertex[theta_index]-c @ constant_vertex[fast])
            if k == 0:
                common['momentum_coordinate'] = pmap.T @ cf @ qmap
                average['linear'] = qmap.T @ (cross[theta_index, axis, fast]-c @ cf)
            linear_common[axis][k] = polynomials.terms(**common)
            linear_average[axis][k] = polynomials.terms(**average)
            for other in range(3):
                if profile is not None:
                    args = dict(constant=bc[k][axis, other], linear=qmap.T @ bl[k][axis, other])
                    if k == 0:
                        args['second'] = qmap.T @ profile['rotation_fast_second'][axis, other] @ qmap
                    quadratic[axis][other][k] = polynomials.terms(**args)
                elif k == 0:
                    quadratic[axis][other][k] = polynomials.terms(
                        constant=b0[axis, other]+b2[axis, other, theta_index, theta_index]/4,
                        linear=qmap.T @ b1[axis, other, fast],
                        second=qmap.T @ b2[axis, other][np.ix_(fast, fast)] @ qmap)
                else:
                    quadratic[axis][other][k] = polynomials.terms(
                        constant=sine*b1[axis, other, theta_index]-b2[axis, other, theta_index, theta_index]/8,
                        linear=sine*(qmap.T @ b2[axis, other, fast, theta_index]))
    response_request = dict(new_QM=0,
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('reference', 'rotational_jets', 'partition')},
        nuclear_request_sha256=hashlib.sha256((a.pilot/'request.json').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(owner)).name:
            hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
            for owner in (periodic_momentum_frame, coupled_number_hamiltonian, alpha_from_coordinate_metric)},
        rotational_continuation='Minimum pi-periodic Fourier continuation of full reference jets: theta -> sin(2 theta)/2, theta squared -> (1-cos(2 theta))/2',
        full_reference_delta_tensor_MHz=full_delta.tolist(), model_local_delta_tensor_MHz=model_delta.tolist(),
        experimental_substate_assignment='No A/B or spin assignment inferred', final_DeltaVib_ready=False)
    if profile is not None:
        response_request.update(geometric_profile_sha256=hashlib.sha256(a.geometric_profile.read_bytes()).hexdigest(),
            profile_truncation_reference_matching=profile_matching,
            rotational_continuation='Archived physical path higher-order inertia and mechanical connection, with complete positive rotational Schur completion and unchanged full parent reference jets')
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text()) != response_request:
        raise ValueError('Immutable periodic rotational request changed')
    save('request.json', response_request)
    rows = []
    for parity in (0, 1):
        target = out/f'sector_{parity}.json'
        if target.exists():
            rows.append(json.loads(target.read_text())); continue
        z = np.load(a.pilot/f'sector_{parity}_states.npz'); modes = z['modes']; vector = z['vectors'][:, 0]; energy = z['energies_cm'][0]
        model = PeriodicCoupledBath(modes, harmonic['hamiltonian'].terms, potential_blocks, frame['rotor_kinetic_cm'], na, nb)
        operator = model.operator(); size = len(vector)
        residual = float(np.linalg.norm(operator@vector-energy*vector))
        if residual > 1e-5:
            raise ValueError('Saved periodic eigenvector is incompatible with reconstructed Hamiltonian')
        lop = [fourier_tensor_operator(modes, na, nb, linear_common[axis], average_blocks=linear_average[axis]) for axis in range(3)]
        qop = [[fourier_tensor_operator(modes, na, nb, quadratic[axis][other]) for other in range(3)] for axis in range(3)]
        rng = np.random.default_rng(20261027+parity)
        x = rng.normal(size=size)+1j*rng.normal(size=size); x /= np.linalg.norm(x)
        y = rng.normal(size=size)+1j*rng.normal(size=size); y /= np.linalg.norm(y)
        hermitian_errors = [float(abs(np.vdot(x, op@y)-np.vdot(op@x, y))) for op in lop+[qop[i][j] for i in range(3) for j in range(i, 3)]]
        if max(hermitian_errors) > 1e-8:
            raise ValueError('Gauge-completed rotational operator is not Hermitian')
        diagonal = np.real(operator.diagonal_values)
        lift = max(1., float(max(abs(diagonal-energy))))
        def action(v):
            return operator@v-energy*v+lift*vector*np.vdot(vector, v)
        resolvent = LinearOperator(operator.shape, matvec=action, dtype=complex)
        safe = diagonal-energy+lift*abs(vector)**2
        safe = np.where(abs(safe)>1., safe, 1.)
        preconditioner = LinearOperator(operator.shape, matvec=lambda v: v/safe, dtype=complex)
        columns, solutions, errors = [], [], []
        for axis in range(3):
            status('solving_complete_periodic_rotational_response', sector=parity, axis=axis, dimension=size)
            rhs = lop[axis]@vector; rhs -= vector*np.vdot(vector, rhs)
            solution, info = gmres(resolvent, rhs, M=preconditioner, rtol=1e-9, atol=1e-12, restart=100, maxiter=100)
            solution -= vector*np.vdot(vector, solution)
            error = float(np.linalg.norm(action(solution)-rhs))
            if info or error > max(1e-8, 1e-8*np.linalg.norm(rhs)):
                raise RuntimeError('Full periodic rotational resolvent did not converge')
            columns.append(rhs); solutions.append(solution); errors.append(error)
        direct = np.array([[np.vdot(vector, qop[i][j]@vector).real for j in range(3)] for i in range(3)])
        virtual = -np.array([[np.vdot(columns[i], solutions[j]).real for j in range(3)] for i in range(3)])
        tensor = direct+(virtual+virtual.T)/2
        dvr_mhz = tensor*29979.2458
        hybrid = dvr_mhz+full_delta-model_delta
        # Report the complete tensor and eigenvalues; off-diagonal elements
        # are never discarded before principal-axis diagonalization.
        principal = np.linalg.eigvalsh(hybrid)[::-1]
        row = dict(sector=parity, nuclear_residual_cm=residual,
            rotational_hermiticity_error_cm=max(hermitian_errors), response_residual_cm=errors,
            DVR_tensor_MHz=dvr_mhz.tolist(), DVR_direct_tensor_MHz=(direct*29979.2458).tolist(),
            DVR_virtual_tensor_MHz=((virtual+virtual.T)*29979.2458/2).tolist(),
            hybrid_tensor_MHz=hybrid.tolist(), hybrid_principal_ABC_MHz=principal.tolist(),
            hybrid_BplusC_MHz=float(principal[1]+principal[2]),
            final_DeltaVib_ready=False, SE_ready=False)
        save(target.name, row); rows.append(row); print(json.dumps(row), flush=True)
    centroid = .5*(rows[0]['hybrid_BplusC_MHz']+rows[1]['hybrid_BplusC_MHz'])
    result = dict(request=response_request, sectors=rows, hybrid_BplusC_centroid_MHz=centroid,
        signed_plus_minus_BplusC_difference_MHz=rows[0]['hybrid_BplusC_MHz']-rows[1]['hybrid_BplusC_MHz'],
        scope='Complete periodic coupled reference-jet rotational control; variable transverse force field and global metric are not qualified',
        final_DeltaVib_ready=False, SE_ready=False)
    save('result.json', result); status('complete', hybrid_BplusC_centroid_MHz=centroid)


if __name__ == '__main__':
    main()
