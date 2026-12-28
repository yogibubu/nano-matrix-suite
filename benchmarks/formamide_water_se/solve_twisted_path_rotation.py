"""Full-tensor rotation of the permutation-aware moving-chart nuclear model.

Rotational and zero-J coefficients are taken from the same Cartesian metric.
A local constant momentum gauge removes the reference q/J cross block only
for its unwrapped perturbative counterpart. The global periodic response keeps
the raw physical chart and its complete transverse exchange action.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('frame', 'field', 'pilot', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--raw-fast-body-control', action='store_true',
                        help='Diagnostic only: freeze non-Eckart fast tangents in a body-fixed chart')
    parser.add_argument('--finite-J-control-max',type=int,default=0,
                        help='Direct complete-product finite-J control, with checkpointed lowest branches')
    parser.add_argument('--adiabatic-mechanical',action='store_true',
                        help='Replace only the mechanical direct observable; retain parent VPT2 background once')
    parser.add_argument('--sector-fixed-rotation',type=Path,
                        help='Saved sector-specific mean-force tensors to include once in finite-J control')
    a = parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    if a.sector_fixed_rotation is not None and not a.finite_J_control_max:
        raise ValueError('A sector-specific constant tensor is supported only in the finite-J control')
    from scipy.sparse.linalg import LinearOperator, gmres
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
    from matrix_trinity.periodic_coupled_bath import DisplacedOscillatorPolynomials, fourier_tensor_operator
    from matrix_trinity.twisted_rotor_basis import exchange_adapted_frame, restrict_exchange_sector
    from matrix_trinity.covariance_adapted_bath import coupled_number_hamiltonian
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    from matrix_rovib.vibin import modes_from_hessian
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('Completed physical twisted response is preserved')
    def save(name, value):
        temp = out/(name+'.tmp'); temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(out/name)
    def status(stage, **kw):
        save('status.json', dict(stage=stage, new_QM=0, **kw)); print(stage, kw, flush=True)
    archive = np.load(a.frame); field = np.load(a.field)
    coefficients = np.load(a.pilot/'coefficient_fields.npz')
    nuclear = json.loads((a.pilot/'result.json').read_text()); request = nuclear['request']
    if request.get('protocol_id') != 'dvr-sparse-analytic-fit.v1':
        raise ValueError('Qualified KeyMaker analytic potential required')
    parent_h = coefficients['parent_force']; nv = len(parent_h); fast = np.delete(np.arange(nv), 3)
    masses = field['masses_amu']; nb_phys = nv-4; root = np.sqrt(np.repeat(masses, 3))
    sb = archive['bath_exchange']; sf = np.eye(nv-1); sf[3:, 3:] = sb
    count = len(archive['theta_rad'])-1
    first, end = archive['geometry_A'][0], archive['geometry_A'][-1]
    perm = np.array([np.flatnonzero(np.linalg.norm(first-point, axis=1)<1e-7)[0] for point in end])
    xhalf = archive['geometry_A'][:-1]; dhalf = archive['active_tangents'][:-1]
    qhalf = archive['mass_weighted_frames'][:-1]
    x = np.concatenate([xhalf, xhalf[:, perm]])
    d = np.concatenate([dhalf, dhalf[:, perm]])
    qp = np.einsum('pia,ab->pib', qhalf.reshape(count, len(masses), 3, nb_phys)[:, perm].reshape(count, len(root), nb_phys), sb)
    bath = np.concatenate([qhalf, qp])/root[None, :, None]
    centered = first-np.average(first, axis=0, weights=masses)
    inertia = np.einsum('i,ia,ia->', masses, centered, centered)*np.eye(3)-np.einsum('i,ia,ib->ab', masses, centered, centered)
    _, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:
        axes[:, -1] *= -1
    complete_metric = []
    for xx, dd, qq in zip(x, d, bath):
        tangent = np.concatenate([dd, qq.reshape(len(masses), 3, nb_phys)], axis=-1)
        if not a.raw_fast_body_control:
            # Freeze fast fibers in their instantaneous Eckart tangent frame.
            # Freezing raw terminal-rotation tangents would retain a large
            # coordinate-frame rotation while omitting its off-path gauge
            # derivatives. The torsion tangent and its LOCK connection remain.
            fast_jet = mass_eckart_cartesian_jet(xx, xx, masses, tangent[:, :, fast])
            tangent[:, :, fast] = fast_jet['tangents']
        tangent = np.einsum('ias,ab->ibs', tangent, axes)
        complete_metric.append(cartesian_internal_rotation_metric(xx@axes, masses, tangent)['kinetic_cm'])
    complete_metric = np.array(complete_metric)
    error = float(abs(complete_metric[:, :nv, :nv]-coefficients['complete_kinetic']).max())
    if error > 1e-8:
        raise ValueError('Rotational and nuclear Cartesian metric fields differ')
    mechanical_error=None
    if a.adiabatic_mechanical:
        from matrix_dvr.adiabatic_rotation import mechanical_rotation_tensor
        from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
        mechanical=mechanical_rotation_tensor(complete_metric,nv)
        # Independent locked-inertia check in the same fixed body frame.
        expected=[]
        for xx in x:
            xx=(xx-np.average(xx,axis=0,weights=masses))@axes
            inertia=np.einsum('i,ia,ia->',masses,xx,xx)*np.eye(3)-np.einsum('i,ia,ib->ab',masses,xx,xx)
            expected.append(np.linalg.inv(inertia)*KINETIC_CM_AMU_ANGSTROM2)
        mechanical_error=float(abs(mechanical-np.array(expected)).max())
        if mechanical_error>1e-6:raise ValueError('Mechanical observable differs from locked inverse inertia')
        complete_metric[:,:nv,nv:]=0.;complete_metric[:,nv:,:nv]=0.
        complete_metric[:,nv:,nv:]=mechanical
    # Preserve the exact saved basis gauge. Roundoff from a rigid body rotation
    # must not re-diagonalize a degenerate +1 exchange eigenspace differently.
    gfast = coefficients['complete_kinetic'][0][np.ix_(fast, fast)]
    frame = exchange_adapted_frame(gfast, parent_h[np.ix_(fast, fast)], sf, 3)
    qmap, pmap = frame['coordinate_map'], frame['momentum_map']
    if max(abs(qmap-coefficients['frame_Q']).max(),abs(pmap-coefficients['frame_P']).max()) > 1e-8:
        raise ValueError('Saved and reconstructed exchange-adapted basis differ')
    harmonic = coupled_number_hamiltonian(frame, request['degree'], request['bath_total'])
    astates, bstates = harmonic['active_occupations'], harmonic['bath_occupations']
    na, nb = harmonic['active_dimension'], harmonic['bath_dimension']
    polynomial = DisplacedOscillatorPolynomials(3, nb_phys, request['degree'], request['bath_total'], np.zeros(nv-1))
    fft = lambda v: np.fft.fft(v, axis=0)/len(v)
    frequency = np.fft.fftfreq(len(x), 1/len(x))
    derivatives = {order: np.einsum('k,kij->ij', (1j*frequency)**order, fft(complete_metric)).real for order in (1, 2)}
    # A local unwrapped momentum shift is a unitary gauge for each external
    # rotational direction; it preserves the isolated-band quadratic response.
    # It is not applied to the global periodic wavefunction or its boundary.
    g0 = complete_metric[0]
    shift = -np.linalg.solve(g0[:nv, :nv], g0[:nv, nv:])
    transformation = np.eye(nv+3); transformation[nv:, :nv] = shift.T
    local_g = transformation @ g0 @ transformation.T
    local_g1 = np.zeros((nv+3, nv+3, nv)); local_g1[:, :, 3] = transformation @ derivatives[1] @ transformation.T
    local_r2 = np.zeros((3, 3, nv, nv)); local_r2[:, :, 3, 3] = (transformation @ derivatives[2] @ transformation.T)[nv:, nv:]
    counterpart = alpha_from_coordinate_metric(parent_h, np.zeros((nv, nv, nv)), local_g, local_g1, local_r2)
    model_delta = retained_alpha_tensor(counterpart, ())
    # Background contraction uses the original complete Cartesian F2/F3 once.
    # Coordinates, cubic and tensor frame are transformed together; no mode
    # rows are removed from the electronic force field.
    original = field['coordinates_angstrom']; old = original-np.average(original, axis=0, weights=masses)
    u, _, vt = np.linalg.svd((old*masses[:, None]).T@centered)
    rotation = u@np.diag([1., 1., np.linalg.det(u@vt)])@vt
    source_w, modes = modes_from_hessian(masses, field['F2'][np.tril_indices(len(root))], original)
    mode_original = modes.transpose(1, 2, 0)/np.sqrt(masses)[:, None, None]
    mode_body = np.einsum('ias,ab->ibs', mode_original, rotation@axes)
    bohr = .529177210903; hartree = 219474.6313705
    flat = mode_original.reshape(len(root), nv)
    full_h = flat.T @ field['F2'] @ flat*hartree/bohr**2
    full_c = np.einsum('ijk,ia,jb,kc->abc', field['F3'], flat, flat, flat, optimize=True)*hartree/bohr**3
    zero_second = np.zeros(mode_body.shape+(nv,))
    metric = cartesian_internal_rotation_metric(first@axes, masses, mode_body, zero_second)
    second = eckart_rotational_metric_second(first@axes, masses, mode_body, zero_second)
    background = alpha_from_coordinate_metric(full_h, full_c, metric['kinetic_cm'], metric['kinetic_first_cm'], second['rotational_second_cm'])
    full_delta = retained_alpha_tensor(background, ())
    equilibrium = local_g[nv:, nv:]*29979.2458/2
    response_request = dict(new_QM=0, reference_modes=nv, electronic_modes_removed=False,
        finite_J_control_max=a.finite_J_control_max,
        adiabatic_mechanical=a.adiabatic_mechanical,mechanical_inverse_inertia_error_cm=mechanical_error,
        sector_fixed_rotation_sha256=None if a.sector_fixed_rotation is None else hashlib.sha256(a.sector_fixed_rotation.read_bytes()).hexdigest(),
        protocol_id=request['protocol_id'], source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest() for key in ('frame', 'field')},
        nuclear_request_sha256=hashlib.sha256((a.pilot/'request.json').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(owner)).name: hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
                      for owner in (cartesian_internal_rotation_metric, alpha_from_coordinate_metric, restrict_exchange_sector)},
        source_full_delta_tensor_MHz=full_delta.tolist(), model_local_delta_tensor_MHz=model_delta.tolist(),
        equilibrium_tensor_MHz=equilibrium.tolist(), full_metric_reconstruction_error_cm=error,
        source_Cartesian_frequency_closure_cm=float(abs(background['frequencies_cm']-source_w).max()),
        reference_momentum_gauge_cross_error=float(abs(local_g[:nv, nv:]).max()),
        scope='Same moving Cartesian metric and transverse permutation in zero-J and rotational response; full source minus matched model local correction plus periodic response',
        fast_fiber_frame='raw-body diagnostic' if a.raw_fast_body_control else 'instantaneous reference-path Eckart tangents',
        limitations=['Harmonic intrinsic and transverse displacement potential', 'Metric frozen off the acquired torsional path', 'No experimental A/B assignment or finite-J line reduction'])
    if a.adiabatic_mechanical:
        response_request['scope']='Adiabatic mechanical direct observable: full parent VPT2 background minus matching local direct counterterm plus DVR mechanical average; no variational virtual replacement'
        response_request['limitations'].append('Adiabatic rotation: nonadiabatic variational response omitted by declared model')
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text()) != response_request:
        raise ValueError('Immutable physical rotational response request changed')
    save('request.json', response_request)
    full_fft = fft(complete_metric)
    common, average, product = {}, {}, {}
    linear, linear_average = [dict() for _ in range(3)], [dict() for _ in range(3)]
    quadratic = [[dict() for _ in range(3)] for _ in range(3)]
    modes = np.arange(-request['fourier'], request['fourier']+1)
    for k in range(-2*request['fourier'],2*request['fourier']+1):
        i = k % len(x)
        common[k] = polynomial.terms(constant=coefficients['scalar'][i], linear=coefficients['linear'][i],
            second=coefficients['force'][i], momentum_second=coefficients['kinetic'][i])
        average[k] = polynomial.terms(momentum_linear=coefficients['mixed'][i])
        product[k] = polynomial.terms(constant=coefficients['rotor'][i])
        for axis in range(3):
            linear[axis][k] = polynomial.terms(momentum_linear=pmap.T@full_fft[i, fast, nv+axis])
            linear_average[axis][k] = polynomial.terms(constant=full_fft[i, 3, nv+axis])
            for other in range(3):
                quadratic[axis][other][k] = polynomial.terms(constant=full_fft[i,nv+axis,nv+other]/2)
    complete_operator = fourier_tensor_operator(modes, na, nb, common, average_blocks=average, product_blocks=product,
                                               fast_terms=harmonic['hamiltonian'].terms)
    rows = []
    for sign in (1, -1):
        target = out/f'sector_{sign}.json'
        if target.exists():
            rows.append(json.loads(target.read_text())); continue
        saved = np.load(a.pilot/f'sector_{sign}_states.npz')
        restricted = restrict_exchange_sector(complete_operator, modes, astates, bstates, frame['bath_exchange_signs'], sign)
        if not np.array_equal(restricted['indices'],saved['indices']):
            raise ValueError('Nuclear and rotational physical exchange sectors differ')
        op = restricted['operator']; vector = saved['vectors'][:,0]; energy = saved['energies_cm'][0]
        residual = float(np.linalg.norm(op@vector-energy*vector))
        if residual > 1e-5:
            raise ValueError('Saved nuclear state is not a qualified eigenstate of this response Hamiltonian')
        lop = [restrict_exchange_sector(fourier_tensor_operator(modes, na, nb, linear[axis], average_blocks=linear_average[axis]),
               modes, astates, bstates, frame['bath_exchange_signs'], sign)['operator'] for axis in range(3)]
        qop = [[restrict_exchange_sector(fourier_tensor_operator(modes, na, nb, quadratic[i][j]),
                modes, astates, bstates, frame['bath_exchange_signs'], sign)['operator'] for j in range(3)] for i in range(3)]
        if a.finite_J_control_max:
            from matrix_trinity.rotational_product import unfactored_rotation_operator
            from matrix_rovib.native_rotor import angular_momentum_operators
            from scipy.sparse.linalg import lobpcg
            previous=energy;branches=[]
            fixed=(full_delta-model_delta)/29979.2458
            if a.sector_fixed_rotation is not None:
                correction=json.loads(a.sector_fixed_rotation.read_text())
                if correction['source_sha256']['field']!=hashlib.sha256(a.field.read_bytes()).hexdigest():
                    raise ValueError('Mean-force tensor and finite-J electronic parent fields differ')
                matching=[row for row in correction['sectors'] if row['exchange_eigenvalue']==sign]
                if len(matching)!=1:raise ValueError('Exactly one saved tensor per physical sector required')
                fixed+=np.asarray(matching[0]['rotational_mean_force_replacement_tensor_MHz'])/29979.2458
            for J in range(1,a.finite_J_control_max+1):
                path=out/f'finite_J{J}_sector_{sign}.json';checkpoint=out/f'finite_J{J}_sector_{sign}_states.npz'
                if path.exists():
                    row=json.loads(path.read_text());branches.append(row);previous=row['energy_cm'];continue
                angular=angular_momentum_operators(J,'Ir');nr=2*J+1
                full=unfactored_rotation_operator(op,lop,qop,angular,fixed_quadratic=fixed)
                diagonal=np.maximum(full.diagonal_values.real-energy,.05)
                pre=LinearOperator(full.shape,matvec=lambda v:np.asarray(v).ravel()/diagonal,
                    matmat=lambda v:v/diagonal[:,None],dtype=complex)
                direct=np.array([[np.vdot(vector,qop[i][j]@vector).real for j in range(3)] for i in range(3)])+fixed
                rotor=sum(direct[i,j]*(angular[i]@angular[j]+angular[j]@angular[i])/2 for i in range(3) for j in range(3))
                _,seed=np.linalg.eigh(rotor)
                X=np.load(checkpoint)['vectors'] if checkpoint.exists() else np.einsum('v,rk->vrk',vector,seed[:,:1]).reshape(len(vector)*nr,1)
                for batch in range(20):
                    ev,X=lobpcg(full,X,M=pre,largest=False,tol=1e-9,maxiter=100)
                    res=np.linalg.norm(full@X-X*ev,axis=0)
                    np.savez_compressed(checkpoint,vectors=X,energies_cm=ev,residuals_cm=res)
                    status('finite_J_control',exchange=sign,J=J,batch=batch,residual_cm=res.tolist())
                    if max(res)<1e-8:break
                if max(res)>=1e-8:raise RuntimeError('Resume finite-J checkpoint; qualification residual not reached')
                weight=float(np.sum(abs(vector.conj()@X[:,0].reshape(len(vector),nr))**2))
                row=dict(exchange_eigenvalue=sign,J=J,energy_cm=float(ev[0]),frequency_MHz=float((ev[0]-previous)*29979.2458),
                    residual_cm=float(res[0]),parent_band_weight=weight,nuclear_states=len(vector),new_QM=0)
                save(path.name,row);branches.append(row);previous=row['energy_cm']
            rows.append(dict(exchange_eigenvalue=sign,branches=branches));continue
        diagonal = np.real(op.diagonal_values); lift = max(1.,float(max(abs(diagonal-energy))))
        def action(v):return op@v-energy*v+lift*vector*np.vdot(vector,v)
        resolvent = LinearOperator(op.shape, matvec=action, dtype=complex)
        prediagonal = diagonal-energy+lift*abs(vector)**2
        prediagonal = np.where(abs(prediagonal)>1,prediagonal,1.)
        preconditioner = LinearOperator(op.shape, matvec=lambda v:v/prediagonal, dtype=complex)
        rhs_columns, solutions, errors = [], [], []
        for axis in range(3):
            status('solving_physical_rotational_response', exchange=sign, axis=axis, dimension=len(vector))
            rhs = lop[axis]@vector; rhs -= vector*np.vdot(vector,rhs)
            solution, info = gmres(resolvent,rhs,M=preconditioner,rtol=1e-9,atol=1e-12,restart=100,maxiter=100)
            solution -= vector*np.vdot(vector,solution)
            response_error = float(np.linalg.norm(action(solution)-rhs))
            if info or response_error > max(1e-8,1e-8*np.linalg.norm(rhs)):
                raise RuntimeError('Physical full-sector rotational resolvent did not converge')
            rhs_columns.append(rhs); solutions.append(solution); errors.append(response_error)
        direct = np.array([[np.vdot(vector,qop[i][j]@vector).real for j in range(3)] for i in range(3)])
        virtual = -np.array([[np.vdot(rhs_columns[i],solutions[j]).real for j in range(3)] for i in range(3)])
        tensor = (direct+(virtual+virtual.T)/2)*29979.2458
        hybrid = tensor+full_delta-model_delta; principal = np.linalg.eigvalsh(hybrid)[::-1]
        row = dict(exchange_eigenvalue=sign, DVR_tensor_MHz=tensor.tolist(),
            hybrid_tensor_MHz=hybrid.tolist(), hybrid_principal_ABC_MHz=principal.tolist(), hybrid_BplusC_MHz=float(sum(principal[1:])),
            rotational_direct_tensor_MHz=(direct*29979.2458).tolist(), rotational_virtual_tensor_MHz=((virtual+virtual.T)*29979.2458/2).tolist(),
            nuclear_residual_cm=residual, response_residual_cm=errors, physical_rotor_positive=bool(min(principal)>0),
            final_DeltaVib_ready=False, SE_ready=False)
        save(target.name,row); rows.append(row); print(json.dumps(row),flush=True)
    if a.finite_J_control_max:
        save('result.json',dict(request=response_request,sectors=rows,finite_J_control=True,
            maximum_J=a.finite_J_control_max,new_QM=0,final_DeltaVib_ready=False,SE_ready=False))
        status('complete');return
    save('result.json',dict(request=response_request,sectors=rows,
        hybrid_BplusC_centroid_MHz=float(np.mean([v['hybrid_BplusC_MHz'] for v in rows])),
        signed_plus_minus_BplusC_MHz=rows[0]['hybrid_BplusC_MHz']-rows[1]['hybrid_BplusC_MHz'],
        final_DeltaVib_ready=False,SE_ready=False))
    status('complete')


if __name__ == '__main__':main()
