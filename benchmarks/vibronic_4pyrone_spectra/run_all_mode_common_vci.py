"""Bounded all-27-mode common VCI, retaining the sampled full-native residual.

Exact one/pair modal integrals are controls, not a truncation of the PES.
Independent quadrature replicas and basis growth must qualify observables.
This driver does not infer a high-energy FGR from low eigenstates.
"""
import argparse
import hashlib
import itertools
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.fft import dst
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh,lobpcg,LinearOperator
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_gf.tabulated_vscf import _unit_sine_kinetic
from matrix_pdvci.tabulated_pairs import project_modal_pairs, project_sampled_residual, modal_mixture_indices
from matrix_pdvci.residual_control import QuadraticResidualControl, CubicResidualControl, fit_residual_polynomial_control
from matrix_pdvci.block_quadrature import BlockProductQuadrature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--caps', nargs='+', type=int, default=[2, 3])
    p.add_argument('--powers', nargs='+', type=int, default=[12, 14])
    p.add_argument('--sample-batch-size', type=int, default=65536)
    p.add_argument('--states', nargs='+', choices=('S0', 'T1'), default=['S0', 'T1'])
    p.add_argument('--modal-reference',choices=('common','S0','T1'),default='common')
    p.add_argument('--ground-operator',action='store_true')
    p.add_argument('--extra-four-quanta-states',dest='extra_quartic_states',type=int,default=0,
                   help='add this many states from total occupation four, ordered by modal excitation energy')
    p.add_argument('--reference-source',type=Path)
    p.add_argument('--proposal', choices=('ground', 'modal-marginal', 'modal-mixture'), default='ground')
    controls = p.add_mutually_exclusive_group()
    controls.add_argument('--constant-control', action='store_true')
    controls.add_argument('--quadratic-control', action='store_true')
    controls.add_argument('--cubic-control', action='store_true')
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified compute host required')
    if (min(args.caps) < 1 or max(args.caps) > (4 if args.extra_quartic_states else 3) or min(args.powers) < 10 or max(args.powers) > 20
            or not 1 <= args.sample_batch_size <= 65536
            or not 0<=args.extra_quartic_states<=8000
            or (args.extra_quartic_states and (args.caps!=[4] or args.states!=['T1'] or not args.reference_source
                 or not args.ground_operator or not args.cubic_control or args.modal_reference!='T1'))
            or (args.ground_operator and args.proposal!='modal-mixture')):
        raise ValueError('explicit bounded state and quadrature budgets required')
    work = args.root; args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'result.json').exists():
        previous=json.loads((args.output/'result.json').read_text())
        if previous.get('modal_reference','common')!=args.modal_reference:
            raise ValueError('saved modal reference differs; use a separate qualification directory')
        if previous.get('extra_four_quanta_states',0)!=args.extra_quartic_states:
            raise ValueError('saved source shell differs; use a separate qualification directory')
    source = work/'native-full-vscf-n31-p10-s20261027'
    z = np.load(work/'common-native-cuts.npz'); meta = json.loads((work/'preparation.json').read_text())
    names = ('S0', 'T1'); tables = {}; saved_modals = {}; n = 27; local = 6; size = 31; width = 12.
    supports = np.array(list(itertools.combinations(range(n), 2)))
    for state in names:
        with np.load(source/(state+'-tables.npz')) as data:
            tables[state] = {key: data[key] for key in ('one', 'origin', 'axis', 'common_origin')}
        tables[state]['pairs'] = np.load(work/'native-pair-control-n31'/(state+'-pairs.npz'))['pair_values']
        modal = np.load(work/'native-full-vscf-n31-p10-s20261027-aligned'/(state+'-modals.npz'))
        saved_modals[state] = (modal['modal_coefficients'], modal['energies_cm'])
    axis = tables['S0']['axis']; midpoint = tables['S0']['common_origin']
    if not np.array_equal(axis, tables['T1']['axis']) or not np.array_equal(midpoint, tables['T1']['common_origin']):
        raise ValueError('identical original product chart required')
    kinetic = _unit_sine_kinetic(size)/width**2
    modals = []
    for i in range(n):
        if args.modal_reference!='common':
            modals.append(saved_modals[args.modal_reference][0][i,:,:local])
            continue
        h = np.zeros((size, size))
        for state in names:
            u, energy = saved_modals[state][0][i], saved_modals[state][1][i]
            t = .5*z[state+'_kp_cm'][i, i]*kinetic
            # Recover the saved diagonal Hartree operator from ALL retained
            # eigen-equations, avoiding division by a tiny ground-state tail.
            density = np.sum(u*u, axis=1)
            if np.any(density == 0): raise ArithmeticError('saved modal support incomplete')
            v = np.sum(u*(u*energy-t@u), axis=1)/density
            if np.max(abs((t+np.diag(v))@u-u*energy)) > 1e-4:
                raise ArithmeticError('saved modal Hamiltonian cannot be reconstructed consistently')
            h += .5*(t+np.diag(v-energy[0]))
        _, u = eigh(h); modals.append(u[:, :local])
    modals = np.array(modals)
    if args.reference_source:
        old=np.load(args.reference_source/'shared-modals.npz')
        previous=json.loads((args.reference_source/'result.json').read_text())
        if (previous['field_hashes']!=meta['field_hashes'] or not np.array_equal(old['modals'],modals)
                or not np.array_equal(old['axis'],axis) or not np.array_equal(old['midpoint'],midpoint)):
            raise ValueError('frozen source chart, modal functions and fields must match')
    quadrature = sine_product_quadrature([[-6., 6.]], [size], [2*size+4])
    p_sine = quadrature['values'].T@quadrature['momenta'][:, 0]
    p_nodal = dst(dst(p_sine, type=1, norm='ortho', axis=0), type=1, norm='ortho', axis=1)
    momenta = np.array([u.T@p_nodal@u for u in modals])
    report = dict(host=socket.getfqdn(), mode_count=n, field_hashes=meta['field_hashes'],
        extra_four_quanta_states=args.extra_quartic_states,
        modal_reference=args.modal_reference,
        ground_operator=args.ground_operator,
        common_modal_functions=True, mixed_kinetic_retained=True, higher_mode_residual_retained=True,
        new_electronic_points=0, full_anharmonic_FGR_completed=False,
        proposal=args.proposal, constant_control=args.constant_control, quadratic_control=args.quadratic_control,
        cubic_control=args.cubic_control,
        scope='finite shared-modal VCI; exact pair controls plus independent full-native quadrature; no high-energy completeness claim', runs=[])
    np.savez_compressed(args.output/'shared-modals.npz', modals=modals, axis=axis, midpoint=midpoint)
    for state in args.states:
        field_path = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models')/state/'native-field.json'
        if hashlib.sha256(field_path.read_bytes()).hexdigest() != meta['field_hashes'][state]:
            raise ValueError('frozen field hash required')
        plan = CompiledNativeEnergyPlan(load_native_pic_field(field_path))
        reference = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
        def native(q):
            xyz = reference+np.einsum('pm,mac->pac', q, z['displacement_angstrom'])
            return (plan.energies(xyz, workers=8)-float(z[state+'_reference_energy_hartree']))*CM_PER_HARTREE
        def residual_values(ids):
            full = native(axis[ids]); control = np.full(len(ids), float(tables[state]['origin']))
            for i in range(n): control += tables[state]['one'][i, ids[:, i]]
            for k, (i, j) in enumerate(supports): control += tables[state]['pairs'][k, ids[:, i], ids[:, j]]
            return full-control
        one = np.array([u.T@(.5*z[state+'_kp_cm'][i, i]*kinetic+np.diag(tables[state]['one'][i]))@u
                        for i, u in enumerate(modals)])
        pairs = []
        for k, (i, j) in enumerate(supports):
            v = tables[state]['pairs'][k]
            ui, uj = modals[i], modals[j]
            pi = np.einsum('xa,xc->xac', ui, ui).reshape(size, -1)
            pj = np.einsum('yb,yd->ybd', uj, uj).reshape(size, -1)
            value = (pi.T@v@pj).reshape((local,)*4)
            value = value+z[state+'_kp_cm'][i, j]*np.einsum('ac,bd->acbd', momenta[i], momenta[j]).real
            pairs.append(value)
        pairs = np.array(pairs)
        for cap in args.caps:
            rows = [np.zeros(n, int)]
            for order in range(1, cap+1):
                for ids in itertools.combinations_with_replacement(range(n), order):
                    rows.append(np.bincount(ids, minlength=n))
            rows = np.array(rows)
            reference_rows=rows
            if args.extra_quartic_states:
                reference_rows=rows[rows.sum(axis=1)<=3]
                shell=rows[rows.sum(axis=1)==4]
                levels=saved_modals[state][1][:,:local]-saved_modals[state][1][:,:1]
                shell_energies=np.sum(levels[np.arange(n)[None,:],shell],axis=1)
                selected=np.argsort(shell_energies,kind='stable')[:args.extra_quartic_states]
                rows=np.vstack((reference_rows,shell[selected]))
            product_rule = (BlockProductQuadrature(tuple(modals),rows,reference_configurations=reference_rows,
                            maximum_workspace_bytes=96*1024**3)
                            if args.ground_operator else None)
            base = project_modal_pairs(one, supports, pairs, rows, constant=float(tables[state]['origin']),
                                       maximum_workspace_bytes=2*1024**3)
            if args.proposal == 'ground':
                proposal = .999*modals[:, :, 0]**2+.001/size
            else:
                # Exact one-mode marginals of the uniform selected product
                # mixture. This covers retained excitations, not only u0.
                proposal = np.array([np.sum(u*u*np.bincount(reference_rows[:, i], minlength=local)[None, :], axis=1)/len(reference_rows)
                                     for i, u in enumerate(modals)])
                proposal /= proposal.sum(axis=1, keepdims=True)
            def draw(power, seed):
                uniform = qmc.Sobol(n+int(args.proposal == 'modal-mixture'), scramble=True, seed=seed).random_base2(power)
                if args.proposal == 'modal-mixture':
                    return modal_mixture_indices(modals, reference_rows, uniform)
                return np.column_stack([np.minimum(size-1, np.searchsorted(np.cumsum(v), uniform[:, i]))
                                        for i, v in enumerate(proposal)])
            constant = 0.
            if args.constant_control:
                pilot_path = args.output/f'{state}-cap{cap}-pilot.npz'
                if pilot_path.exists():
                    pilot = np.load(pilot_path)
                    if not np.array_equal(pilot['proposal'], proposal): raise ValueError('frozen pilot proposal differs')
                    constant = float(pilot['constant'])
                else:
                    # Independent held-out pilot; the scalar is never fitted
                    # on production draws. It changes no potential value.
                    pilot_ids = draw(10, 20261101+cap)
                    pilot_values = residual_values(pilot_ids)
                    constant = float(np.median(pilot_values))
                    np.savez_compressed(pilot_path, constant=constant, values=pilot_values,
                        indices=pilot_ids, proposal=proposal)
            quadratic_control = None
            if args.quadratic_control or args.cubic_control:
                degree = 3 if args.cubic_control else 2
                pilot_path = args.output/f'{state}-cap{cap}-degree{degree}-pilot.npz'
                if args.reference_source:pilot_path=args.reference_source/f'{state}-cap3-degree{degree}-pilot.npz'
                if pilot_path.exists():
                    data = np.load(pilot_path)
                    if (not np.array_equal(data['proposal'], proposal)
                            or str(data['proposal_kind']) != args.proposal):
                        raise ValueError('frozen quadratic pilot proposal differs')
                    control_class = CubicResidualControl if args.cubic_control else QuadraticResidualControl
                    keys = ('center', 'scale', 'constant', 'linear', 'quadratic')+(('cubic',) if args.cubic_control else ())
                    quadratic_control = control_class(**{key: data[key] for key in keys})
                else:
                    pilot_ids = draw(14 if args.cubic_control else 12, 20261101+cap)
                    pilot_values = residual_values(pilot_ids)
                    quadratic_control = fit_residual_polynomial_control(axis[pilot_ids], pilot_values,
                        degree=degree, maximum_workspace_bytes=4*1024**3)
                    np.savez_compressed(pilot_path, **vars(quadratic_control), values=pilot_values,
                        indices=pilot_ids, proposal=proposal, proposal_kind=args.proposal)
                base += quadratic_control.project(modals, axis, rows, maximum_workspace_bytes=2*1024**3)
            for power in args.powers:
                for seed in (20261027, 20261028):
                    destination = args.output/f'{state}-cap{cap}-p{power}-s{seed}.json'
                    if destination.exists():
                        saved = json.loads(destination.read_text())
                        if (saved.get('proposal', 'ground') != args.proposal
                                or saved.get('ground_operator',False)!=args.ground_operator
                                or saved.get('modal_reference','common')!=args.modal_reference
                                or saved.get('constant_control', bool(saved.get('frozen_constant_control_cm', 0.))) != args.constant_control
                                or saved.get('quadratic_control', False) != args.quadratic_control
                                or saved.get('cubic_control', False) != args.cubic_control):
                            raise ValueError('saved projection controls differ; use a separate output directory')
                        report['runs'].append(saved); continue
                    started = perf_counter()
                    ids = draw(power, seed)
                    tag = '' if args.proposal == 'ground' else f'-cap{cap}-modal'
                    sample_path = args.output/f'{state}{tag}-p{power}-s{seed}-residual.npz'
                    if args.reference_source:
                        sample_path=args.reference_source/f'{state}-cap3-modal-p{power}-s{seed}-residual.npz'
                        if not sample_path.exists():raise FileNotFoundError('required frozen source residual checkpoint is missing')
                    if sample_path.exists():
                        data = np.load(sample_path)
                        if not np.array_equal(data['indices'], ids) or not np.array_equal(data['proposal'], proposal):
                            raise ValueError('saved residual quadrature differs')
                        residual = data['residual']
                    else:
                        residual = residual_values(ids)
                        np.savez_compressed(sample_path, residual=residual, indices=ids, proposal=proposal)
                    remaining = residual if quadratic_control is None else residual-quadratic_control.values(
                        axis[ids],**({'workers':16} if isinstance(quadratic_control,CubicResidualControl) else {}))
                    if product_rule is not None:
                        matrix=product_rule.residual_operator(ids,remaining-constant,
                            base=base if constant==0 else base+constant*np.eye(len(rows)),workers=16,sample_batch_size=16384)
                        guess=None
                        for previous_power in range(power-1,9,-1):
                            previous=args.output/f'{state}-cap{cap}-p{previous_power}-s{seed}.npz'
                            if previous.exists():
                                with np.load(previous) as old:
                                    if not np.array_equal(old['basis'],rows):raise ValueError('warm-start basis differs')
                                    guess=old['vectors'][:,0]
                                break
                        if guess is None and args.reference_source:
                            with np.load(args.reference_source/f'{state}-cap3-p{power}-s{seed}.npz') as old:
                                if not np.array_equal(old['basis'],rows[:len(old['basis'])]):raise ValueError('source reference is not a nested prefix')
                                guess=np.zeros(len(rows));guess[:len(old['basis'])]=old['vectors'][:,0]
                        if guess is not None:
                            shift=float(guess@(base@guess))
                            diagonal=np.maximum(abs(np.diag(base)-shift),1.)
                            preconditioner=LinearOperator(base.shape,dtype=float,
                                matvec=lambda x:np.asarray(x).reshape(-1)/diagonal,
                                matmat=lambda x:x/diagonal[:,None])
                            values,u,history=lobpcg(matrix,guess[:,None],M=preconditioner,largest=False,
                                tol=1e-5,maxiter=80,retResidualNormsHistory=True)
                            matrix.statistics.update(solver='diagonally preconditioned LOBPCG',residual_history_length=len(history))
                            if np.linalg.norm(matrix@u-u*values)>1e-4:
                                values,u=eigsh(matrix,k=1,which='SA',v0=u[:,0],tol=1e-11,maxiter=300,ncv=20)
                                matrix.statistics['fallback']='ARPACK smallest algebraic'
                        else:
                            values,u=eigsh(matrix,k=1,which='SA',v0=guess,tol=1e-11,maxiter=300,ncv=20)
                            matrix.statistics['solver']='ARPACK smallest algebraic'
                        gram=matrix.gram_diagonal
                    else:
                        correction, gram = project_sampled_residual(modals, rows, ids, proposal, remaining,
                            constant_control=constant, joint_modal_mixture=args.proposal == 'modal-mixture',
                            workers=16, sample_batch_size=args.sample_batch_size, maximum_workspace_bytes=32*1024**3)
                        matrix = base+correction
                        values, u = eigh(matrix, subset_by_index=(0, 11), driver='evr', check_finite=False)
                    result = dict(state=state, cap=cap, product_states=len(rows), sample_power=power, seed=seed,
                        seconds=perf_counter()-started, energies_cm=values.tolist(),
                        maximum_eigen_residual_cm=float(np.max(np.linalg.norm(matrix@u-u*values, axis=0))),
                        residual_sample_RMS_cm=float(np.sqrt(np.mean(residual**2))),
                        remaining_sample_RMS_cm=float(np.sqrt(np.mean(remaining**2))),
                        quadrature_gram_diagonal_range=[float(np.min(gram)), float(np.max(gram))],
                        proposal=args.proposal, frozen_constant_control_cm=constant,
                        modal_reference=args.modal_reference,
                        ground_operator=args.ground_operator,
                        constant_control=args.constant_control, quadratic_control=args.quadratic_control,
                        cubic_control=args.cubic_control,
                        sample_batch_size=args.sample_batch_size,
                        sampled_quadrature_convergence_certified=False)
                    result['complete_total_occupation_shells']=3 if args.extra_quartic_states else cap
                    result['selected_four_quanta_states']=args.extra_quartic_states
                    result['reference_source']=str(args.reference_source) if args.reference_source else None
                    if args.extra_quartic_states:result['quartic_modal_energy_ceiling_cm']=float(shell_energies[selected].max())
                    np.savez_compressed(destination.with_suffix('.npz'), basis=rows, energies_cm=values, vectors=u)
                    if product_rule is not None:
                        result['operator_statistics']=dict(matrix.statistics)
                        del matrix
                    destination.write_text(json.dumps(result, indent=2)+'\n'); report['runs'].append(result)
                    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
                    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=16): main()
