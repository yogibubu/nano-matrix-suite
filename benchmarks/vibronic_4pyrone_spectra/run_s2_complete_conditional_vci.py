"""Finite variational qualification of the 27-coordinate conditional S2 model.

One inversion coordinate and 26 coupled quadratic transverse coordinates use
the qualified periodic field. The full 27-coordinate/rotation metric is frozen
in bath displacement only, with its inversion dependence and mixed blocks kept.
No bath zero point is added by hand and no electronic acquisition is performed.
"""
import argparse
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive,eval_primitive
from matrix_dvr.affine_periodic import AffinePeriodicHermiteSurface
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath
from matrix_dvr.full_metric import cartesian_affine_rotation_metric_grid
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_trinity.coupled_bath_galerkin import (contract_active_quadratic_bath,
    compress_coupled_tensor_operator, _normal)
from matrix_trinity.harmonic_occupations import weighted_harmonic_occupations

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-version',choices=('v2','v4'),default='v4')
    parser.add_argument('--extend',action='store_true',help='Add third bath shell at 24 and 32 contracted active states')
    parser.add_argument('--fourth-shell',action='store_true',help='One full fourth-shell control at 24 contracted active states')
    parser.add_argument('--warm-start',action='store_true',help='Fourth-shell checkpoint start in a separate output directory')
    parser.add_argument('--basis-control',choices=('primitive','contracted'),
        help='Independently refine sine/quadrature or the contracted inversion basis')
    parser.add_argument('--compression-check-only',action='store_true',
        help='Compare compressed and original actions on saved eigenvectors without a new eigensolve')
    parser.add_argument('--weighted-extension',choices=('q5-E3000','q6-E3000','q6-E4000'),
        help='Nested energy-weighted extension retaining every full fourth-shell word')
    parser.add_argument('--inversion-wall',type=float,default=3.5,
        help='Symmetric inversion walls for a separate fixed-field domain control')
    args=parser.parse_args()
    if not np.isfinite(args.inversion_wall) or not 3.5<=args.inversion_wall<=4.0:
        parser.error('Qualified wall-control range is 3.5 to 4.0')
    if args.inversion_wall!=3.5 and args.weighted_extension!='q6-E4000':
        parser.error('Domain control requires the final q6-E4000 occupation space')
    if args.weighted_extension and (args.warm_start or args.basis_control or args.extend or args.fourth_shell):
        parser.error('Weighted extensions are separate checkpointed controls')
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    start=perf_counter();fit=ROOT/('complete-conditional-bath-'+args.fit_version)
    audit=json.loads((fit/'result.json').read_text())
    if not audit['passed']:raise ValueError('Qualified complete conditional fit required')
    directory=('basis-primitive128-q320-v1' if args.basis_control=='primitive' else
        'basis-contracted32-bath4-v1' if args.basis_control=='contracted' else
        'variational-warm-v1' if args.warm_start else 'variational-v1')
    if args.weighted_extension:directory='basis-weighted-'+args.weighted_extension+'-v1'
    if args.inversion_wall!=3.5:directory=f'domain-w{args.inversion_wall:g}-'+directory
    out=fit/directory;out.mkdir(exist_ok=True)
    primitive_count=128 if args.basis_control=='primitive' else 96
    quadrature_count=320 if args.basis_control=='primitive' else 256
    chart=np.load(fit/'observations.npz');origin=chart['origin_angstrom'];m=chart['masses_amu']
    D=chart['transform_angstrom'].reshape(len(m),3,27)
    scalar=AffinePeriodicHermiteSurface.from_dict(json.loads((ROOT/'inversion-cut/periodic-inversion-fit-v3/periodic_surface.json').read_text()))
    bath=PeriodicResponseQuadraticBath.from_dict(json.loads((fit/'bath-field.json').read_text()))
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    bounds=[-args.inversion_wall,args.inversion_wall]
    rule=sine_product_quadrature([bounds],[primitive_count],[quadrature_count])
    points=np.zeros((quadrature_count,27));points[:,0]=rule['points'][:,0]
    angles=np.array([np.angle(np.exp(1j*(eval_primitive(primitive,origin+t*D[:,:,0])
        -provenance['planar_angle_radian']))) for t in points[:,0]])
    values=scalar.evaluate((angles-provenance['reference_displacement_radian'])[:,None],allow_extrapolation=True)
    transverse=bath.evaluate(angles[:,None],derivatives=False)
    metric=cartesian_affine_rotation_metric_grid(origin,m,D,points)
    ref=2;refs=np.load(fit/'conditional-reference.npz')
    kwargs=dict(kinetic_cm=metric['kinetic_cm'],potential_cm=values,
        bath_force_cm=transverse['hessian'],bath_kinetic_reference_cm=refs['kinetic_cm'][ref,1:27,1:27],
        bath_force_reference_cm=chart['hessian_cm'][ref],log_volume_gradient=metric['log_volume_gradient'][:,:1],
        bath_linear_force_cm=transverse['force'],assembly='tensor',maximum_bytes=16*1024**3)
    # The zero-occupation matrix includes exact exterior oscillator closure.
    # Its eigenvectors provide a contracted inversion basis, not a PES change.
    base=contract_active_quadratic_bath(rule['values'],rule['momenta'],maximum_total_quanta=0,**kwargs)
    dense=base.hamiltonian_cm@np.eye(primitive_count)
    e,u=eigh((dense+dense.T)/2)
    if args.compression_check_only:
        checkpoint=np.load(out/'active24-bath2.npz');core=checkpoint['inversion_basis']
        model=contract_active_quadratic_bath(rule['values']@core,
            np.einsum('gan,nk->gak',rule['momenta'],core),maximum_total_quanta=2,**kwargs)
        original=model.hamiltonian_cm
        compressed=compress_coupled_tensor_operator(original,maximum_error_cm=1e-5)
        vectors=checkpoint['vectors'];energies=checkpoint['energies_cm']
        probes=np.random.default_rng(5028).normal(size=(len(vectors),3));probes/=np.linalg.norm(probes,axis=0)
        errors=np.linalg.norm(compressed['operator']@probes-original@probes,axis=0)
        exact=np.linalg.norm(original@vectors-vectors*energies,axis=0)
        changed=np.linalg.norm(compressed['operator']@vectors-original@vectors,axis=0)
        bound=compressed['diagnostics']['operator_frobenius_error_bound_cm']
        passed=bool(max(errors)<bound+1e-7 and max(changed)<bound+1e-7 and max(exact)<.001)
        result=dict(host=socket.getfqdn(),passed=passed,compression=compressed['diagnostics'],
            probe_action_errors_cm=errors.tolist(),saved_state_action_changes_cm=changed.tolist(),
            original_eigen_residuals_cm=exact.tolist(),new_eigensolves=0,seconds=perf_counter()-start)
        save(out/'compression-check.json',result);print(json.dumps(result),flush=True)
        return
    rows=[]
    controls=[(16,0),(16,1),(16,2),(24,2)]+([(24,3),(32,3)] if args.extend else [])
    if args.fourth_shell:controls.append((24,4))
    if args.warm_start:controls=[(24,4)]
    if args.basis_control=='primitive':controls=[(24,3)]
    if args.basis_control=='contracted':controls=[(32,4)]
    occupation_control={}
    explicit_words=None
    if args.weighted_extension:
        total=int(args.weighted_extension[1]);budget=int(args.weighted_extension.split('E')[1])//250
        frequencies,_,_=_normal(kwargs['bath_kinetic_reference_cm'],kwargs['bath_force_reference_cm'])
        weights=np.ceil(frequencies/250).astype(int)
        prior_words=np.load(fit/'variational-warm-v1/active24-bath4.npz')['bath_occupations']
        extra=weighted_harmonic_occupations(weights,budget,maximum_total_quanta=total,maximum_states=50000)
        explicit_words=tuple(sorted(set(map(tuple,prior_words))|set(extra),key=lambda word:(sum(word),word)))
        if len(explicit_words)>45000:raise MemoryError('Declared 45000 bath-state budget exceeded')
        occupation_control=dict(weights=weights.tolist(),weight_unit_cm=250,weighted_budget=budget,
            retained_full_shell=4,added_words=len(explicit_words)-len(prior_words))
        controls=[(24,total)]
    for active,total in controls:
        name=f'active{active}-bath{total}';record=out/(name+'.json')
        if record.exists():rows.append(json.loads(record.read_text()));continue
        save(out/'progress.json',dict(status='running',case=name))
        tick=perf_counter();core=u[:,:active]
        model=contract_active_quadratic_bath(rule['values']@core,
            np.einsum('gan,nk->gak',rule['momenta'],core),maximum_total_quanta=total,bath_occupations=explicit_words,**kwargs)
        original=model.hamiltonian_cm
        compression=compress_coupled_tensor_operator(original,maximum_error_cm=1e-5)
        model.hamiltonian_cm=compression['operator']
        initial=None
        if args.warm_start or args.basis_control or args.weighted_extension:
            prior_path=(fit/'variational-warm-v1/active24-bath4.npz'
                if args.basis_control=='contracted' or args.weighted_extension else fit/'variational-v1/active24-bath3.npz')
            if args.weighted_extension:
                predecessor={'q6-E3000':('q5-E3000',5),'q6-E4000':('q6-E3000',6)}.get(args.weighted_extension)
                if predecessor:
                    label,cap=predecessor
                    candidate=fit/('basis-weighted-'+label+'-v1')/f'active24-bath{cap}.npz'
                    if candidate.exists():prior_path=candidate
            if args.inversion_wall!=3.5:
                prior_path=fit/'basis-weighted-q6-E4000-v1/active24-bath6.npz'
            prior=np.load(prior_path)
            if args.inversion_wall==3.5:
                shared=min(len(core),len(prior['inversion_basis']))
                overlap=core[:shared].conj().T@prior['inversion_basis'][:shared]
            else:
                # Overlap functions in physical space across unequal walls.
                # Equal sine indices are not the same primitive function.
                old_bounds=np.asarray(prior.get('inversion_bounds',[-3.5,3.5]))
                x,weight=np.polynomial.legendre.leggauss(384)
                lo=max(bounds[0],old_bounds[0]);hi=min(bounds[1],old_bounds[1])
                x=(lo+hi)/2+(hi-lo)*x/2;weight*=((hi-lo)/2)
                def waves(limits,count):
                    return np.sqrt(2/(limits[1]-limits[0]))*np.sin(
                        (x[:,None]-limits[0])*np.arange(1,count+1)*np.pi/(limits[1]-limits[0]))
                old=prior['inversion_basis']
                overlap=(waves(bounds,len(core))@core).conj().T@(
                    weight[:,None]*(waves(old_bounds,len(old))@old))
            mapped=np.einsum('ab,bnk->ank',overlap,prior['vectors'].reshape(overlap.shape[1],-1,4))
            initial=np.zeros((active,model.bath_dimension,4))
            lookup={tuple(word):i for i,word in enumerate(model.occupations)}
            for i,word in enumerate(prior['bath_occupations']):initial[:,lookup[tuple(word)],:]=mapped[:,i,:]
            initial=initial.reshape(active*model.bath_dimension,4)
        solution=model.solve(state_count=4,initial_vectors=initial)
        energies=solution['energies_cm'];vectors=solution['vectors']
        exact_residual=np.linalg.norm(original@vectors-vectors*energies,axis=0)
        if max(exact_residual)>.001:raise ValueError('Original Hamiltonian residual exceeds 0.001 cm-1')
        weights=np.sum(abs(vectors.reshape(active,model.bath_dimension,4))**2,axis=0)
        occupations=np.asarray(model.occupations)
        edge=occupations.sum(axis=1)==total
        row=dict(name=name,active_states=active,bath_total_quanta=total,
            bath_states=model.bath_dimension,dimension=len(vectors),energies_cm=energies.tolist(),
            excitation_energies_cm=(energies-energies[0]).tolist(),
            residuals_cm=solution['eigen_residual_norm_cm'].tolist(),
            probability_at_bath_cutoff=weights[edge].sum(axis=0).tolist(),
            maximum_eigen_residual_cm=float(max(solution['eigen_residual_norm_cm'])),
            original_operator_residuals_cm=exact_residual.tolist(),
            tensor_compression=compression['diagnostics'],
            eigensolver='checkpoint-preconditioned block LOBPCG' if args.warm_start or args.basis_control or args.weighted_extension else 'resident default',
            occupation_control=occupation_control,
            primitive_basis_count=primitive_count,quadrature_count=quadrature_count,
            inversion_bounds=bounds,
            assembly_hermiticity_error_cm=model.hermiticity_error_cm,
            seconds=perf_counter()-tick)
        np.savez_compressed(out/(name+'.npz'),**solution,inversion_basis=core,
            bath_occupations=occupations,quadrature_points_t=points[:,0],
            inversion_bounds=bounds,
            primitive_basis_count=primitive_count,quadrature_count=quadrature_count)
        save(record,row);rows.append(row);print(json.dumps(row),flush=True)
        save(out/'result.json',dict(host=socket.getfqdn(),runs=rows,new_electronic_points=0,
            model='periodic inversion plus full coupled 26-dimensional conditional quadratic bath',
            kinetic_model='full affine 27-mode metric at bath origin, frozen in bath displacement',
            all_27_coordinates_retained=True,all_transverse_mixed_quadratic_terms_retained=True,
            transverse_cubic_quartic_terms_omitted=True,volume_bath_derivatives_omitted=True,
            finite_basis_convergence_certified=False,complete_optical_spectrum_validated=False,
            wall_seconds=perf_counter()-start))
    save(out/'progress.json',dict(status='completed',cases=len(rows)))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
