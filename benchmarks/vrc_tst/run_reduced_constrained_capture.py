"""Approved rank reduction and matrix-regularized whole-field fitting.

Uses the frozen global basis and pooled data. No new electronic calls.
"""
import argparse,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,root,protocol):
    host=host_identity()
    from scipy.optimize import brentq,minimize_scalar
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_global_radial import (GlobalKernelFactor,GlobalRadialAngularResidual,
        radial_angular_jets,short_range_jets,grouped_training_folds)
    from matrix_architect.partitioned_residual import residual_covariance
    from matrix_kinetics.capture_radial_linear import pair_radial_design
    from matrix_kinetics.capture_pes import FragmentAngularGramChart
    from matrix_kinetics.capture_local_radial import SignedLocalRadialCorrection
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from refit_capture_shepard import ray_geometry,radial_signs
    cfg=json.loads(protocol.read_text());c=next(a for a in cfg['cases'] if a['id']==case)
    if case!='ch3oh_oh':
        evidence=json.loads((root/'ch3oh_oh/status.json').read_text())
        if not evidence.get('passed'):raise ValueError('positive reference must qualify before transfer')
    source=Path(c['source']);out=root/case;out.mkdir(parents=True,exist_ok=True)
    if sha256_file(source)!=c['source_sha256']:raise ValueError('QM changed')
    data=np.load(source,allow_pickle=False);held=data['held'];ids=data['ids'];legacy_train=np.setdiff1d(np.arange(len(ids)),held)
    train=np.arange(len(ids))
    fp=lambda a:hashlib.sha256(json.dumps(a,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    if fp(ids[legacy_train].tolist())!=c['construction_ids_sha256'] or fp(ids[held].tolist())!=c['excluded_ids_sha256']:raise ValueError('roles changed')
    xyz=data['xyz_angstrom'] if case=='ch3oh_oh' else data['xyz'];frames=data['frames']
    # Every acquired row belongs to the explicitly authorized pooled fit.
    observations=data['observations'][train] if case=='ch3oh_oh' else np.column_stack((data['energies'][train,0],data['derivatives'][train,0]))
    base=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')
    reference_path=base/'reference/pair_residual_scan_monotone/model.json' if case=='ch3oh_oh' else base/case/'qualification/final_scan_complete/model.json'
    reference=ScanCompletedPairInteraction.from_dict(json.loads(reference_path.read_text()))
    if case=='ch3oh_oh':
        replay=json.loads((base/'reference/demonstrated_replay.json').read_text())
        oldpred=np.load(base/'reference/pair_residual_scan_monotone/validation_cartesian.npz')['prediction']
        comparison=reference.predict_jets(xyz[train],frames[train])
        replay_error=float(abs(comparison-oldpred[train]).max())
        if not replay['passed'] or replay_error>1e-12:raise ValueError('canonical replay failed')
        atomic_json_write(out/'reference_replay.json',dict(passed=True,construction_prediction_max_change=replay_error,
            canonical_potential_id=replay['potential_id'],new_coefficient_solve=False),allow_nan=False)
    physical_path=Path('/Users/vincenzobarone/CodexRuns/bane-gaussian-powers-krep-20261214')/case/'model.json'
    physical_record=json.loads(physical_path.read_text())['parent']['pair'];projected=case!='ch3oh_oh';saved=None
    if projected:saved=SignedLocalRadialCorrection.from_dict(physical_record);mapped=saved.common
    else:mapped=MappedExpPEGaussianModel.from_dict(physical_record)
    fg=mapped.model.fragment_ids[:len(mapped.atoms)];groups=tuple(tuple(map(int,np.flatnonzero(fg==i))) for i in (0,1))
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz[train]);dq=np.einsum('nka,nap->nkp',frames[train],jac)
    extent=sum(np.mean(np.sum((xyz[train[0],list(g)]-xyz[train[0],list(g)].mean(0))**2,axis=1)) for g in groups)
    stop=1+sum(map(len,groups));z,dz=radial_angular_jets(q,dq,extent,stop)
    rmax=float(z[:,0].max());transition=max(1.,float(np.ptp(z[:,0]))/4)
    jets=short_range_jets(z,dz,rmax,transition)
    if case=='ch3oh_oh':
        oldpairs=reference.parent.chart.pairs;pa,pb=groups;perms=[]
        for p in reference.parent.residual.symmetry_permutations:
            amap={};bmap={}
            for k,(b,a) in enumerate(oldpairs):
                bb,aa=oldpairs[p[k]];amap[pa.index(a)]=pa.index(aa);bmap[pb.index(b)]=pb.index(bb)
            perms.append(tuple([0]+[1+amap[i] for i in range(len(pa))]+[1+len(pa)+bmap[j] for j in range(len(pb))]
                +[1+len(pa)+len(pb)+amap[i]*len(pb)+bmap[j] for i in range(len(pa)) for j in range(len(pb))]))
    else:
        roles=Path('/Users/vincenzobarone/CodexRuns/bane-hermite-covered-20261211')/case/'request.json'
        perms=[tuple(p) for p in json.loads(roles.read_text())['permutations']]
    local={int(i):j for j,i in enumerate(train)};patches=[];seen=set();radial_groups=[]
    for patch in reference.patches:
        members=tuple(patch.training_indices)
        if members in seen:continue
        seen.add(members);patches.append(patch)
        if any(i not in local for i in members):raise ValueError('radial ray contains excluded observations')
        radial_groups.append([local[i] for i in members])
    _,orbits=grouped_training_folds(z,perms,ids[train],[],5)
    cv_groups=list(orbits);deletion_kind=['configuration_orbit']*len(cv_groups)
    # Whole acquired ray, including former controls geometrically on that ray.
    seen_rays=set()
    for patch in reference.patches:
        features=patch.chart.features(xyz)
        members=set(np.flatnonzero(abs(features[:,1:]).max(1)<=1e-7).tolist())
        for orbit in orbits:
            if members.intersection(orbit):members.update(orbit)
        members=tuple(sorted(members))
        if members and members not in seen_rays and members not in cv_groups:
            seen_rays.add(members);cv_groups.append(members);deletion_kind.append('whole_radial_ray')
    if any(len(g)>=len(train)-1 for g in cv_groups):raise ValueError('deletion removes entire data set')
    request=dict(protocol_sha256=sha256_file(protocol),source_sha256=sha256_file(source),
        physical_checkpoint_sha256=sha256_file(physical_path),driver_sha256=sha256_file(__file__),
        owner_sha256=sha256_file(sys.modules[GlobalKernelFactor.__module__].__file__),host=host,
        authorization='User approved constrained whole-field regularization on 14 December 2026',
        candidates=24,construction=len(train),excluded=0,legacy_excluded=len(held),new_qm=0,
        roles_version='all-points-exclusion.v1',user_authorized_pooling=True,external_validation=False,
        radial_maximum_angstrom=rmax,transition_angstrom=transition,permutations=perms)
    from matrix_kinetics import capture_constrained_global as constrained
    from matrix_kinetics import capture_reduced_global as reduced
    request.update(schema='matrix.capture.reduced-constrained-function.v1',reduced_owner_sha256=sha256_file(reduced.__file__),
        spectral_policy='matrix_numerics.adaptive_singular_spectrum native defaults',
        quadratic_matrix_policy='Tikhonov shift to square-root-epsilon condition',
        initialization_checkpoint_root='/Users/vincenzobarone/CodexRuns/bane-constrained-global-20261214',
        constrained_owner_sha256=sha256_file(constrained.__file__),
        solver='SLSQP',maxiter=500,ftol=1e-12,physical_ridge=1e-8,shape_grid=257,shape_audit_grid=2049,
        shape_exchange_cycles=8,normalized_primal_gate=1e-8,projected_kkt_gate=1e-8,
        bending='normalized full radial slope divided differences',analytic_queries_only=True)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=json.loads(json.dumps(request)):raise ValueError('checkpoint protocol changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    atomic_json_write(out/'deletion_plan.json',dict(groups=cv_groups,kind=deletion_kind,original_excluded_indices=held.tolist(),
        all_points_used=True,original_role_arrays_changed=False),allow_nan=False)
    def make_physical(exponent,co=None):
        r=mapped.model.to_dict();ng=len(r['epsilon_hartree']);refs=np.array(r['r_min_angstrom'])
        r['alpha']=(exponent*refs).tolist();a=np.zeros((ng,4)) if co is None else co.reshape(ng,4)
        for j,key in enumerate(('epsilon_hartree','attraction4_hartree','attraction6_hartree','attraction8_hartree')):r[key]=a[:,j].tolist()
        model=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(r))
        if projected:return model,SignedLocalRadialCorrection(model,saved.basis,np.zeros_like(saved.coefficients))
        return model,model
    zero,meanfield=make_physical(3.)
    def physical_jets(field,x,f):
        if hasattr(field,'predict_jets'):return field.predict_jets(x,f)
        e,g,_,_=field.evaluate_arrays(x);return np.column_stack((e,np.einsum('nka,na->nk',f,g.reshape(len(x),-1))))
    mean=physical_jets(meanfield,xyz[train],frames[train]);target=observations-mean
    design={}
    for b in (2.,3.,4.):
        a=pair_radial_design(zero,xyz[train],frames[train],b,reference=zero.model.r_min_angstrom,form='exp-gaussian-powers',beta=.5,repulsion_scale=.85)
        if projected:a=.5*(a+pair_radial_design(zero,-xyz[train],-frames[train],b,reference=zero.model.r_min_angstrom,form='exp-gaussian-powers',beta=.5,repulsion_scale=.85))
        design[b]=a
    # Algebraic compatibility at acquired nodes, before any coefficient solve.
    compatibility=[];conflicts=[]
    for ray,patch in enumerate(patches):
        nodes=np.array(patch.electronic.record['radii'])
        xx,ff=ray_geometry(patch,{'xyz':xyz},nodes)
        qq,jj=chart.jets(xx);dd=np.einsum('nka,nap->nkp',ff,jj)
        signs,margins=radial_signs(patch,nodes)
        for k,radius in enumerate(nodes):
            distance=abs(xyz-xx[k]).max(axis=(1,2));i=int(distance.argmin())
            if distance[i]>1e-8:
                compatibility.append(dict(ray=ray,radius=float(radius),audited=False,reason='no identical Cartesian source node'))
                continue
            coeff=np.linalg.lstsq(dq[i].T,dd[k,0],rcond=1e-12)[0]
            direction_error=float(abs(coeff@dq[i]-dd[k,0]).max())
            if direction_error>1e-10:
                compatibility.append(dict(ray=ray,radius=float(radius),audited=False,reason='radial direction not in acquired derivative span',direction_error=direction_error))
                continue
            projected=float(coeff@observations[i,1:]);width=float(1e-4*abs(coeff).sum())
            deficit=float(margins[k]-signs[k]*projected-width)
            row=dict(ray=ray,radius=float(radius),source_index=i,source_id=str(ids[i]),audited=True,
                directional_coefficients=coeff.tolist(),direction_error=direction_error,
                projected_radial_gradient=projected,projected_accuracy_halfwidth=width,
                frozen_radial_gradient=float(patch.electronic.record['radial'][k]),
                required_sign=float(signs[k]),required_margin=float(margins[k]),incompatibility_deficit=deficit)
            compatibility.append(row)
            if deficit>1e-12:conflicts.append(row)
    atomic_json_write(out/'nodal_compatibility.json',dict(nodes=compatibility,conflicts=conflicts,
        no_coefficient_solve=True,passed_necessary_test=not conflicts),allow_nan=False)
    print(json.dumps(dict(stage='acquired-node compatibility',audited=sum(r['audited'] for r in compatibility),conflicts=len(conflicts))),flush=True)
    if conflicts:
        atomic_json_write(out/'status.json',dict(completed=True,passed=False,state='ACQUIRED_NODE_SHAPE_CONFLICT',
            conflicts=len(conflicts),coefficient_solves=0,new_qm=0,released_for_vrc_or_md=False),allow_nan=False)
        return

    from matrix_kinetics.capture_constrained_global import WhitenedGlobalBasis,phase_one,bending_rows
    from matrix_kinetics.capture_reduced_global import ReducedGlobalBasis,smooth_regularized_with_tube
    from scipy.linalg import solve_triangular
    old=Path('/Users/vincenzobarone/CodexRuns/bane-global-pooled-20261214')/case
    cache=out/'kernel_cache';cache.mkdir(exist_ok=True)
    ray_cache=[]
    for patch in patches:
        nodes=np.array(patch.electronic.record['radii'])
        radii=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],257)])
        xx,ff=ray_geometry(patch,{'xyz':xyz},radii);qq,jj=chart.jets(xx)
        dd=np.einsum('nka,nap->nkp',ff,jj);zz,dzz=radial_angular_jets(qq,dd,extent,stop)
        ray_cache.append(dict(patch=patch,radii=radii,xyz=xx,frames=ff,jets=short_range_jets(zz,dzz,rmax,transition)))
    def cross_covariance(query,training,lengths):
        # Batch to preserve the same covariance without a large descriptor temporary.
        rows=[]
        for start in range(0,len(query.descriptors),32):
            ix=np.arange(start,min(start+32,len(query.descriptors)))
            rows.append(residual_covariance(query.subset(ix),training,length=lengths,permutations=perms))
        return np.concatenate(rows)
    results=[]
    # Same frozen 24 candidates, in the predeclared order, no new parameter values.
    for lr in (.5,1.5):
        for la in (.35,.7):
            lengths=np.r_[lr,np.full(q.shape[1]-1,np.sqrt(3)*la)]
            kp=old/'kernel_cache'/f'kernel_r{lr}_a{la}.npy'
            full=np.load(kp,mmap_mode='r')
            cross=[]
            for i,ray in enumerate(ray_cache):
                cp=cache/f'cross_r{lr}_a{la}_ray{i}.npy'
                if not cp.exists():np.save(cp,cross_covariance(ray['jets'],jets,lengths)[1::2])
                cross.append(np.load(cp,mmap_mode='r'))
            for ridge in (1e-8,1e-5):
                saved=np.load(old/'kernel_cache'/f'factor_r{lr}_a{la}_l{ridge}_f-1.npy')
                factor=GlobalKernelFactor(jets,lengths=lengths,permutations=perms,ridge=ridge,kernel=full,saved_factor=saved)
                for exponent in (2.,3.,4.):
                    name=f'b{exponent:g}_r{lr:g}_a{la:g}_l{ridge:g}';co=out/name;co.mkdir(exist_ok=True)
                    if (co/'status.json').exists():
                        result=json.loads((co/'status.json').read_text());results.append(result);continue
                    basis=ReducedGlobalBasis.from_factor(factor,design[exponent])
                    atomic_json_write(co/'rank_reduction.json',basis.report,allow_nan=False)
                    print(json.dumps(dict(candidate=name,stage='rank reduction',**basis.report)),flush=True)
                    p=len(basis.physical_scales);floor=basis.physical_floor
                    target_flat=(target-design[exponent]@floor).ravel()/1e-4
                    shape=[];lower=[];bends=[];bendfixed=[]
                    for i,ray in enumerate(ray_cache):
                        a=pair_radial_design(zero,ray['xyz'],ray['frames'],exponent,
                            reference=zero.model.r_min_angstrom,form='exp-gaussian-powers',beta=.5,repulsion_scale=.85)[:,1,:]
                        if projected:
                            a=.5*(a+pair_radial_design(zero,-ray['xyz'],-ray['frames'],exponent,
                                reference=zero.model.r_min_angstrom,form='exp-gaussian-powers',beta=.5,repulsion_scale=.85)[:,1,:])
                        matrix=basis.query_matrix(a,cross[i]);fixed=physical_jets(meanfield,ray['xyz'],ray['frames'])[:,1]+a@floor
                        sign,margin=radial_signs(ray['patch'],ray['radii'])
                        shape.append(sign[:,None]*matrix/1e-4);lower.append((margin-sign*fixed)/1e-4)
                        bb,bf=bending_rows(ray['radii'],matrix,fixed);bends.append(bb);bendfixed.append(bf)
                    shape=np.concatenate(shape);lower=np.concatenate(lower);bend=np.concatenate(bends);bfixed=np.concatenate(bendfixed)
                    previous=np.load(old/(name+'.npz'))
                    old_checkpoint=Path('/Users/vincenzobarone/CodexRuns/bane-constrained-global-20261214')/case/name/'phase_one_checkpoint.npz'
                    if old_checkpoint.exists():
                        full_basis=WhitenedGlobalBasis.from_factor(factor,design[exponent])
                        checkpoint_x=np.load(old_checkpoint)['x'][1:]
                        previous_p,previous_c=full_basis.coefficients(checkpoint_x)
                        initial=basis.initial_from_full(previous_p,previous_c,factor)
                        initial_report=dict(source=str(old_checkpoint),sha256=sha256_file(old_checkpoint),
                            resumed_resolved_checkpoint_part=True,new_coefficient_fit=False)
                    else:
                        initial=basis.initial_from_full(previous['physical'],previous['coefficients'],factor)
                        initial_report=dict(source=str(old/(name+'.npz')),sha256=sha256_file(old/(name+'.npz')),
                            resumed_resolved_checkpoint_part=False,new_coefficient_fit=False)
                    atomic_json_write(co/'initialization.json',initial_report,allow_nan=False)
                    if (co/'phase_one.json').exists():
                        phase=json.loads((co/'phase_one.json').read_text());solution=np.load(co/'phase_one.npz')['x']
                    else:
                        np.savez_compressed(co/'problem.npz',data_matrix=basis.data_matrix,target=target_flat,
                            shape_matrix=shape,shape_lower=lower,regularizer=basis.regularizer,
                            bend_matrix=bend,bend_fixed=bfixed,initial=initial)
                        def progress(x,record):
                            atomic_json_write(co/'phase_one_progress.json',record,allow_nan=False)
                            np.savez_compressed(co/'phase_one_checkpoint.npz',x=x)
                            if record['iteration']%10==0:print(json.dumps(dict(candidate=name,stage='phase one',**record)),flush=True)
                        print(json.dumps(dict(candidate=name,stage='phase one started',variables=len(initial)+1,
                            constraints=2*len(target_flat)+len(lower))),flush=True)
                        solution,phase,dual=phase_one(basis.data_matrix,target_flat,shape,lower,initial,
                            physical_count=p,maxiter=500,checkpoint=progress)
                        atomic_json_write(co/'phase_one.json',phase,allow_nan=False)
                        np.savez_compressed(co/'phase_one.npz',x=solution,dual=dual)
                    if not phase['numerically_converged']:
                        result=dict(candidate=name,completed=True,passed=False,state='FEASIBILITY_NUMERICAL_FAIL',phase_one=phase)
                        atomic_json_write(co/'status.json',result,allow_nan=False);results.append(result)
                        # Stop on numerical failure, not another candidate or solver.
                        atomic_json_write(out/'status.json',dict(completed=True,passed=False,state='FEASIBILITY_NUMERICAL_FAIL',
                            results=results,new_qm=0,released_for_vrc_or_md=False),allow_nan=False)
                        return
                    if not phase['within_accuracy_tube']:
                        result=dict(candidate=name,completed=True,passed=False,state='FIXED_BASIS_INFEASIBLE' if phase['infeasible_to_numerical_certificate'] else 'FEASIBILITY_UNRESOLVED',phase_one=phase)
                        atomic_json_write(co/'status.json',result,allow_nan=False);results.append(result)
                        if result['state']=='FEASIBILITY_UNRESOLVED':
                            atomic_json_write(out/'status.json',dict(completed=True,passed=False,state=result['state'],results=results,new_qm=0,released_for_vrc_or_md=False),allow_nan=False);return
                        continue
                    def smoothing_progress(x,record):
                        atomic_json_write(co/'smoothing_progress.json',record,allow_nan=False)
                        np.savez_compressed(co/'smoothing_checkpoint.npz',x=x)
                    print(json.dumps(dict(candidate=name,stage='constrained smoothing started')),flush=True)
                    x,smoothing,dual=smooth_regularized_with_tube(basis.data_matrix,target_flat,shape,lower,solution,
                        basis.regularizer,bend,bfixed,physical_count=p,maxiter=500,checkpoint=smoothing_progress)
                    atomic_json_write(co/'smoothing.json',smoothing,allow_nan=False)
                    pp,cc=basis.coefficients(x);np.savez_compressed(co/'solution.npz',x=x,physical=pp,coefficients=cc,dual=dual)
                    result=dict(candidate=name,completed=True,passed=False,state='SMOOTHING_SOLVED_NEEDS_VALIDATION' if smoothing['numerically_converged'] else 'SMOOTHING_NUMERICAL_FAIL',phase_one=phase,smoothing=smoothing)
                    atomic_json_write(co/'status.json',result,allow_nan=False);results.append(result)
                    # No production cascade before the first molecular feasibility and smoothing audit.
                    atomic_json_write(out/'status.json',dict(completed=True,passed=False,state=result['state'],results=results,new_qm=0,released_for_vrc_or_md=False),allow_nan=False)
                    return
    atomic_json_write(out/'status.json',dict(completed=True,passed=False,state='NO_FEASIBLE_CANDIDATE',results=results,new_qm=0,released_for_vrc_or_md=False),allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case');p.add_argument('root',type=Path);p.add_argument('protocol',type=Path)
    a=p.parse_args();run(a.case,a.root.resolve(),a.protocol.resolve())
