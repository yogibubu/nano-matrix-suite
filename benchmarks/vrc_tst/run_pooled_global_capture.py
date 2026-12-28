"""All-point global fit with exact configuration and whole-ray exclusion.

Original role arrays are retained in the source archive, not used as fit
exclusions. All coefficients are refitted for each deletion. No QM acquisition.
"""
import argparse,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,root,protocol,finalize_only=False):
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
        authorization='User explicitly approved global residual implementation and execution',
        candidates=24,construction=len(train),excluded=0,legacy_excluded=len(held),new_qm=0,
        roles_version='all-points-exclusion.v1',user_authorized_pooling=True,external_validation=False,
        radial_maximum_angstrom=rmax,transition_angstrom=transition,permutations=perms)
    if finalize_only:
        previous_request=json.loads((out/'request.json').read_text())
        completed=json.loads((out/'candidates.json').read_text())
        if len(completed)!=24 or len({r['id'] for r in completed})!=24:
            raise ValueError('finalization requires all 24 completed candidates')
        expected={f'b{b:g}_r{lr:g}_a{la:g}_l{ridge:g}' for b in (2.,3.,4.) for lr in (.5,1.5)
                  for la in (.35,.7) for ridge in (1e-8,1e-5)}
        if {r['id'] for r in completed}!=expected:raise ValueError('candidate grid changed')
        for row in completed:
            if not (out/(row['id']+'.json')).exists() or not (out/(row['id']+'.npz')).exists():
                raise ValueError('missing coefficient checkpoint; finalization cannot fit')
            reports=json.loads((out/(row['id']+'.deletions.json')).read_text())
            if len(reports)!=len(cv_groups):raise ValueError('incomplete exclusions')
        export_driver=request['driver_sha256']
        request['driver_sha256']=previous_request['driver_sha256']
        atomic_json_write(out/'finalization_request.json',dict(driver_sha256=export_driver,
            original_driver_sha256=request['driver_sha256'],coefficient_solves_authorized=False,
            change='Convert fragment indices to Python int for JSON export; reuse all completed candidates'),allow_nan=False)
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
    cache=out/'kernel_cache';cache.mkdir(exist_ok=True);rows=[];solutions={};m=target.shape[1]
    for lr in (.5,1.5):
        for la in (.35,.7):
            lengths=np.r_[lr,np.full(q.shape[1]-1,np.sqrt(3)*la)]
            kp=cache/f'kernel_r{lr}_a{la}.npy'
            if not kp.exists():np.save(kp,residual_covariance(jets,jets,length=lengths,permutations=perms))
            full=np.load(kp,mmap_mode='r')
            for ridge in (1e-8,1e-5):
                factors={}
                def factor_for(fold):
                    if fold in factors:return factors[fold]
                    ix=np.arange(len(train)) if fold<0 else np.setdiff1d(np.arange(len(train)),cv_groups[fold])
                    flat=(ix[:,None]*m+np.arange(m)).ravel();subset=jets.subset(ix)
                    factorfile=cache/f'factor_r{lr}_a{la}_l{ridge}_f{fold}.npy'
                    kernel=np.array(full[np.ix_(flat,flat)])
                    factor=GlobalKernelFactor(subset,lengths=lengths,permutations=perms,ridge=ridge,kernel=kernel,
                        saved_factor=np.load(factorfile) if fold<0 and factorfile.exists() else None)
                    if fold<0 and not factorfile.exists():np.save(factorfile,np.tril(factor.factor[0]))
                    factors[fold]=(factor,ix,flat);return factors[fold]
                for b in (2.,3.,4.):
                    name=f'b{b:g}_r{lr:g}_a{la:g}_l{ridge:g}';rp=out/(name+'.json');sp=out/(name+'.npz')
                    if rp.exists():
                        row=json.loads(rp.read_text());rows.append(row);continue
                    start=time.monotonic();row=dict(id=name,b=b,lr=lr,la=la,ridge=ridge,score=None,eligible=False)
                    try:
                        factor,ix,flat=factor_for(-1)
                        p,co,report=factor.fit(design[b],target,source_roles=['qm_training']*len(train))
                        row['fit']=report;np.savez_compressed(sp,physical=p,coefficients=co)
                        if report['numerically_converged']:
                            deletion_reports=[];scores=[];loo=np.empty_like(target);loo_valid=True;lgo_valid=True
                            checkpoint=out/(name+'.deletions.json')
                            previous=json.loads(checkpoint.read_text()) if checkpoint.exists() else []
                            for k,group in enumerate(cv_groups):
                                if k<len(previous):
                                    result=previous[k]
                                else:
                                    ff,ii,fi=factor_for(k);test=np.array(group);ft=(test[:,None]*m+np.arange(m)).ravel()
                                    pp,cc,rr=ff.fit(design[b][ii],target[ii],source_roles=['qm_training']*len(ii))
                                    if not rr['numerically_converged']:raise RuntimeError('deletion solve failed')
                                    predicted=design[b][test]@pp+(np.array(full[np.ix_(ft,fi)])@cc).reshape(len(test),m)
                                    error=(predicted-target[test])/1e-4
                                    result=dict(group=k,kind=deletion_kind[k],indices=list(group),normalized_errors=error.tolist(),
                                        physical_coefficients=pp.tolist(),numerically_converged=True,
                                        energy_max=float(abs(error[:,0]).max()*1e-4),gradient_max=float(abs(error[:,1:]).max()*1e-4))
                                deletion_reports.append(result)
                                error=np.array(result['normalized_errors']);v=float(np.sqrt(np.mean(error**2)))
                                scores.append(v*v/2 if v<=1 else v-.5)
                                passed=bool(abs(error).max()<=1.)
                                if deletion_kind[k]=='configuration_orbit':
                                    loo[np.array(group)]=error;loo_valid&=passed
                                else:lgo_valid&=passed
                                if (k+1)%25==0 or k+1==len(cv_groups):
                                    atomic_json_write(checkpoint,deletion_reports,allow_nan=False)
                                    print(json.dumps(dict(candidate=name,deletions_completed=k+1,deletions_total=len(cv_groups))),flush=True)
                            atomic_json_write(checkpoint,deletion_reports,allow_nan=False)
                            row.update(score=float(np.mean(scores)),eligible=True,loo_pass=bool(loo_valid),lgo_pass=bool(lgo_valid),
                                loo_energy_max=float(abs(loo[:,0]).max()*1e-4),loo_gradient_max=float(abs(loo[:,1:]).max()*1e-4),
                                lgo_energy_max=max([r['energy_max'] for r in deletion_reports if r['kind']=='whole_radial_ray'],default=0.),
                                lgo_gradient_max=max([r['gradient_max'] for r in deletion_reports if r['kind']=='whole_radial_ray'],default=0.))
                    except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:row['failure']=str(e)
                    row['seconds']=time.monotonic()-start
                    atomic_json_write(rp,row,allow_nan=False);rows.append(row)
                    print(json.dumps({k:row.get(k) for k in ('id','eligible','score','seconds','failure')}),flush=True)
    atomic_json_write(out/'candidates.json',rows,allow_nan=False)
    from functools import cmp_to_key
    def compare(a,b):
        tolerance=1e-12*max(1.,abs(a['score']),abs(b['score']))
        if abs(a['score']-b['score'])>tolerance:return -1 if a['score']<b['score'] else 1
        ka=(-a['ridge'],-a['lr'],-a['la'],a['b']);kb=(-b['ridge'],-b['lr'],-b['la'],b['b'])
        return (ka>kb)-(ka<kb)
    eligible=sorted([r for r in rows if r['eligible']],key=cmp_to_key(compare))
    if not eligible:
        atomic_json_write(out/'status.json',dict(completed=True,passed=False,state='NO_TRAIN_ADMISSIBLE',candidates=len(rows),new_qm=0,controls_evaluated=False),allow_nan=False);return
    def field_for(row):
        solution=np.load(out/(row['id']+'.npz'));_,physical=make_physical(row['b'],solution['physical'])
        residual=GlobalRadialAngularResidual(jets,solution['coefficients'],np.r_[row['lr'],np.full(q.shape[1]-1,np.sqrt(3)*row['la'])],
            tuple(perms),float(extent),stop,rmax,transition)
        return ScanCompletedPairInteraction(PairResidualInteraction(physical,chart,residual),())
    shape_rows=[];chosen=None;field=None
    for row in eligible[:1]:
        field=field_for(row);audit=[];passed=True
        for ray,patch in enumerate(patches):
            nodes=np.array(patch.electronic.record['radii']);r=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
            xx,ff=ray_geometry(patch,{'xyz':xyz},r);d=field.predict_jets(xx,ff)[:,1]
            oldd=reference.predict_jets(xx,ff)[:,1] if case=='ch3oh_oh' else None
            cap=int(np.count_nonzero(oldd[:-1]*oldd[1:]<0)) if oldd is not None else c['maximum_radial_sign_changes'][ray]
            crossings=np.flatnonzero(d[:-1]*d[1:]<0);roots=[]
            for j in crossings:
                def fun(radius):
                    x,f=ray_geometry(patch,{'xyz':xyz},[radius]);return float(field.predict_jets(x,f)[0,1])
                roots.append(float(brentq(fun,r[j],r[j+1],xtol=1e-11)))
            prior_r=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],257)])
            x,f=ray_geometry(patch,{'xyz':xyz},prior_r);sign,margin=radial_signs(patch,prior_r)
            slack=sign*field.predict_jets(x,f)[:,1]-margin
            mid=np.unique(np.r_[prior_r,(prior_r[1:]+prior_r[:-1])/2])
            x,f=ray_geometry(patch,{'xyz':xyz},mid);ss,mm=radial_signs(patch,mid)
            refined=ss*field.predict_jets(x,f)[:,1]-mm;minimum=float(min(slack.min(),refined.min()))
            def slack_at(radius):
                x,f=ray_geometry(patch,{'xyz':xyz},[radius]);ss,mm=radial_signs(patch,np.array([radius]))
                return float(ss[0]*field.predict_jets(x,f)[0,1]-mm[0])
            for k in range(1,len(mid)-1):
                if refined[k]<=refined[k-1] and refined[k]<=refined[k+1]:
                    result=minimize_scalar(slack_at,bounds=(mid[k-1],mid[k+1]),method='bounded',options={'xatol':1e-10})
                    minimum=min(minimum,float(result.fun))
            unresolved=False
            for k in range(1,len(r)-1):
                if abs(d[k])<=abs(d[k-1]) and abs(d[k])<=abs(d[k+1]) and d[k-1]*d[k+1]>0:
                    def abs_derivative(radius):
                        x,f=ray_geometry(patch,{'xyz':xyz},[radius]);return abs(float(field.predict_jets(x,f)[0,1]))
                    result=minimize_scalar(abs_derivative,bounds=(r[k-1],r[k+1]),method='bounded',options={'xatol':1e-10})
                    if result.fun<=1e-12:unresolved=True
            ok=len(roots)<=cap and minimum>=-1e-12 and not unresolved
            slack=np.array([minimum])
            passed&=ok;audit.append(dict(ray=ray,roots=roots,maximum_roots=cap,minimum_slack=float(slack.min()),passed=bool(ok)))
        shape_rows.append(dict(candidate=row['id'],passed=bool(passed),rays=audit))
        atomic_json_write(out/'shape_selection.json',shape_rows,allow_nan=False)
        if passed:chosen=row;break
    shape_passed=chosen is not None
    chosen=eligible[0];field=field_for(chosen)
    atomic_json_write(out/'model.json',field.to_dict(),allow_nan=False)
    atomic_json_write(out/'selection.json',chosen,allow_nan=False)
    # All-point fitted values and exclusion errors are separate evidence.
    predicted=field.predict_jets(xyz,frames);actual_error=abs(predicted-observations)
    passed=bool(chosen['fit']['training_pass'] and chosen['loo_pass'] and chosen['lgo_pass'] and shape_passed)
    status=dict(completed=True,passed=passed,state='CROSSVALIDATED_SAMPLED_PASS' if passed else 'EXCLUSION_ACCURACY_FAIL',
        selected_for_diagnostic=chosen['id'],all_point_energy_max=float(actual_error[:,0].max()),
        all_point_gradient_max=float(actual_error[:,1:].max()),loo_energy_max=chosen['loo_energy_max'],
        loo_gradient_max=chosen['loo_gradient_max'],lgo_energy_max=chosen['lgo_energy_max'],lgo_gradient_max=chosen['lgo_gradient_max'],
        shape_passed=shape_passed,external_validation=False,all_point_count=len(train),legacy_roles_preserved=True,
        new_qm=0,released_for_vrc_or_md=False)
    atomic_json_write(out/'status.json',status,allow_nan=False)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case');p.add_argument('root',type=Path);p.add_argument('protocol',type=Path)
    p.add_argument('--finalize-only',action='store_true',help='Require all saved candidate solves; only export and audit')
    a=p.parse_args();run(a.case,a.root.resolve(),a.protocol.resolve(),a.finalize_only)
