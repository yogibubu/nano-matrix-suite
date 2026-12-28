"""Nine-mode ZPE/property response and native-path domain checks; no QM."""
from itertools import product
import json
import os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,CM,save
from refine_three_hydrogen_surface import energy
from matrix_dvr.analytic_bath import AnalyticHarmonicBath,polynomial_basis,fit_weighted_feature_subspace
from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy,transverse_zero_point_energy_grid
from matrix_dvr.coordinate_domains import TriangularGaussianDomain
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_smith.response_path import AdiabaticResponseChart
from matrix_dvr.hermite_kernel import fit_hermite_kernel_residual


def powers(degree,parity,minimum=0):
    return [p for p in product(range(degree+1),repeat=3) if minimum<=sum(p)<=degree and sum(p)%2==parity]


def fit_scalar_fields(q,values,train,weight,scale,degrees,parity,minimum):
    candidates=[]
    for degree in degrees:
        p=powers(degree,parity,minimum);A=polynomial_basis(q,p,scale)
        c,_,rank,_=np.linalg.lstsq(A[train]*weight[train,None],values[train]*weight[train,None],rcond=1e-12)
        if rank!=len(p):continue
        errors=A@c-values
        candidates.append(dict(degree=degree,powers=p,coefficients=c.T.tolist(),
            validation_max=float(np.max(abs(errors[~train]))),training_RMS=float(np.sqrt(np.mean(errors[train]**2)))))
    if not candidates:raise ValueError('No identifiable scalar bath field')
    best=min(candidates,key=lambda m:m['validation_max'])
    return dict(best,scale=scale.tolist(),candidates=candidates)


def fit_ZPE(q,values,train,weight,scale,energy_source):
    baseline=dict(degree=0,powers=[],coefficients=[[]],scale=scale.tolist(),
        baseline_kind='positive_analytic_bath_Hessian_and_exact_native_zero_J_metric')
    residual=values
    groups={}
    for i,point in enumerate(q[train]):
        key=min(tuple(np.round(point,8)),tuple(np.round(-point,8)))
        groups.setdefault(key,[]).append(i)
    folds=[[] for _ in range(5)]
    train_indices=np.flatnonzero(train)
    for k,ids in enumerate(groups.values()):folds[k%5].extend(train_indices[ids].tolist())
    polynomial_candidates=[];polynomial_models=[]
    for degree in (2,4,6,8):
        p=powers(degree,0,2);P=polynomial_basis(q,p,scale)
        for envelope in (.5,1.,2.):
            A=P*np.exp(-envelope*np.sum((q/scale)**2,axis=1))[:,None]
            coef,subspace=fit_weighted_feature_subspace(A[train],values[train,None],weight[train])
            error=(A@coef)[:,0]-values;cv=np.zeros(len(q))
            for ids in folds:
                keep=train.copy();keep[ids]=False
                c,_=fit_weighted_feature_subspace(A[keep],values[keep,None],weight[keep])
                cv[ids]=(A[ids]@c)[:,0]-values[ids]
            row=dict(degree=degree,envelope=envelope,active_feature_count=subspace['rank'],raw_feature_count=len(p),
                conditional_group_CV_low_energy_RMS_cm=float(np.sqrt(np.mean(cv[train&(energy_source<2000)]**2))),
                validation_max=float(np.max(abs(error[~train]))),training_RMS=float(np.sqrt(np.mean(error[train]**2))))
            polynomial_candidates.append(row)
            polynomial_models.append(dict(powers=p,coefficients=coef.T.tolist(),
                identified_feature_basis=subspace['identified_feature_basis'].tolist(),
                coefficient_policy=subspace['coefficient_policy']))
    valid=[i for i,r in enumerate(polynomial_candidates) if r['validation_max']<=2]
    if valid:
        selected=min(valid,key=lambda i:polynomial_candidates[i]['conditional_group_CV_low_energy_RMS_cm'])
        return dict(baseline,**polynomial_models[selected],**polynomial_candidates[selected],
            residual_family='bounded_Gaussian_polynomial_identified_subspace',
            polynomial_candidates=polynomial_candidates,
            CV_scope='Conditional five-fold grouped CV; physical analytic-Hessian/metric baseline fixed; five reserved points excluded from coefficient fits')
    candidates=[];kernels=[]
    for length_factor in product((.3,.6,.9,1.2),repeat=3):
        for ridge in (1e-9,1e-7,1e-5):
            kernel,audit=fit_hermite_kernel_residual(q[train],[(0,0,0)],residual[None,train],
                lengthscales=scale*np.array(length_factor),ridge=ridge,groups=list(groups.values()),
                inversion_even=True,zero_jet_orders=[(0,0,0)])
            error=kernel.evaluate(q)-residual
            cv=audit['leave_group_out_errors'][0]
            row=dict(length_factor=length_factor,ridge=ridge,
                conditional_group_CV_low_energy_RMS_cm=float(np.sqrt(np.mean(cv[energy_source[train]<2000]**2))),
                validation_max=float(np.max(abs(error[~train]))),training_RMS=float(np.sqrt(np.mean(error[train]**2))))
            candidates.append(row);kernels.append(kernel)
    valid=[i for i,r in enumerate(candidates) if r['validation_max']<=2]
    selected=min(valid,key=lambda i:candidates[i]['conditional_group_CV_low_energy_RMS_cm']) if valid else min(range(len(candidates)),key=lambda i:candidates[i]['conditional_group_CV_low_energy_RMS_cm'])
    return dict(baseline,kernel_residual=kernels[selected].to_dict(),**candidates[selected],
        polynomial_candidates=polynomial_candidates,kernel_candidates=candidates,CV_scope='Conditional grouped CV with the training-only analytic Hessian/metric baseline fixed; five reserved points excluded from both coefficient fits')


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical preparation only')
    out=BASE/'adiabatic_3D';data=json.loads((out/'bath_model.json').read_text())
    if not data['qualified']:raise ValueError('Bath response did not qualify')
    model=AnalyticHarmonicBath.from_dict(data['model'])
    z=np.load(BASE/'native_modal_source_3D.npz');q=z['q'];zero=np.argmin(np.linalg.norm(q,axis=1));train=~z['validation']
    cfg=np.load(ROOT/'DVR_NH2/chart.npz');definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,cfg['reference_A'],cfg['masses_amu'],tolerance=1e-12,max_iterations=80)
    path=AdiabaticResponseChart(chart,definition,cfg['sonic_displacement_per_q'],data['active_modes'],data['bath_modes'],model)
    bath=data['bath_modes'];jets=[path.cartesian_jet(point,include_transverse=True) for point in q]
    energy_source=(z['energy_hartree']-z['energy_hartree'][zero])*CM
    weight=1/np.sqrt(1+(energy_source/1500)**4);scale=np.max(abs(q),axis=0)
    zpe={}
    geometries=np.array([j['coordinates_angstrom'] for j in jets])
    transverse=np.array([j['tangents'][:,:,3:].reshape(18,9) for j in jets])
    model_hessian=model.evaluate(q)['hessian']/CM
    batch_identity_error=0.
    for label in ('parent','13C','15N','D_syn','D_anti'):
        masses=np.load(ROOT/f'isotope_fields/transformed/{label}.npz')['masses_amu'];rows=[]
        for i,jet in enumerate(jets):
            result=transverse_zero_point_energy(jet['coordinates_angstrom'],masses,
                jet['tangents'][:,:,3:].reshape(18,9),z['hessian_hartree_per_q2'][i][np.ix_(bath,bath)])
            rows.append(result.zero_point_cm)
        direct=transverse_zero_point_energy_grid(geometries,masses,transverse,model_hessian).zero_point_cm
        actual=transverse_zero_point_energy_grid(geometries,masses,transverse,z['hessian_hartree_per_q2'][:,bath][:,:,bath]).zero_point_cm
        batch_identity_error=max(batch_identity_error,float(np.max(abs(actual-rows))))
        values=np.array(rows)-direct
        values-=values[zero]
        fitted=fit_ZPE(q,values,train,weight,scale,energy_source)
        fitted.update(reference_ZPE_cm=float(rows[zero]),baseline_reference_ZPE_cm=float(direct[zero]),qualified=bool(fitted['validation_max']<=2),
            source_baseline_ZPE_cm=direct.tolist(),
            source_ZPE_cm=rows,source_points=95,training_points=90,validation_points=5,
            counterterm='Bare BO harmonic Hessian with the same relaxed physical path; ZPE is a higher-hbar potential contribution',
            scope='Quadratic nine-mode transverse bath; Hessians from original electronic knots, metric on analytic mean-response path')
        save(out/f'ZPE_{label}.json',fitted);zpe[label]={k:fitted[k] for k in ('degree','validation_max','training_RMS','qualified')}
    dipole=json.loads((BASE/'analytic_fit_lowenergy/dipole_model.json').read_text());frame=np.array(dipole['frame_columns_in_chart'])
    derivative=np.einsum('ab,nbj->naj',frame.T,z['dipole_gradient_au_per_q'][:,:,bath]);fields=[]
    for component in range(3):
        fields.append(fit_scalar_fields(q,derivative[:,component,:],train,weight,scale,
            (2,4,6) if component<2 else (1,3,5),0 if component<2 else 1,0))
    save(out/'dipole_bath_response.json',dict(frame_columns_in_chart=frame.tolist(),fields=fields,
        property_model='mu(q,b(q)) approximated by mu_frozen(q)+mu_b(q).b(q); all archived Cartesian dipole derivatives retained',
        complete_IR_spectrum=False))
    potential=json.loads((BASE/'analytic_fit_lowenergy/selected_potential.json').read_text());checks=[]
    for tag in ('Sbig','Ssmall'):
        domain=TriangularGaussianDomain.from_dict(json.loads((BASE/f'mapped_NH2/{tag}_k3/request_provenance.json').read_text())['domain'])
        t=np.stack(np.meshgrid(*[np.linspace(-1,1,31)]*3,indexing='ij'),axis=-1).reshape(-1,3);nodes,_=domain.evaluate(t)
        response=model.evaluate(nodes);v=energy(potential,nodes)+response['energy_lowering']
        small=np.stack(np.meshgrid(*[np.linspace(-1,1,9)]*3,indexing='ij'),axis=-1).reshape(-1,3);points,_=domain.evaluate(small)
        failures=[]
        for point in points:
            try:path.cartesian_jet(point)
            except ValueError as error:
                failures.append(dict(q=point.tolist(),error=str(error)));break
        checks.append(dict(tag=tag,closed_chart_points=len(points),chart_passed=not failures,failures=failures,
            minimum_relaxed_BO_cm=float(v.min()),minimum_relaxed_BO_q=nodes[v.argmin()].tolist(),
            maximum_mean_response_q=float(np.max(abs(response['response'])))))
    second_error=0.
    for point in (np.array([.2,-.3,.1]),np.array([-.4,.2,.3])):
        result=model.evaluate(point,second=True)
        for j in range(3):
            delta=1e-5*np.eye(3)[j]
            numerical=(model.evaluate(point+delta)['response_first']-model.evaluate(point-delta)['response_first'])/2e-5
            second_error=max(second_error,float(np.max(abs(numerical-result['response_second'][:,:,j]))))
    report=dict(ZPE=zpe,domain_checks=checks,response_second_jet_max_error=second_error,batch_ZPE_identity_max_cm=batch_identity_error,
        ready=bool(second_error<1e-7 and batch_identity_error<1e-7 and all(r['qualified'] for r in zpe.values()) and all(c['chart_passed'] and c['minimum_relaxed_BO_cm']>=-1e-3 for c in checks)),
        new_QM_jobs=0,selection_uses_MW_data=False)
    save(out/'preparation.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
