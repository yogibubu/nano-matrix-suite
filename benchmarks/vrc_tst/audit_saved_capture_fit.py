"""Reconstruct and audit one saved reduced capture field using native owners.

All system information is supplied by source/configuration artifacts. There
are no fitted corrections, parameter clipping, QM calls or solver fallback.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from two_molecular_reactions import host_identity


def run(args):
    host=host_identity()
    from scipy.optimize import brentq,minimize_scalar
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_local_radial import SignedLocalRadialCorrection
    from matrix_kinetics.capture_reduced_global import ReducedGlobalBasis
    from matrix_kinetics.capture_global_radial import GlobalRadialAngularResidual,radial_angular_jets,short_range_jets
    from matrix_kinetics.capture_pes import FragmentAngularGramChart,BOHR_ANGSTROM
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from refit_capture_shepard import ray_geometry,radial_signs
    policy=json.loads(args.acceptance.read_text());unit=float(policy['observation_normalization_unit'])
    energy_gate=float(policy['energy_max_error_hartree']);gradient_gate=float(policy['projected_gradient_max_error_hartree_per_bohr'])
    shape_gate=float(policy['radial_derivative_slack_hartree_per_angstrom'])
    cfg=next(c for c in json.loads(args.configuration.read_text())['cases'] if c['id']==args.case)
    source=Path(cfg['source'])
    if sha256_file(source)!=cfg['source_sha256']:raise ValueError('QM fingerprint changed')
    context=json.loads(args.context.read_text());row=json.loads(args.candidate_report.read_text())
    if context['source_sha256']!=sha256_file(source):raise ValueError('matrix source mismatch')
    if context['physical_checkpoint_sha256']!=sha256_file(args.physical_checkpoint):raise ValueError('physical template changed')
    problem=np.load(args.run/'problem.npz');x=np.load(args.run/'solution.npz')['x']
    roles=json.loads((args.run/'rank_reduction.json').read_text());p=int(roles['physical_terms'])
    scales=np.array(row['fit']['coefficient_scales']);k=np.load(args.kernel,mmap_mode='r');k=.5*(k+k.T)
    a=(problem['data_matrix'][:,:p]*scales/1e4).reshape(-1,1+cfg['projected_derivatives'],p)
    factor=SimpleNamespace(kernel=k,weights=np.full(len(k),1e4),scale=row['fit']['covariance_scale'],ridge=row['ridge'])
    basis=ReducedGlobalBasis.from_factor(factor,a)
    if basis.report['retained_kernel_terms']!=roles['retained_kernel_terms']:raise ValueError('spectral rank changed')
    if np.max(abs(basis.data_matrix-problem['data_matrix']))>1e-8:raise ValueError('reconstructed basis differs from saved matrix')
    basis.physical_scales=scales
    amplitudes,coefficients=basis.coefficients(x)
    component_error=(problem['data_matrix']@x-problem['target']).reshape(-1,1+cfg['projected_derivatives'])*unit
    provenance=dict(host=host,case=args.case,source_sha256=sha256_file(source),
        solution_sha256=sha256_file(args.run/'solution.npz'),problem_sha256=sha256_file(args.run/'problem.npz'),
        kernel_sha256=sha256_file(args.kernel),driver_sha256=sha256_file(__file__),new_qm=0,
        no_coefficient_fit=True,acceptance_sha256=sha256_file(args.acceptance),acceptance=policy,negative_amplitudes=int((amplitudes<0).sum()),minimum_amplitude=float(amplitudes.min()),
        matrix_normalized_error=float(abs(problem['data_matrix']@x-problem['target']).max()),
        matrix_energy_error_hartree=float(abs(component_error[:,0]).max()),
        matrix_gradient_error_hartree_per_bohr=float(abs(component_error[:,1:]).max()),
        matrix_error_over_gate=float(max(abs(component_error[:,0]).max()/energy_gate,abs(component_error[:,1:]).max()/gradient_gate)))
    if (amplitudes<0).any():
        atomic_json_write(args.run/'field_audit.json',dict(**provenance,completed=True,passed=False,
            state='NEGATIVE_PHYSICAL_AMPLITUDE',native_field_constructed=False,released_for_vrc_or_md=False),allow_nan=False)
        return
    record=json.loads(args.physical_checkpoint.read_text())['parent']['pair']
    projected=record.get('schema')!='matrix.engines.mapped_exppe_gaussian.v1'
    old=SignedLocalRadialCorrection.from_dict(record) if projected else None
    mapped=old.common if projected else MappedExpPEGaussianModel.from_dict(record)
    r=mapped.model.to_dict();terms=amplitudes.reshape(-1,4)
    for i,key in enumerate(('epsilon_hartree','attraction4_hartree','attraction6_hartree','attraction8_hartree')):r[key]=terms[:,i].tolist()
    r['alpha']=(row['b']*np.array(r['r_min_angstrom'])).tolist()
    physical=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(r))
    if projected:physical=SignedLocalRadialCorrection(physical,old.basis,np.zeros_like(old.coefficients))
    data=np.load(source,allow_pickle=False)
    xyz=data['xyz_angstrom'] if 'xyz_angstrom' in data else data['xyz'];frames=data['frames']
    observations=data['observations'] if 'observations' in data else np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    fg=mapped.model.fragment_ids[:len(mapped.atoms)];groups=tuple(tuple(map(int,np.flatnonzero(fg==i))) for i in (0,1))
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    extent=sum(np.mean(np.sum((xyz[0,list(g)]-xyz[0,list(g)].mean(0))**2,axis=1)) for g in groups)
    stop=1+sum(map(len,groups));z,dz=radial_angular_jets(q,dq,extent,stop)
    jets=short_range_jets(z,dz,context['radial_maximum_angstrom'],context['transition_angstrom'])
    lengths=np.r_[row['lr'],np.full(q.shape[1]-1,np.sqrt(3)*row['la'])]
    residual=GlobalRadialAngularResidual(jets,coefficients,lengths,tuple(map(tuple,context['permutations'])),extent,
        stop,context['radial_maximum_angstrom'],context['transition_angstrom'])
    field=ScanCompletedPairInteraction(PairResidualInteraction(physical,chart,residual),())
    atomic_json_write(args.run/'diagnostic_model.json',field.to_dict(),allow_nan=False)
    field=ScanCompletedPairInteraction.from_dict(json.loads((args.run/'diagnostic_model.json').read_text()))
    prediction=field.predict_jets(xyz,frames);error=prediction-observations
    matrix_error=(problem['data_matrix']@x-problem['target']).reshape(error.shape)*unit
    report=dict(**provenance,completed=True,passed=False,native_field_constructed=True,
        model_sha256=sha256_file(args.run/'diagnostic_model.json'),all_point_energy_max=float(abs(error[:,0]).max()),
        all_point_gradient_max=float(abs(error[:,1:]).max()),matrix_vs_serialized_error=float(abs(error-matrix_error).max()),
        all_point_accuracy_pass=bool(abs(error[:,0]).max()<=energy_gate and abs(error[:,1:]).max()<=gradient_gate),external_validation=False,released_for_vrc_or_md=False)
    atomic_json_write(args.run/'field_audit.json',report,allow_nan=False)
    np.savez_compressed(args.run/'diagnostic_predictions.npz',prediction=prediction,error=error)
    print(json.dumps(dict(stage='serialized field audit',**report)),flush=True)
    reference=ScanCompletedPairInteraction.from_dict(json.loads(args.reference.read_text()));rays=[];seen=set()
    for patch in reference.patches:
        members=tuple(patch.training_indices)
        if members in seen:continue
        seen.add(members);nodes=np.array(patch.electronic.record['radii'])
        radii=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
        xx,ff=ray_geometry(patch,{'xyz':xyz},radii);grad=field.predict_jets(xx,ff)[:,1]
        refgrad=reference.predict_jets(xx,ff)[:,1]
        cap=int(cfg['maximum_radial_sign_changes'][len(rays)]) if 'maximum_radial_sign_changes' in cfg else int(np.count_nonzero(refgrad[:-1]*refgrad[1:]<0))
        roots=[]
        def slope(radius):
            v,f=ray_geometry(patch,{'xyz':xyz},[radius]);return float(field.predict_jets(v,f)[0,1])
        for j in np.flatnonzero(grad[:-1]*grad[1:]<0):roots.append(float(brentq(slope,radii[j],radii[j+1],xtol=1e-11)))
        prior=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],257)])
        mid=np.unique(np.r_[prior,(prior[1:]+prior[:-1])/2]);xx,ff=ray_geometry(patch,{'xyz':xyz},mid)
        sign,margin=radial_signs(patch,mid);slack=sign*field.predict_jets(xx,ff)[:,1]-margin;minimum=float(slack.min())
        def slack_at(radius):
            sign,margin=radial_signs(patch,np.array([radius]));return float(sign[0]*slope(radius)-margin[0])
        for j in range(1,len(mid)-1):
            if slack[j]<=slack[j-1] and slack[j]<=slack[j+1]:
                opt=minimize_scalar(slack_at,bounds=(mid[j-1],mid[j+1]),method='bounded',options={'xatol':1e-10})
                minimum=min(minimum,float(opt.fun))
        unresolved=False
        for j in range(1,len(radii)-1):
            if abs(grad[j])<=abs(grad[j-1]) and abs(grad[j])<=abs(grad[j+1]) and grad[j-1]*grad[j+1]>0:
                opt=minimize_scalar(lambda v:abs(slope(v)),bounds=(radii[j-1],radii[j+1]),method='bounded',options={'xatol':1e-10})
                if opt.fun<=1e-12:unresolved=True
        rays.append(dict(ray=len(rays),roots=roots,maximum_roots=cap,minimum_slack=minimum,
            tangent_root_unresolved=unresolved,passed=bool(len(roots)<=cap and minimum>=-shape_gate and not unresolved)))
        print(json.dumps(dict(stage='radial shape audit',**rays[-1])),flush=True)
    report.update(radial_shape_pass=all(v['passed'] for v in rays),radial_rays=rays)
    # Same immutable finite-difference and covariance checks on original control geometries.
    query=xyz[data['held']];analytic=np.array([field.cartesian_energy_gradient(v)[1] for v in query]);finite=[]
    for h in (2e-5,1e-5):
        g=np.empty_like(analytic)
        for i in range(query.shape[1]*3):
            shift=np.zeros_like(query);shift.reshape(len(query),-1)[:,i]=h*BOHR_ANGSTROM
            g.reshape(len(query),-1)[:,i]=(field(query+shift)-field(query-shift))/(2*h)
        finite.append(g)
    axis=np.array([1.,2.,3.]);axis/=np.linalg.norm(axis);angle=.37
    k=np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    rotation=np.eye(3)+np.sin(angle)*k+(1-np.cos(angle))*(k@k)
    rotated=query@rotation.T+np.array([2.,-1.,.3])
    rg=np.array([field.cartesian_energy_gradient(v)[1] for v in rotated]);pg=np.array([field.cartesian_energy_gradient(v)[1] for v in -query])
    checks=dict(cartesian_fd_max=float(abs(finite[-1]-analytic).max()),cartesian_fd_refinement=float(abs(finite[-1]-finite[0]).max()),
        translation_force_max=float(abs(analytic.sum(1)).max()),torque_max=float(abs(np.cross(query,analytic).sum(1)).max()),
        rotation_energy_max=float(abs(field(rotated)-field(query)).max()),rotation_gradient_max=float(abs(rg-analytic@rotation.T).max()),
        parity_energy_max=float(abs(field(-query)-field(query)).max()),parity_gradient_max=float(abs(pg+analytic).max()))
    report.update(force_checks=checks,force_checks_pass=all(v<1e-7 for v in checks.values()),
        force_check_configuration_count=len(query),exclusion_validation_completed=False)
    atomic_json_write(args.run/'field_audit.json',report,allow_nan=False)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',required=True)
    for name in ('run','configuration','context','candidate-report','kernel','physical-checkpoint','reference','acceptance'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
