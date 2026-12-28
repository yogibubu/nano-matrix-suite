"""One common physical radial/angular E/G fitting family for molecular capture.

The shape chart and symmetry come from frozen fragments. A fixed, shared
training-only search sets radial/angular resolution and regularization. The
physical pair/charge model and every excluded configuration stay explicit.
No electronic point is selected, requested, or evaluated by this program.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def radial_band(task):
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    out,radial=task;out=Path(out);request=json.loads((out/'request.json').read_text())
    data=np.load(out/'training.npz');q,dq,targets=data['q'],data['dq'],data['targets']
    na,nb=request['fragment_sizes'];dimension=q.shape[1];count=targets.shape[0];block=1+dq.shape[1]
    variants=request['physical_variants'];winners=[]
    for angular in request['angular_widths']:
        for ratio in request['partner_width_ratios']:
            lengths=np.r_[radial*request['radial_training_span'],np.full(na,angular),
                np.full(nb,angular*ratio),np.full(na*nb,angular)]
            for mixture in request['mixtures']:
                path=out/f'r{radial:g}_a{angular:g}_b{ratio:g}_m{mixture:g}.json'
                if path.exists():winners.append(json.loads(path.read_text())['best']);continue
                model=EnvelopedHermiteResidual(q,dq,np.zeros(count),lengths,mixture,
                    request['envelope_normalization'],reflection=(1.,)*dimension,
                    envelope_indices=(0,),envelope_feature_power=-4,
                    symmetry_permutations=tuple(tuple(p) for p in request['feature_permutations']))
                covariance=model.covariance(q,dq)
                scale=np.sqrt(np.maximum(np.diag(covariance),1.e-30))
                correlation=covariance/scale[:,None]/scale[None,:]
                history=[];best=None
                for noise in request['noises']:
                    try:
                        factor=cho_factor(correlation+noise**2*np.eye(count),lower=True)
                        alpha=cho_solve(factor,targets/scale[:,None])
                        precision=cho_solve(factor,np.eye(count))
                        errors=np.empty((len(q),block,len(variants)))
                        for i in range(len(q)):
                            s=slice(i*block,(i+1)*block)
                            errors[i]=np.linalg.solve(precision[s,s],alpha[s])*scale[s,None]
                    except np.linalg.LinAlgError:continue
                    if not np.isfinite(errors).all():continue
                    for j,variant in enumerate(variants):
                        error=errors[:,:,j]
                        row=dict(radial_width_fraction=radial,angular_width=angular,
                            partner_width_ratio=ratio,mixture=mixture,noise=noise,
                            physical_variant=variant,score=float(np.sqrt(np.mean(error**2))/1.e-4),
                            energy_rms_hartree=float(np.sqrt(np.mean(error[:,0]**2))),
                            projected_gradient_rms_au=float(np.sqrt(np.mean(error[:,1:]**2))))
                        history.append(row)
                        if best is None or row['score']<best['score']:
                            best=dict(row,coefficients=(alpha[:,j]/scale).tolist(),lengths=lengths.tolist())
                if best is None:raise ValueError('radial/angular covariance has no stable fit')
                atomic_json_write(path,dict(best=best,training_selection=history),allow_nan=False)
                winners.append(best);print(json.dumps({k:v for k,v in best.items() if k not in ('coefficients','lengths')}),flush=True)
    return min(winners,key=lambda r:r['score'])


def fit(case_path,root,*,radial_baseline=None,radial_width_fractions=None):
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pes import FragmentAngularGramChart,EnvelopedHermiteResidual
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    host_identity();case=json.loads(case_path.read_text())
    construction=json.loads((root/'construction.json').read_text())
    observation_path=root/'fit_root_followed/endpoints.npz';data=np.load(observation_path)
    xyz,frames=data['xyz'],data['frames'];held=data['held']
    train=np.setdiff1d(np.arange(len(xyz)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    groups=tuple(tuple(a-1 for a in g) for g in construction['fragment_atoms'])
    oracle=read_oracle_sonic_contract(root/'complex.xyzin')
    smith=read_gic_definition_from_xyzin(root/'complex.xyzin')
    _,_,_,pair_permutations=automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom),groups,oracle.primary_topology,
        construction['electronic_pivot_seeds'],[f['charge'] for f in case['fragments']])
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz)
    dq=np.einsum('nka,nap->nkp',frames,jac)
    variants=('compact','grouped','double-exponential') if radial_baseline is None else ('fixed_radial_baseline',)
    models={};means={};paths={}
    for v in variants:
        if radial_baseline is None:
            paths[v]=root/'fit_root_followed'/v/'physical_field.json'
            models[v]=MappedExpPEGaussianModel.from_dict(json.loads(paths[v].read_text()))
            e,g,_,_=models[v].evaluate_arrays(xyz)
            means[v]=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
        else:
            from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
            paths[v]=radial_baseline
            models[v]=ScanCompletedPairInteraction.from_dict(json.loads(radial_baseline.read_text()))
            means[v]=models[v].predict_jets(xyz,frames)
    targets=np.column_stack([(y-means[v])[train].ravel() for v in variants])
    envelope=(1+q[train,0]**-.5/9.)**-4
    out=root/'radial_angular';out.mkdir(exist_ok=True)
    radial_widths=([.12,.25,.5,1.] if radial_width_fractions is None else list(radial_width_fractions))
    if not radial_widths or len(set(radial_widths))!=len(radial_widths) or not np.isfinite(radial_widths).all() or min(radial_widths)<=0:
        raise ValueError('distinct finite positive radial resolutions required')
    request=dict(schema='matrix.vrc.common-radial-angular-fit.v1',
        observations_sha256=sha256_file(observation_path),
        physical_means_sha256={v:sha256_file(p) for v,p in paths.items()},
        training_ids=data['ids'][train].tolist(),control_ids=data['ids'][held].tolist(),
        fragment_sizes=list(map(len,groups)),physical_variants=list(variants),
        feature_permutations=chart.feature_permutations(pair_permutations),
        radial_training_span=float(np.ptp(q[train,0])),envelope_normalization=float(np.median(envelope)),
        radial_width_fractions=radial_widths,angular_widths=[.15,.3,.6,1.2],
        partner_width_ratios=[.5,1.,2.],mixtures=[0.,1.],noises=[1.e-5,1.e-4,1.e-3,1.e-2],
        common_functional_family=True,control_targets_used_for_selection=False,new_electronic_points=0)
    if radial_baseline is not None:
        request.update(protocol='matrix.vrc.authorized-radial-gram-comparison.v1',
            authorization='User explicitly approved FragmentAngularGramChart and its existing grid after fixed radial curves, 2026-12-11',
            fitter_sha256=sha256_file(__file__),
            chart_owner_sha256=sha256_file(__import__('matrix_kinetics.capture_pes',fromlist=['__file__']).__file__),
            physical_means_frozen=True,training_selection='native complete-configuration deletion RMS / 1e-4',
            normalized_covariance=True)
    request=json.loads(json.dumps(request))
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('frozen radial/angular model search changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    np.savez_compressed(out/'training.npz',q=q[train],dq=dq[train],targets=targets)
    tasks=[(str(out),w) for w in request['radial_width_fractions']]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        winners=list(pool.map(radial_band,tasks))
    selected=min(winners,key=lambda row:row['score'])
    residual=EnvelopedHermiteResidual(q[train],dq[train],np.array(selected['coefficients']),
        np.array(selected['lengths']),selected['mixture'],request['envelope_normalization'],
        reflection=(1.,)*q.shape[1],envelope_indices=(0,),envelope_feature_power=-4,
        symmetry_permutations=chart.feature_permutations(pair_permutations))
    field=PairResidualInteraction(models[selected['physical_variant']],chart,residual)
    atomic_json_write(out/'candidate_field.json',field.to_dict(),allow_nan=False)
    prediction=field.predict_jets(xyz,frames);error=prediction-y
    report=dict(schema='matrix.vrc.common-radial-angular-check.v1',
        selection={k:v for k,v in selected.items() if k not in ('coefficients','lengths')},
        potential_id=field.potential_id,model_sha256=sha256_file(out/'candidate_field.json'),
        request_sha256=sha256_file(out/'request.json'),training_count=len(train),excluded_count=len(held),
        training_max_energy_hartree=float(np.max(abs(error[train,0]))),
        training_max_projected_gradient_au=float(np.max(abs(error[train,1:]))),
        maximum_excluded_energy_error_hartree=float(np.max(abs(error[held,0]))),
        maximum_excluded_projected_gradient_error_au=float(np.max(abs(error[held,1:]))),
        electronic_fit_passed=bool(np.max(abs(error))<=1.e-4),energy_gate_hartree=1.e-4,
        projected_gradient_gate_au=1.e-4,common_functional_family=True,
        control_targets_used_for_selection=False,new_electronic_points=0,production_capture_authorized=False,
        controls=[dict(id=str(data['ids'][i]),radius_angstrom=float(data['radii'][i]),
            energy_error_hartree=float(error[i,0]),maximum_projected_gradient_error_au=float(np.max(abs(error[i,1:])))) for i in held])
    np.savez_compressed(out/'predictions.npz',prediction=prediction,target=y,errors=error,held=held)
    atomic_json_write(out/'validation.json',report,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='controls'}),flush=True)
    return field


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--radial-baseline',type=Path)
    args=parser.parse_args();fit(args.case.resolve(),args.root.resolve(),
        radial_baseline=args.radial_baseline.resolve() if args.radial_baseline else None)
