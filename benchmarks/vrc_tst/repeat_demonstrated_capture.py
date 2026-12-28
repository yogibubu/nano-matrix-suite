"""Molecular input adapter for the verified CH3OH/OH fitting procedure.

Retains its two 500-evaluation physical starts, fitted charge-site offsets,
raw-distance covariance, absolute ridge, finite grids and block-Huber score.
No alternative model family or control-based parameter selection is used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def fit(case_path,root,reference_proof,*,pivot_centers=False,radial_form='exppe',radial_baseline=None):
    host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.virtual_sites import mapped_site_jacobian
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_fit import PairFitParameterization,fit_pair_observations
    from matrix_kinetics.capture_pes import PairDistanceChart,EnvelopedHermiteResidual,FragmentBodyChart
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    proof=json.loads(reference_proof.read_text())
    if not proof['passed'] or proof['potential_id']!='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6':
        raise ValueError('the successful reference must be reproduced before molecular transfer')
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    x,frames,held=data['xyz'],data['frames'],data['held'];train=np.setdiff1d(np.arange(len(x)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    if y.shape[1]!=6:raise ValueError('this verified profile requires the demonstrated five-dimensional rotor pair')
    case=json.loads(case_path.read_text());c=json.loads((root/'construction.json').read_text())
    groups=[np.array(g)-1 for g in c['fragment_atoms']]
    if len(groups[1])!=2:raise ValueError('the demonstrated partner is diatomic')
    oracle=read_oracle_sonic_contract(root/'complex.xyzin');smith=read_gic_definition_from_xyzin(root/'complex.xyzin')
    seed_options = {}
    if pivot_centers:
        seed_options['radial_centers'] = 'atoms-and-electronic-pivots'
    if radial_form != 'exppe':
        seed_options['radial_form'] = radial_form
    seed,old_parameters,old_pairs,old_permutations=automatic_pair_seed(c['atoms'],
        np.array(smith.reference_coordinates_angstrom),groups,oracle.primary_topology,
        c['electronic_pivot_seeds'],[f['charge'] for f in case['fragments']], **seed_options)
    # This is the fitted site-displacement option of the successful native fit.
    origins=np.eye(len(seed.model.atoms))
    for i,recipe in enumerate(seed.recipes):
        origins[len(seed.atoms)+i]=np.eye(len(seed.model.atoms))[int(recipe['origin'])]
    parameters=PairFitParameterization(seed.model,old_parameters.charge_groups,
        independent_groups=True,pivot_origin_weights=origins)
    pairs=tuple((int(b),int(a)) for b in groups[1] for a in groups[0])
    order=[old_pairs.index((a,b)) for b,a in pairs];inverse={j:i for i,j in enumerate(order)}
    permutations=tuple(tuple(inverse[p[j]] for j in order) for p in old_permutations)
    chart=PairDistanceChart(pairs);q,jac=chart.jets(x);directions=np.einsum('nka,nap->nkp',frames,jac)
    out=root/'demonstrated_procedure';out.mkdir(exist_ok=True)
    request=dict(schema='matrix.vrc.demonstrated-fit-transfer.v1',source_sha256=sha256_file(source),
        proof_sha256=sha256_file(reference_proof),driver_sha256=sha256_file(__file__),
        case_sha256=sha256_file(case_path),training_ids=data['ids'][train].tolist(),control_ids=data['ids'][held].tolist(),
        physical_starts=2,physical_max_nfev=500,fitted_site_displacements=True,
        envelope_powers=[1,2,4],first_lengths=[.35,.7,1.4,2.8],second_lengths=[.15,.35,.7,1.4],
        mixtures=[0.,1.],absolute_noises=[1.e-5,1.e-4],absolute_jitter=1.e-14,
        score='original complete-configuration Huber norm / 6',
        new_electronic_points=0,controls_used_for_selection=False)
    if radial_baseline is not None:
        request.update(protocol='matrix.vrc.radial-first-fit.v1',
            radial_baseline_sha256=sha256_file(radial_baseline),
            authorization='User requested radial paths before intermediate configurations, saved data and unchanged controls, 2026-12-11',
            physical_starts=0,physical_max_nfev=0)
    if pivot_centers:
        from matrix_kinetics.capture_pair_fit import __file__ as fitter_path
        from matrix_architect.capture_pair_seed import __file__ as seed_path
        from matrix_engines.exppe_gaussian import __file__ as engine_path
        request.update(protocol='matrix.vrc.pivot-exppe-fit.v1',
            authorization='User approved Exp-PE centers on pivots, existing points and unchanged controls, 2026-12-11',
            radial_centers='atoms-and-electronic-pivots',
            radial_form=radial_form,
            implementation_sha256={str(p):sha256_file(p) for p in (fitter_path,seed_path,engine_path)})
    if radial_baseline is not None:
        record=json.loads(radial_baseline.read_text())
        mean_record=record['parent']['pair']
        if mean_record.get('schema')=='matrix.engines.mapped_exppe_gaussian.v1':mean_record=mean_record['model']
        request.update(protocol='matrix.vrc.radial-first-fit.v1',
            radial_form=mean_record.get('radial_form','exppe'))
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('the demonstrated fitting profile or inputs changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    augmented,map_jac=mapped_site_jacobian(x[train],seed.recipes)
    fit_frames=np.einsum('nka,nva->nkv',frames[train],map_jac)
    choices=[]
    for attempt in range(0 if radial_baseline is not None else 2):
        result_path=out/f'physical{attempt}.json'
        if result_path.exists():choices.append(json.loads(result_path.read_text()));continue
        initial=parameters.initial.copy()
        # Preserve the already completed physical parameters as a warm start.
        if not pivot_centers:
            prior=np.array(json.loads((root/'fit_root_followed/grouped/physical_checkpoint.json').read_text())['parameters'])
            insertion=2*parameters._ng+parameters._na+parameters._nbeta+2*parameters._nw
            initial=np.r_[prior[:insertion],np.zeros(parameters._npivot),prior[insertion:]]
        if attempt:
            start=2*parameters._ng+parameters._na+parameters._nbeta;nw=parameters._nw
            initial[start:start+nw]=np.log(1.3);initial[start+nw:start+2*nw]=np.log(.3)
        checkpoint=out/f'physical{attempt}_checkpoint.json'
        if checkpoint.exists():initial=np.array(json.loads(checkpoint.read_text())['parameters'])
        def save(vector,info):
            atomic_json_write(checkpoint,dict(parameters=vector.tolist(),**info),allow_nan=False)
        model,vector,report=fit_pair_observations(parameters,augmented,fit_frames,y[train],
            source_ids=data['ids'][train].tolist(),source_roles=['qm_training']*len(train),
            initial=initial,max_nfev=500,checkpoint=save)
        mapped=MappedExpPEGaussianModel(seed.atoms,seed.recipes,model)
        model_file=out/f'physical{attempt}_field.json';atomic_json_write(model_file,mapped.to_dict(),allow_nan=False)
        report.update(model_file=str(model_file),parameters=vector.tolist(),attempt=attempt)
        atomic_json_write(result_path,report,allow_nan=False);choices.append(report)
        print(json.dumps(dict(stage='physical',attempt=attempt,objective=report['objective'])),flush=True)
    if radial_baseline is None:
        selected=min(choices,key=lambda r:r['objective'])
        base=MappedExpPEGaussianModel.from_dict(json.loads(Path(selected['model_file']).read_text()))
        e,g,_,_=base.evaluate_arrays(x);mean=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(x),-1))))
    else:
        from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
        base=ScanCompletedPairInteraction.from_dict(json.loads(radial_baseline.read_text()))
        mean=base.predict_jets(x,frames)
    target=(y-mean)[train].ravel();dimension=q.shape[1];scale=3*np.sqrt(dimension);indices=tuple(range(dimension))
    # Evaluate independent covariance blocks concurrently, then retain the
    # original deterministic candidate order and selection rule.
    from concurrent.futures import ThreadPoolExecutor
    from itertools import product
    import os

    x_train, d_train = q[train], directions[train]
    blocks = list(product((1,2,4), (.35,.7,1.4,2.8), (.15,.35,.7,1.4), (0.,1.)))

    def evaluate_block(block):
        power, lp, la, mixture = block
        normalization = float(np.median((1+np.sum(x_train[:, indices]**2, axis=1)/scale**2)**(-power)))
        lengths = np.r_[np.full(dimension//2,lp), np.full(dimension//2,la)]
        prototype = EnvelopedHermiteResidual(x_train, d_train, np.zeros(len(target)),
            lengths, mixture, normalization, envelope_power=power, reflection=(1.,)*dimension,
            envelope_scale_angstrom=scale, envelope_indices=indices, symmetry_permutations=permutations)
        covariance = None
        entries = []
        for noise in (1.e-5,1.e-4):
            name = f'p{power}_l{lp}_a{la}_m{mixture}_n{noise}'
            path = out/(name+'.json')
            if path.exists():
                entry = json.loads(path.read_text())
            else:
                if covariance is None:
                    covariance = prototype.covariance(x_train,d_train)
                    covariance = (covariance+covariance.T)/2
                matrix = covariance.copy()
                matrix.flat[::len(matrix)+1] += noise**2+1.e-14
                try:
                    factor = cho_factor(matrix,lower=True,check_finite=False)
                    alpha = cho_solve(factor,target,check_finite=False)
                    precision = cho_solve(factor,np.eye(len(matrix)),check_finite=False)
                except np.linalg.LinAlgError:
                    continue
                diagonal = np.stack([precision[6*i:6*i+6,6*i:6*i+6] for i in range(len(train))])
                loo = np.linalg.solve(diagonal,alpha.reshape(-1,6,1))[:,:,0]
                norm = np.linalg.norm(loo/1.e-4,axis=1)
                score = float(np.where(norm<=1,norm**2,2*norm-1).mean()/6)
                error = abs((noise**2+1.e-14)*alpha).reshape(-1,6)
                entry = dict(name=name,lengths=lengths.tolist(),mixture=mixture,noise=noise,
                             envelope_power=power,envelope_normalization=normalization,training_cv=score,
                             training_E=float(error[:,0].max()),training_G=float(error[:,1:].max()),
                             training_pass=bool(error.max()<=1.e-4))
                np.savez_compressed(out/(name+'.npz'),coefficients=alpha,loo=loo)
                atomic_json_write(path,entry,allow_nan=False)
            entries.append(entry)
        return entries

    workers = int(os.environ.get('BANE_CAPTURE_CANDIDATE_WORKERS', '4'))
    if workers < 1:
        raise ValueError('Candidate worker count must be positive')
    history=[];best=None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for entries in pool.map(evaluate_block, blocks):
            for entry in entries:
                history.append(entry)
                if entry['training_pass'] and (best is None or entry['training_cv']<best['training_cv']):
                    best=entry
            atomic_json_write(out/'progress.json', dict(best=best,candidates=history), allow_nan=False)
    if best is None:raise ValueError('the demonstrated correction has no training-admissible candidate')
    alpha=np.load(out/(best['name']+'.npz'))['coefficients']
    residual=EnvelopedHermiteResidual(q[train],directions[train],alpha,np.array(best['lengths']),
        best['mixture'],best['envelope_normalization'],envelope_power=best['envelope_power'],
        reflection=(1.,)*dimension,envelope_scale_angstrom=scale,envelope_indices=indices,symmetry_permutations=permutations)
    field=PairResidualInteraction(base,chart,residual)
    atomic_json_write(out/'parent_field.json',field.to_dict(),allow_nan=False)
    error=field.predict_jets(x,frames)-y
    report=dict(selected=best,training_E=float(abs(error[train,0]).max()),training_G=float(abs(error[train,1:]).max()),
        validation_E=float(abs(error[held,0]).max()),validation_G=float(abs(error[held,1:]).max()),
        parent_sample_accuracy_pass=bool(abs(error).max()<=1.e-4),scan_completion_pending=True,
        production_capture_authorized=False,new_electronic_points=0)
    atomic_json_write(out/'parent_report.json',report,allow_nan=False)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('case',type=Path);parser.add_argument('root',type=Path);parser.add_argument('reference_proof',type=Path)
    parser.add_argument('--pivot-centers',action='store_true')
    parser.add_argument('--radial-form',choices=('exppe','double-exponential'),default='exppe')
    a=parser.parse_args();fit(a.case.resolve(),a.root.resolve(),a.reference_proof.resolve(),pivot_centers=a.pivot_centers,radial_form=a.radial_form)
