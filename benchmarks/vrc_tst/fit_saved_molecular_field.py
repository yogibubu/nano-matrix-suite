"""Fit frozen molecular energy/gradient records with existing field owners.

No electronic calculation, new nuclear geometry or training-role change is
made here. The excluded configurations are used only for the final gate.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def fit(case_path, root, *, variant='compact', inverse=False):
    from scipy.linalg import cho_factor, cho_solve
    from matrix_core import atomic_json_write, sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.virtual_sites import mapped_site_jacobian
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_fit import fit_pair_observations, PairFitParameterization
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart, EnvelopedHermiteResidual

    host_identity()
    case = json.loads(case_path.read_text())
    construction = json.loads((root/'construction.json').read_text())
    observations = root/'fit_root_followed/endpoints.npz'
    base = observations.parent/variant
    out = base/'inverse' if inverse else base
    out.mkdir(parents=True,exist_ok=True)
    data = np.load(observations)
    xyz, frames = data['xyz'], data['frames']
    held = data['held']; training = np.setdiff1d(np.arange(len(xyz)), held)
    # This first qualification is against the acquired electronic model.
    # A relaxed published radial curve is not silently assigned to an
    # unrelated rigid-monomer path.
    y = np.column_stack((data['energies'][:,0], data['derivatives'][:,0]))
    oracle = read_oracle_sonic_contract(root/'complex.xyzin')
    smith = read_gic_definition_from_xyzin(root/'complex.xyzin')
    groups = [np.array(g)-1 for g in construction['fragment_atoms']]
    seed, parameters, pairs, symmetry = automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom), groups, oracle.primary_topology,
        construction['electronic_pivot_seeds'], [f['charge'] for f in case['fragments']])
    if variant == 'double-exponential':
        record=seed.model.to_dict()
        record.update(radial_form='double-exponential', beta=(seed.model.alpha/2).tolist())
        seed=MappedExpPEGaussianModel(seed.atoms,seed.recipes,ExpPEGaussianModel.from_dict(record))
    if variant in ('grouped','double-exponential'):
        parameters = PairFitParameterization(seed.model, parameters.charge_groups, independent_groups=True)
    atomic_json_write(base/'seed.json', seed.to_dict(), allow_nan=False)
    physical_file = base/'physical_field.json'
    if physical_file.exists():
        pair = MappedExpPEGaussianModel.from_dict(json.loads(physical_file.read_text()))
    else:
        augmented, jac = mapped_site_jacobian(xyz[training], seed.recipes)
        directions = np.einsum('nka,nva->nkv', frames[training], jac)
        checkpoint = base/'physical_checkpoint.json'
        initial = None
        if checkpoint.exists():
            record = json.loads(checkpoint.read_text())
            if record['observations_sha256'] != sha256_file(observations):
                raise ValueError('fit checkpoint belongs to different observations')
            initial = np.array(record['parameters'])
        elif (base/'physical_initialization.json').exists():
            record=json.loads((base/'physical_initialization.json').read_text())
            if (record['observations_sha256']!=sha256_file(observations)
                    or sha256_file(record['parent_parameter_file'])!=record['parent_parameter_sha256']):
                raise ValueError('parent parameter initialization changed')
            initial=np.array(record['parameters'])
        def save(vector, info):
            atomic_json_write(checkpoint, dict(parameters=vector.tolist(), **info,
                observations_sha256=sha256_file(observations)), allow_nan=False)
        fitted, vector, report = fit_pair_observations(parameters, augmented, directions, y[training],
            source_ids=data['ids'][training].tolist(), source_roles=['qm_training']*len(training),
            initial=initial, max_nfev=300, checkpoint=save)
        pair = MappedExpPEGaussianModel(seed.atoms, seed.recipes, fitted)
        atomic_json_write(physical_file, pair.to_dict(), allow_nan=False)
        atomic_json_write(base/'physical_fit.json', report, allow_nan=False)
    e, g, _, _ = pair.evaluate_arrays(xyz)
    mean = np.column_stack((e, np.einsum('nka,na->nk', frames, g.reshape(len(xyz),-1))))
    target = y-mean
    chart = PairDistanceChart(pairs,inverse=inverse)
    q, jac = chart.jets(xyz); dq = np.einsum('nka,nap->nkp', frames, jac)
    qt, dqt = q[training], dq[training]
    physical_q = 1/qt if inverse else qt
    normalization = float(np.median((1+np.sum(physical_q**2,axis=1)/9.)**-4))
    n, block = len(training), y.shape[1]
    count = n*block
    history_path = out/'residual_search.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    selected_file = out/'residual_selection.json'
    if selected_file.exists():
        selected = json.loads(selected_file.read_text())
    else:
        # Leave-one-complete-configuration-out training score. Controls are
        # excluded from every optimization and hyperparameter decision.
        lengths=(.025,.05,.1,.15,.25,.4) if inverse else (.25,.5,1.,1.5,2.5,4.)
        for length in lengths:
            for mixture in (0., .5, 1.):
                residual = EnvelopedHermiteResidual(qt, dqt, np.zeros(count),
                    np.full(q.shape[1],length), mixture, normalization,
                    reflection=(1.,)*q.shape[1], envelope_indices=tuple(range(q.shape[1])),
                    symmetry_permutations=symmetry,envelope_feature_power=-1 if inverse else 1)
                covariance = residual.covariance(qt,dqt)
                scale = np.sqrt(np.maximum(np.diag(covariance),1.e-30))
                scaled = covariance/scale[:,None]/scale[None,:]
                for noise in (1.e-5,1.e-4,3.e-4):
                    key = dict(length=length, mixture=mixture, noise=noise)
                    if any(all(r[k]==v for k,v in key.items()) for r in history):
                        continue
                    try:
                        factor = cho_factor(scaled+noise**2*np.eye(count),lower=True)
                        coefficients = cho_solve(factor,target[training].ravel()/scale)
                        precision = cho_solve(factor,np.eye(count))
                        errors = []
                        for i in range(n):
                            s = slice(i*block,(i+1)*block)
                            errors.append(np.linalg.solve(precision[s,s],coefficients[s])*scale[s])
                        errors = np.asarray(errors)
                        row = dict(**key, score=float(np.sqrt(np.mean((errors/1.e-4)**2))),
                            energy_rms_hartree=float(np.sqrt(np.mean(errors[:,0]**2))),
                            projected_gradient_rms_au=float(np.sqrt(np.mean(errors[:,1:]**2))))
                    except np.linalg.LinAlgError:
                        row = dict(**key, score=None, failed='non-positive covariance')
                    history.append(row)
                    atomic_json_write(history_path,history,allow_nan=False)
                    print(json.dumps(row),flush=True)
        candidates = [r for r in history if r['score'] is not None]
        if not candidates:
            raise RuntimeError('no stable conservative residual candidate')
        selected = min(candidates,key=lambda r:r['score'])
        atomic_json_write(selected_file,selected,allow_nan=False)
    residual = EnvelopedHermiteResidual(qt,dqt,np.zeros(count),np.full(q.shape[1],selected['length']),
        selected['mixture'],normalization,reflection=(1.,)*q.shape[1],
        envelope_indices=tuple(range(q.shape[1])),symmetry_permutations=symmetry,
        envelope_feature_power=-1 if inverse else 1)
    covariance = residual.covariance(qt,dqt)
    scale = np.sqrt(np.maximum(np.diag(covariance),1.e-30))
    factor = cho_factor(covariance/scale[:,None]/scale[None,:]+selected['noise']**2*np.eye(count),lower=True)
    residual.coefficients = cho_solve(factor,target[training].ravel()/scale)/scale
    field = PairResidualInteraction(pair,chart,residual)
    atomic_json_write(out/'candidate_field.json',field.to_dict(),allow_nan=False)
    predictions = field.predict_jets(xyz,frames)
    errors = predictions-y
    rows=[]
    request=json.loads((root/'electronic/request.json').read_text())
    jobs={j['id']:j for j in request['jobs']}
    for i in held:
        job=jobs[str(data['ids'][i])]
        rows.append(dict(id=job['id'],contact_owner=job['contact_owner'],design_block=job['design_block'],
            radius_angstrom=float(data['radii'][i]),energy_error_hartree=float(errors[i,0]),
            maximum_projected_gradient_error_au=float(np.max(abs(errors[i,1:])))))
    maximum_e=float(np.max(abs(errors[held,0])));maximum_g=float(np.max(abs(errors[held,1:])))
    report=dict(schema='matrix.vrc.molecular-pair-fit-check.v1',
        observations_sha256=sha256_file(observations),field_sha256=sha256_file(out/'candidate_field.json'),
        potential_id=field.potential_id,target='root-qualified rigid-monomer tBP86/cc-pVDZ interaction energies and gradients',
        high_level_radial_calibrated=False,training_count=len(training),excluded_count=len(held),
        feature_chart='inverse-distances' if inverse else 'distances',
        fixed_excluded_ids=data['ids'][held].tolist(),validation_used_for_fitting=False,
        training_rms_au=np.sqrt(np.mean(errors[training]**2,axis=0)).tolist(),
        maximum_excluded_energy_error_hartree=maximum_e,
        maximum_excluded_projected_gradient_error_au=maximum_g,
        energy_gate_hartree=1.e-4,projected_gradient_gate_au=1.e-4,
        electronic_fit_passed=bool(maximum_e<=1.e-4 and maximum_g<=1.e-4),
        production_capture_authorized=False,controls=rows,selection=selected)
    atomic_json_write(out/'validation.json',report,allow_nan=False)
    np.savez_compressed(out/'predictions.npz',prediction=predictions,target=y,errors=errors,held=held)
    print(json.dumps({k:v for k,v in report.items() if k not in ('controls','fixed_excluded_ids')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--variant',choices=('compact','grouped','double-exponential'),default='compact')
    parser.add_argument('--inverse',action='store_true')
    args=parser.parse_args();fit(args.case.resolve(),args.root.resolve(),variant=args.variant,inverse=args.inverse)
