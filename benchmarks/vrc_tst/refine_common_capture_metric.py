"""Resume the methanol conservative E/G kernel with an automatic symmetry metric.

One protocol for arbitrary two-fragment inputs; no reaction-name branches,
electronic acquisition, changed controls or control-dependent optimization.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from two_molecular_reactions import host_identity


def fit(case_path, root, *, maximum_evaluations=120, body=False, power=1):
    host = host_identity()
    import torch
    from scipy.optimize import minimize
    from matrix_core import atomic_json_write, sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pes import PairDistanceChart, FragmentBodyChart, EnvelopedHermiteResidual
    from matrix_kinetics import capture_pes, capture_pair_field
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics import hermite_metric_fit as owner
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = root/'fit_root_followed/endpoints.npz'
    data = np.load(source)
    xyz, frames, held = data['xyz'], data['frames'], data['held']
    train = np.setdiff1d(np.arange(len(xyz)), held)
    y = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
    case = json.loads(case_path.read_text())
    construction = json.loads((root/'construction.json').read_text())
    groups = [np.array(g)-1 for g in construction['fragment_atoms']]
    oracle = read_oracle_sonic_contract(root/'complex.xyzin')
    smith = read_gic_definition_from_xyzin(root/'complex.xyzin')
    _, _, pairs, permutations = automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom), groups, oracle.primary_topology,
        construction['electronic_pivot_seeds'], [f['charge'] for f in case['fragments']])
    chart = (FragmentBodyChart.from_reference(np.array(smith.reference_coordinates_angstrom),groups)
             if body else PairDistanceChart(pairs,power=power))
    q, jac = chart.jets(xyz)
    dq = np.einsum('nka,nap->nkp', frames, jac)
    matrices=chart.symmetry_matrices(np.array(smith.reference_coordinates_angstrom),permutations) if body else ()
    metric_groups = np.r_[np.zeros(3,int),np.ones(q.shape[1]-3,int)] if body else owner.symmetry_metric_groups(permutations)
    ng = int(metric_groups.max())+1
    metric_base=np.array([max(float(np.sqrt(np.mean(np.var(q[train][:,metric_groups==i],axis=0)))),1.e-12)
                          for i in range(ng)])
    variants = ('compact', 'grouped', 'double-exponential')
    models, means, paths = {}, {}, {}
    for v in variants:
        paths[v] = root/'fit_root_followed'/v/'physical_field.json'
        models[v] = MappedExpPEGaussianModel.from_dict(json.loads(paths[v].read_text()))
        e, g, _, _ = models[v].evaluate_arrays(xyz)
        means[v] = np.column_stack((e, np.einsum('nka,na->nk', frames, g.reshape(len(xyz), -1))))
    targets = torch.tensor(np.column_stack([(y-means[v])[train].ravel() for v in variants]))
    scale = 3. if body else 3*np.sqrt(q.shape[1])
    indices=tuple(range(3 if body else q.shape[1]))
    normalization = float(np.median((1+np.sum(q[train][:,indices]**(2/power), axis=1)/scale**2)**-4)) if not body else float(np.median((1+np.sum(q[train][:,indices]**2,axis=1)/scale**2)**-4))
    template = EnvelopedHermiteResidual(q[train], dq[train], np.zeros(len(targets)),
        np.ones(q.shape[1]), .5, normalization, reflection=(1.,)*q.shape[1],
        envelope_scale_angstrom=scale, envelope_indices=indices,
        symmetry_permutations=() if body else permutations,symmetry_matrices=matrices,
        envelope_feature_power=1 if body else power)
    out = root/'common_curvilinear_metric'/('body' if body else f'power{power}')
    out.mkdir(parents=True,exist_ok=True)
    request = dict(schema='matrix.vrc.common-hermite-metric.v2',
        source_sha256=sha256_file(source), case_sha256=sha256_file(case_path),
        coordinate_sha256=sha256_file(root/'complex.xyzin'),
        implementation_sha256={str(p): sha256_file(p) for p in (Path(__file__), Path(owner.__file__),
            Path(capture_pes.__file__),Path(capture_pair_field.__file__))},
        physical_sha256={v: sha256_file(p) for v, p in paths.items()},
        training_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][held].tolist(),
        metric_groups=metric_groups.tolist(), symmetry_permutations=permutations,
        chart='automatic-monomer-body' if body else 'all-interfragment-distances',
        distance_power=power,metric_base=metric_base.tolist(),
        orthogonal_symmetries=[m.tolist() for m in matrices],
        length_multiplier_bounds=[.03, 30.], noise_bounds=[1.e-7, 1.e-2],
        mixture_logit_bounds=[-8., 8.], starts_multipliers=[.1, 1., 10.],
        maximum_evaluations_per_start=maximum_evaluations,
        objective='RMS complete-training-configuration deletion conditional on fitted physical mean',
        training_gate_au=1.e-4, validation_gate_au=1.e-4,
        controls_used_for_parameters_or_metric=False, controls_reused_for_assessment=True,
        new_electronic_points=0)
    request = json.loads(json.dumps(request))
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text()) != request:
        raise ValueError('immutable common-fit request changed')
    atomic_json_write(out/'request.json', request, allow_nan=False)
    best = None
    if (out/'best.json').exists():
        best = json.loads((out/'best.json').read_text())
    started = time.monotonic()
    bounds = [(np.log(.03), np.log(30.))]*ng+[(np.log(1.e-7), np.log(1.e-2)), (-8., 8.)]
    for start_index, initial_length in enumerate(request['starts_multipliers']):
        done = out/f'start{start_index}_finished.json'
        if done.exists():
            continue
        checkpoint = out/f'start{start_index}_checkpoint.json'
        state = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        initial = np.array(state['parameters']) if state else np.r_[np.full(ng, np.log(initial_length)), np.log(1.e-4), 0.]
        calls = 0 if state is None else state['evaluations']
        cache = {}
        def objective(parameters):
            nonlocal calls, best
            key = tuple(parameters)
            if key in cache:
                return cache[key]
            if calls >= maximum_evaluations:
                raise StopIteration('fixed evaluation budget reached')
            p = torch.tensor(parameters, requires_grad=True)
            covariance = owner.covariance_torch(template, (p[:ng]+torch.tensor(np.log(metric_base)))[metric_groups], torch.sigmoid(p[-1]))
            try:
                errors, coefficients, training_error = owner.configuration_deletion_torch(
                    covariance, targets, y.shape[1], p[-2])
            except torch.linalg.LinAlgError:
                calls += 1
                return 1.e12, np.zeros(len(parameters))
            scores = torch.mean((errors/1.e-4)**2, dim=(0, 1))
            penalty = 1.e4*torch.mean(torch.clamp(abs(training_error)/1.e-4-1, min=0)**2, dim=(0, 1))
            losses = torch.log1p(scores)+penalty
            j = int(torch.argmin(losses).detach())
            loss = losses[j]
            loss.backward()
            value = float(loss.detach())
            gradient = p.grad.detach().numpy().copy()
            calls += 1
            row = dict(parameters=parameters.tolist(), evaluations=calls, start=start_index,
                objective=value, training_cv_score=float(torch.sqrt(scores[j]).detach()),
                physical_variant=variants[j], training_max_error_au=float(abs(training_error[:, :, j]).max().detach()),
                elapsed_seconds=time.monotonic()-started)
            admissible = row['training_max_error_au'] <= 1.e-4
            if admissible and (best is None or row['training_cv_score'] < best['training_cv_score']):
                best = dict(row, coefficients=coefficients[:, j].detach().numpy().tolist())
                atomic_json_write(out/'best.json', best, allow_nan=False)
            atomic_json_write(checkpoint, row, allow_nan=False)
            print(json.dumps(row), flush=True)
            cache.clear()
            cache[key] = (value, gradient)
            return value, gradient
        try:
            result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=bounds,
                options=dict(maxiter=maximum_evaluations, maxfun=maximum_evaluations,
                             maxls=12, ftol=1.e-9, gtol=1.e-5))
            termination = str(result.message)
        except StopIteration:
            termination = 'fixed evaluation budget reached'
        atomic_json_write(done, dict(evaluations=calls, termination=termination), allow_nan=False)
    if best is None:
        raise ValueError('no training-admissible common Hermite metric')
    p = np.array(best['parameters'])
    template.lengths = (metric_base*np.exp(p[:ng]))[metric_groups]
    template.mixture = float(1/(1+np.exp(-p[-1])))
    template.coefficients = np.array(best['coefficients'])
    field = PairResidualInteraction(models[best['physical_variant']], chart, template)
    atomic_json_write(out/'candidate_field.json', field.to_dict(), allow_nan=False)
    replay = PairResidualInteraction.from_dict(json.loads((out/'candidate_field.json').read_text()))
    prediction = replay.predict_jets(xyz, frames)
    error = prediction-y
    np.savez_compressed(out/'predictions.npz', prediction=prediction, target=y, error=error, held=held)
    report = dict(schema='matrix.vrc.common-hermite-metric-check.v1', host=host,
        potential_id=replay.potential_id, request_sha256=sha256_file(out/'request.json'),
        model_sha256=sha256_file(out/'candidate_field.json'),
        training_max_energy_hartree=float(abs(error[train, 0]).max()),
        training_max_projected_gradient_au=float(abs(error[train, 1:]).max()),
        control_max_energy_hartree=float(abs(error[held, 0]).max()),
        control_max_projected_gradient_au=float(abs(error[held, 1:]).max()),
        all_saved_observations_pass=bool(abs(error).max() <= 1.e-4),
        production_capture_authorized=False, new_electronic_points=0,
        controls_reused_for_assessment=True, controls_used_for_parameters_or_metric=False,
        python=__import__('platform').python_version(), numpy=np.__version__, torch=torch.__version__,
        threads=4, selection={k: v for k, v in best.items() if k != 'coefficients'})
    atomic_json_write(out/'validation.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--body',action='store_true')
    parser.add_argument('--power',type=int,choices=(-4,-1,1),default=1)
    args = parser.parse_args()
    fit(args.case.resolve(), args.root.resolve(),body=args.body,power=args.power)
