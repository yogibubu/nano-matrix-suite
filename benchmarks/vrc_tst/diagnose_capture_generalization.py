"""Read-only generalization audit of the frozen, approved capture fits.

No coefficient, candidate selection, observation role or tolerance is changed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root, output):
    host = host_identity()
    from scipy.linalg import cho_factor, cho_solve
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM, EnvelopedHermiteResidual
    results = {}
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        source = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans'
        datafile = source/'fit_root_followed/endpoints.npz'; data = np.load(datafile)
        x, f, held = data['xyz'], data['frames'], data['held']
        train = np.setdiff1d(np.arange(len(x)), held)
        y = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
        field = PairResidualInteraction.from_dict(json.loads((root/name/'selected/selected_parent_field.json').read_text()))
        final = ScanCompletedPairInteraction.from_dict(json.loads((root/name/'selected/final_scan_complete/model.json').read_text()))
        selection = json.loads((root/name/'selected/selection.json').read_text())['selected']
        model = field.residual
        q, jac = field.chart.jets(np.ascontiguousarray(x)); dq = np.einsum('nka,nap->nkp', f, jac)
        delta = np.full((len(x), len(train)), np.inf)
        for p in model.symmetry_permutations:
            distance = np.linalg.norm((q[:, None]-q[train][:, p][None])/model.lengths, axis=2)
            delta = np.minimum(delta, distance)
        delta[train, np.arange(len(train))] = np.inf
        near = delta.argmin(1); distance = delta.min(1)
        singular = np.linalg.svd(dq/model.lengths, compute_uv=False)
        covariance = model.covariance(model.points, model.directions)
        diag = np.maximum(np.diag(covariance), 1e-30)
        scale = np.sqrt(diag)
        system = covariance/scale[:, None]/scale[None, :]+selection['noise']**2*np.eye(len(diag))
        factor = cho_factor(system, lower=True)
        query = model.covariance(q[held], dq[held])
        query_model = EnvelopedHermiteResidual.from_dict(model.to_dict())
        query_model.points = q[held]; query_model.directions = dq[held]
        query_model.coefficients = np.zeros(len(held)*(1+f.shape[1]))
        prior_diag = np.diag(query_model.covariance(q[held], dq[held]))
        normalized_query = query/scale
        posterior_diag = prior_diag-np.einsum('ij,ji->i', normalized_query,
                                              cho_solve(factor, normalized_query.T))
        variance_fraction = (posterior_diag/prior_diag).reshape(len(held), -1)
        prediction = field.predict_jets(x, f); error = prediction-y
        completion = final.predict_jets(x[held], f[held])-prediction[held]
        physical = field.pair.parent.pair.parent.predict_jets(x, f)
        mean = field.pair.predict_jets(x, f)
        # Same nuclear order and target frame; Cartesian displacement is exact.
        cart = x.reshape(len(x), -1)
        cart_dist = np.linalg.norm(cart[:, None]-cart[train][None], axis=2)
        cart_dist[train, np.arange(len(train))] = np.inf
        cart_near = train[cart_dist.argmin(1)]
        gradient = data['gradients'][:, 0].reshape(len(x), -1)
        displacement = (cart-cart[cart_near])/BOHR_ANGSTROM
        trapezoid = (y[:, 0]-y[cart_near, 0]
                     -.5*np.sum((gradient+gradient[cart_near])*displacement, axis=1))
        control_rows = []
        for j, i in enumerate(held):
            target = train[near[i]]
            control_rows.append(dict(id=str(data['ids'][i]), index=int(i), owner=int(data['owners'][i]),
                radius=float(data['radii'][i]), minimum_interfragment_distance=float(np.min(np.linalg.norm(
                    x[i, field.chart.fragment_atoms[0]][:, None]-x[i, field.chart.fragment_atoms[1]][None], axis=2))),
                target=y[i].tolist(), predicted=prediction[i].tolist(), errors=error[i].tolist(),
                physical_errors=(physical[i]-y[i]).tolist(), mean_errors=(mean[i]-y[i]).tolist(),
                nearest_training_id=str(data['ids'][target]), normalized_feature_distance=float(distance[i]),
                chart_min_singular_value=float(singular[i, -1]),
                conditional_variance_fractions=variance_fraction[j].tolist(),
                nearest_cartesian_training_id=str(data['ids'][cart_near[i]]),
                cartesian_displacement_bohr=float(np.linalg.norm(displacement[i])),
                trapezoid_energy_discrepancy=float(trapezoid[i])))
        near_duplicate = []
        for i in np.flatnonzero(distance < 1e-7):
            j = train[near[i]]
            near_duplicate.append(dict(i=int(i), j=int(j), distance=float(distance[i]),
                                       energy_difference=float(y[i, 0]-y[j, 0])))
        result = dict(observations_sha256=sha256_file(datafile), unchanged_selection=selection,
            training_count=len(train), excluded_count=len(held), controls=control_rows,
            near_feature_duplicates=near_duplicate,
            training_nearest_distance_quantiles=np.quantile(distance[train], [.1,.5,.9,1.]).tolist(),
            control_nearest_distance_quantiles=np.quantile(distance[held], [.1,.5,.9,1.]).tolist(),
            training_chart_condition_max=float(np.max(singular[train, 0]/singular[train, -1])),
            control_chart_condition_max=float(np.max(singular[held, 0]/singular[held, -1])),
            conditional_variance_fraction_quantiles=np.quantile(variance_fraction, [0,.5,.9,1.]).tolist(),
            max_control_compact_completion=float(abs(completion).max()),
            source_cartesian_target_frame_variation=float(abs(x[:, field.chart.fragment_atoms[0]]-
                                                             x[:1, field.chart.fragment_atoms[0]]).max()),
            new_qm_points=0, procedure_changed=False, coefficients_changed=False)
        results[name] = result
        print(json.dumps({k:v for k,v in result.items() if k not in ('controls','near_feature_duplicates')}), flush=True)
    atomic_json_write(output, dict(host=host, cases=results), allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); run(a.root.resolve(), a.output.resolve())
