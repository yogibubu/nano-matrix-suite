"""Evaluate a frozen analytic nuclear model at a new integration rule.

This acquires no electronic data. Chunk checkpoints are immutable and reused.
The source hashes must match the previous production request exactly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--surface', type=Path, required=True)
    parser.add_argument('--quadrature', type=int, required=True)
    args = parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote compute host required')
    root = Path(os.environ['IA_CAMPAIGN_ROOT']); sys.path.insert(0, str(root))
    import run_normal_parent_active as base
    import matrix_dvr
    matrix_dvr.__path__.insert(0, str(Path(__file__).resolve().parent/'runtime/matrix_dvr'))
    from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
    from matrix_dvr.schur_bath import conditional_quadratic_bath
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from frozen_angular_basis import replay_case_basis

    request = json.loads((args.source/'request.json').read_text())
    for path, key in [(args.model, 'model_sha256'), (args.surface, 'minimum_surface_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != request[key]:
            raise ValueError('Analytic source differs from frozen production request')
    request['quadrature'][:3] = [args.quadrature]*3
    request['integration_control'] = dict(new_QM=0,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        mean_tree_owner_sha256=hashlib.sha256(Path(sys.modules[mean_tree_bath_jets.__module__].__file__).read_bytes()).hexdigest())
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(request, indent=2)+'\n'
    if (out/'request.json').exists() and (out/'request.json').read_text() != serialized:
        raise ValueError('Existing integration checkpoint belongs to another request')
    (out/'request.json').write_text(serialized)
    grid_request = dict(request, active_total_degree=0)
    q = replay_case_basis(root, grid_request)['points']
    mass = np.array(request['masses_amu'])
    reference = np.load(args.source/'partition.npz')['reference_geometry_A']
    model = base.PeriodicQuadraticBath.from_dict(json.loads(args.model.read_text()))
    surface = periodic_surface_from_dict(json.loads(args.surface.read_text()))
    chart = base.RetainedBathInternalTreeChart.from_dict(json.loads(
        (root/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    chunks = out/'chunks'; chunks.mkdir(exist_ok=True)
    for start in range(0, len(q), 250):
        path = chunks/f'{start:06d}.npz'; points = q[start:start+250]
        if path.exists():
            with np.load(path) as saved:
                if not np.array_equal(saved['q'], points):
                    raise ValueError('Chunk quadrature differs')
            continue
        v = model.evaluate(points)
        part = conditional_quadratic_bath(v['hessian'], v['hessian_first'], [15, 16])
        part['bath_order'] = np.array(request['bath_order'])
        raw = mean_tree_bath_jets(chart.path, points, v['response'], v['response_first'], part, second=False)
        D = raw['first'].reshape(len(points), 9, 3, 21)
        H = np.zeros((len(points), 17, 17))
        H[:, :2, :2], H[:, 2:, 2:] = part['explicit_hessian'], part['fast_hessian']
        zpe = base.transverse_zero_point_energy_grid(raw['geometry_A'], mass,
            D[..., 4:].reshape(len(points), 27, 17), H/219474.6313632)
        metrics = []
        for x, tangent in zip(raw['geometry_A'], D):
            canonical = base.mass_eckart_cartesian_jet(x, reference, mass, tangent[..., :4])
            metrics.append(base.cartesian_internal_rotation_metric(canonical['coordinates_angstrom'],
                mass, canonical['tangents'])['kinetic_cm'])
        G = np.array(metrics); sign, logdet = np.linalg.slogdet(G)
        if np.any(sign <= 0):
            raise ValueError('Nonpositive induced metric')
        temp = path.with_suffix('.tmp.npz')
        np.savez_compressed(temp, q=points, G=G, log_volume=-.5*logdet,
            ZPE_cm=zpe.zero_point_cm, frequencies_cm=zpe.frequencies_cm,
            BO=surface.evaluate(points, allow_extrapolation=True), H2=part['explicit_hessian'])
        temp.replace(path)
        print(json.dumps(dict(stage='analytic_integration_fields', completed=start+len(points), total=len(q))), flush=True)
    data = {key: [] for key in ('q', 'G', 'log_volume', 'ZPE_cm', 'frequencies_cm', 'BO', 'H2')}
    for path in sorted(chunks.glob('*.npz')):
        with np.load(path) as z:
            for key in data:
                data[key].append(z[key])
    data = {key: np.concatenate(values) for key, values in data.items()}
    if not np.array_equal(data['q'], q):
        raise ValueError('Completed quadrature differs')
    np.savez_compressed(out/'unsplit_fields.npz', **{k: data[k] for k in ('q', 'G', 'log_volume', 'ZPE_cm', 'frequencies_cm')})
    np.savez_compressed(out/'fields.npz', q=q, BO=data['BO'], H2=data['H2'])
    shutil.copyfile(args.source/'partition.npz', out/'partition.npz')
    print(json.dumps(dict(stage='analytic_integration_ready', nodes=len(q), new_QM=0)), flush=True)


if __name__ == '__main__':
    main()
