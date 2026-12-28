"""Freeze the already fitted linear problem for numerical solver diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def export(source, completed, output):
    host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction
    datafile = source/'fit_root_followed/endpoints.npz'
    request = json.loads((completed/'request.json').read_text())
    if request['observations_sha256'] != sha256_file(datafile):
        raise ValueError('frozen observations changed')
    data = np.load(datafile); train = np.setdiff1d(np.arange(len(data['xyz'])), data['held'])
    x = np.ascontiguousarray(data['xyz'][train]); frames = data['frames'][train]
    y = np.column_stack((data['energies'][train, 0], data['derivatives'][train, 0]))
    model_path = completed/'local_field.json'
    field = LocalAnalyticRadialInteraction.from_dict(json.loads(model_path.read_text()))
    design = field.design_jets(x, frames); dimension = design.shape[-1]
    e, g, _, _ = field.electrostatic.evaluate_arrays(x)
    target = y-np.column_stack((e, np.einsum('nka,na->nk', frames, g.reshape(len(x), -1))))
    raw = design.reshape(-1, dimension)/1e-4/np.sqrt(len(x))
    scale = np.maximum(np.linalg.norm(raw, axis=0), 1e-30)
    a = np.vstack((raw/scale, .01*np.eye(dimension)))
    b = np.r_[target.ravel()/1e-4/np.sqrt(len(x)), np.zeros(dimension)]
    z = field.coefficients.ravel()*scale
    residual = a@z-b; cost = float(residual@residual)
    saved = json.loads((completed/'coefficient_fit.json').read_text())
    if not np.isclose(cost, saved['cost'], rtol=1e-10, atol=1e-8):
        raise ValueError('exported objective differs from the executed fit')
    gradient = a.T@residual
    projected = z-np.maximum(z-gradient, 0.)
    output.mkdir(parents=True, exist_ok=True)
    packet = output/'linear_problem.npz'
    if packet.exists():
        old = np.load(packet)
        if not all(np.array_equal(old[k], v) for k,v in dict(matrix=a,rhs=b,scale=scale,initial=z).items()):
            raise ValueError('saved exact linear problem changed')
    else:
        np.savez_compressed(packet, matrix=a, rhs=b, scale=scale, initial=z)
    report = dict(schema='matrix.vrc.exact-local-radial-linear-problem.v1',
        original_request_sha256=sha256_file(completed/'request.json'),
        original_model_sha256=sha256_file(model_path), observations_sha256=sha256_file(datafile),
        packet_sha256=sha256_file(packet), matrix_shape=list(a.shape),
        reconstructed_cost=cost, original_cost=saved['cost'],
        projected_gradient_max=float(abs(projected).max()), nonnegative=bool(np.all(z>=0)),
        coefficient_solve_performed=False, controls_used=False, new_qm=0,
        regularization=1e-4, max_iterations=1000, tolerance=1e-13,
        driver_sha256=sha256_file(__file__))
    atomic_json_write(output/'problem.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'completed', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args(); export(a.source.resolve(), a.completed.resolve(), a.output.resolve())
