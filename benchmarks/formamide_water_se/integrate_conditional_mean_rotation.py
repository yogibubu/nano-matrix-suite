"""Match the missing quadratic conditional-fast-mean observable to DVR moments.

The parent cubic is held fixed in its original unweighted internal chart.
This is an explicit adiabatic observable approximation, not a new electronic
field or a replacement for a variational transverse Hamiltonian. Saved nuclear
states, potentials and baseline hybrid results remain unchanged.
"""
from pathlib import Path
import argparse, hashlib, inspect, json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from frozen_angular_basis import replay_case_basis
from matrix_dvr.conditional_mean_rotation import (
    conditional_mean_second_response, conditional_mean_rotational_second,
)
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_dvr.periodic_hermite import periodic_surface_from_dict
from matrix_trinity.coupled_bath_galerkin import harmonic_bath_matrices
from matrix_smith.eckart_jet_vectorized import mass_eckart_cartesian_jet_vectorized


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote nuclear observable contraction only')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--geometry-cache', type=Path, required=True)
    args = parser.parse_args()
    label = os.environ.get('IA_ODD_ISOTOPE', 'parent')
    root = ROOT / 'eckart_physical_mean_bath'
    folder = root / ('parent' if label == 'parent' else 'isotopes/' + label) / args.case
    out = folder / 'conditional_fast_mean'
    out.mkdir(exist_ok=True)
    request = json.loads((folder / 'request.json').read_text())
    source_request = json.loads((args.geometry_cache.parent / 'request.json').read_text())
    if source_request['model_sha256'] != request['model_sha256']:
        raise ValueError('Conditional mean geometry cache uses a different bath')
    model_path = ROOT / request['model_file']
    minimum_path = ROOT / request['minimum_surface_file']
    reference_path = ROOT / os.environ['IA_ODD_FULL_REFERENCE']
    cutoff = max(request['total_quanta_cutoffs'])
    state_path = folder / f'Q{cutoff}_states.npz'
    partition_path = root / 'partitions' / label / 'partition.npz'
    baseline_path = folder / 'hybrid_full_observables.json'
    files = [model_path, minimum_path, reference_path, state_path,
             partition_path, baseline_path, args.geometry_cache.parent / 'request.json',
             Path(__file__), Path(inspect.getsourcefile(conditional_mean_second_response)),
             Path(inspect.getsourcefile(conditional_mean_rotational_second))]
    provenance = dict(schema='matrix.benchmark.conditional_fast_mean_rotation.v1',
        case=args.case, isotopologue=label, source_sha256={str(p): digest(p) for p in files},
        approximation='Full native bath cubic frozen in the unweighted parent internal chart; local measured Hessian and exact tree tangents vary',
        explicit_indices=[15, 16], fast_indices=list(range(15)), new_QM=0)
    if (out / 'request.json').exists() and json.loads((out / 'request.json').read_text()) != provenance:
        raise ValueError('Changed immutable conditional-mean request')
    base.save(out / 'request.json', provenance)
    fields = np.load(folder / 'fields.npz')
    states = np.load(state_path)
    q = fields['q']
    mass = np.array(request['masses_amu'])
    reference = np.load(ROOT / 'analytic_4D/native_source.npz')['reference_A']
    parent = np.load(reference_path)
    cubic = parent['reference_C_full'][4:, 4:, 4:]
    model = base.PeriodicQuadraticBath.from_dict(json.loads(model_path.read_text()))
    curvature_path = out / 'curvature_fields.npz'
    frame_error = 0.
    if curvature_path.exists():
        cache = np.load(curvature_path)
        if not np.allclose(cache['q'], q, atol=1e-13, rtol=0):
            raise ValueError('Conditional observable quadrature changed')
        curvature = cache['curvature_cm']
    else:
        curvature = np.empty((len(q), 3, 3, 2, 2))
        ref = reference - np.average(reference, axis=0, weights=mass)
        covered = np.zeros(len(q), bool)
        for path in sorted(args.geometry_cache.glob('*.npz')):
            start = int(path.stem)
            z = np.load(path)
            points = z['q']
            stop = start + len(points)
            if not np.allclose(points, q[start:stop], rtol=0, atol=1e-13):
                raise ValueError('Geometry cache order changed')
            hessian = model.evaluate(points, derivatives=False)['hessian']
            response = conditional_mean_second_response(hessian, cubic, [15, 16])
            x = z['geometry_A']
            local = conditional_mean_rotational_second(
                x, mass, z['fast_first'].reshape(-1, len(mass), 3, 15),
                response['conditional_response_second'])
            centered = x - np.einsum('i,gia->ga', mass, x)[:, None, :] / mass.sum()
            U, _, V = np.linalg.svd(np.einsum('i,gia,ib->gab', mass, centered, ref))
            sign = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
            sign[:, 2, 2] = np.linalg.det(U @ V)
            rotation = U @ sign @ V
            if start == 0:
                check = mass_eckart_cartesian_jet_vectorized(
                    x[0], reference, mass, z['active_first'][0])['rotation']
                frame_error = float(abs(check - rotation[0]).max())
                if frame_error > 1e-10:
                    raise ValueError('Batched frame differs from SMITH mass-Eckart owner')
            curvature[start:stop] = np.einsum('gai,gabst,gbj->gijst', rotation, local, rotation)
            covered[start:stop] = True
        if not covered.all():
            raise ValueError('Incomplete geometry source')
        np.savez_compressed(curvature_path, q=q, curvature_cm=curvature)
    basis = replay_case_basis(ROOT, request)
    center = np.argmin(np.linalg.norm(q, axis=1))
    physical = orthonormalize_physical_measure(basis['values'], basis['momenta'],
        np.exp(fields['volume'] - fields['volume'][center]))
    C = states['active_expansion']
    wave = physical['values'] @ (C @ states['vectors'][:, 0].reshape(C.shape[1], -1))
    normalization = float(np.vdot(wave, wave).real)
    if abs(normalization - 1) > 1e-7:
        raise ValueError('Unnormalized saved DVR state')
    G = fields['G'][center, :6, :6]
    H2 = fields['H2'][center]
    bath = harmonic_bath_matrices(G[4:, 4:], H2, cutoff)
    covariance = np.empty((len(q), 2, 2))
    for i in range(2):
        for j in range(2):
            covariance[:, i, j] = np.einsum('gi,gi->g', wave.conj(),
                (bath['coordinate_second'][i, j] @ wave.T).T).real
    partition = np.load(partition_path)
    h0 = model.evaluate(np.zeros((1, 4)), derivatives=False)['hessian'][0]
    response0 = conditional_mean_second_response(h0, cubic, [15, 16])
    reference_curvature = conditional_mean_rotational_second(
        partition['reference_geometry_A'], mass, partition['reference_D'][:, :, 6:],
        response0['conditional_response_second'])
    minimum = periodic_surface_from_dict(json.loads(minimum_path.read_text()))
    H = np.zeros((6, 6))
    H[:4, :4] = minimum.baseline.reference_hessian
    H[4:, 4:] = H2
    L = np.linalg.cholesky(G)
    ev, V = np.linalg.eigh(L.T @ H @ L)
    A = L @ V[:, ev > 0] / np.sqrt(np.sqrt(ev[ev > 0]))
    harmonic_covariance = (A @ A.T)[4:, 4:] / 2
    actual = np.einsum('gabij,gij->ab', curvature, covariance) * 29979.2458 / 4
    counterterm = np.einsum('abij,ij->ab', reference_curvature, harmonic_covariance) * 29979.2458 / 4
    baseline = json.loads(baseline_path.read_text())
    tensor = np.array(baseline['hybrid_rotational_tensor_MHz']) + actual - counterterm
    abc = np.linalg.eigvalsh(tensor)[::-1]
    Be = np.linalg.eigvalsh(partition['equilibrium_tensor_MHz'])[::-1]
    base.save(out / 'hybrid_observables.json', dict(schema=provenance['schema'],
        isotopologue=label, hybrid_rotational_tensor_MHz=tensor,
        hybrid_ABC_MHz=abc, hybrid_DeltaVib_MHz=abc-Be,
        additional_conditional_mean_tensor_MHz=actual-counterterm,
        actual_conditional_mean_tensor_MHz=actual, harmonic_counterterm_MHz=counterterm,
        frame_owner_error=frame_error, wavefunction_normalization=normalization,
        policy=provenance['approximation'], new_QM=0, final_DeltaVib_ready=False))
    print(json.dumps(dict(isotopologue=label, DeltaVib_MHz=(abc-Be).tolist(),
        increment_MHz=(abc-np.array(baseline['hybrid_ABC_MHz'])).tolist())), flush=True)


if __name__ == '__main__':
    main()
