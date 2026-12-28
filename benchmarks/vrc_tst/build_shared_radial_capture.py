"""Build the explicitly approved shared radial baseline from acquired rays only."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def build(source, selected, output, *, radial_continuation='native-taper'):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCurve, ScanCompletedPairInteraction
    from matrix_kinetics.capture_shared_radial import SharedRadialInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM, EnvelopedHermiteResidual
    old = PairResidualInteraction.from_dict(json.loads(selected.read_text()))
    physical = old.pair.parent
    if np.any(physical.residual.coefficients != 0):
        raise ValueError('the fixed parent must contain only the original physical mean')
    datafile = source/'fit_root_followed/endpoints.npz'
    data = np.load(datafile); x = data['xyz']; held = data['held']
    train = np.setdiff1d(np.arange(len(x)), held)
    lines = sorted({tuple(sorted(p.training_indices)) for p in old.pair.patches})
    construction = json.loads((source/'construction.json').read_text())
    contacts = {int(c['facet_index']): c for c in construction['attachment_records']}
    groups = old.chart.fragment_atoms; na, nb = map(len, groups)
    q = old.chart.features(x)
    lengths = old.residual.lengths[1:].copy()
    permutations = old.residual.symmetry_permutations
    references = []; choices = []
    for line in lines:
        members = np.array(line, int)
        if np.intersect1d(members, held).size:
            raise ValueError('excluded observation in acquired training ray')
        owners = np.unique(data['owners'][members])
        if len(owners) != 1: raise ValueError('inconsistent ray owner')
        endpoints = contacts[int(owners[0])]['endpoints']
        if any(e['kind'] != 'ATOM' for e in endpoints):
            raise ValueError('this frozen input requires declared atomic attachment pivots')
        a, b = [int(e['identifier'])-1 for e in endpoints]
        if a not in groups[0] or b not in groups[1]: raise ValueError('pivot group mismatch')
        ray = x[members]
        u = ray[-1, groups[1][0]]-ray[0, groups[1][0]]
        u /= np.linalg.norm(u)
        displacement = ray[:, groups[1][0]]-ray[0, groups[1][0]]
        if np.max(abs(displacement-np.outer(displacement@u, u))) > 1e-8:
            raise ValueError('acquired scan is not a fixed translation')
        e, g, _, _ = physical.pair.evaluate_arrays(ray)
        energy = data['energies'][members, 0]-e
        dg = data['gradients'][members, 0].reshape(ray.shape)-g.reshape(ray.shape)
        delta = ray[:, b]-ray[:, a]; r = np.linalg.norm(delta, axis=1)
        dr_dpath = (delta/r[:, None])@u
        if np.any(abs(dr_dpath) < 1e-8): raise ValueError('singular radial reparametrization')
        derivative = np.sum(dg[:, groups[1]], axis=1)@u/BOHR_ANGSTROM/dr_dpath
        order = np.argsort(r); r, energy, derivative = r[order], energy[order], derivative[order]
        members = members[order]; dr_dpath = dr_dpath[order]
        history = []
        for coordinate in ('inverse', 'R'):
            for curvature in ('pchip', 'minimum-jerk'):
                errors = []
                for omitted in range(1, len(r)-1):
                    keep = np.delete(np.arange(len(r)), omitted)
                    candidate = ScanCurve(r[keep], energy[keep], derivative[keep], np.zeros((len(keep), 1)),
                                          coordinate=coordinate, curvature=curvature)
                    ee, gg = candidate.jets(np.array([[r[omitted], 0.]]))
                    errors.append([ee[0]-energy[omitted],
                        (gg[0, 0]-derivative[omitted])*dr_dpath[omitted]*BOHR_ANGSTROM])
                norm = np.linalg.norm(np.asarray(errors)/1e-4, axis=1)
                score = float(np.where(norm <= 1, norm**2, 2*norm-1).mean()/6)
                history.append(dict(coordinate=coordinate, curvature=curvature, training_cv=score))
        chosen = min(history, key=lambda row: row['training_cv'])
        curve = ScanCurve(r, energy, derivative, np.zeros((len(r), 1)),
                          coordinate=chosen['coordinate'], curvature=chosen['curvature'])
        middle = members[len(members)//2]
        for permutation in permutations:
            p = np.asarray(permutation, int)
            pa = p[1:1+na]-1; pb = p[1+na:1+na+nb]-(1+na)
            ia = int(np.flatnonzero(pa == groups[0].index(a))[0])
            ib = int(np.flatnonzero(pb == groups[1].index(b))[0])
            references.append(dict(pivot_atoms=[groups[0][ia], groups[1][ib]],
                center=q[middle, p][1:].tolist(), curve=curve.to_dict(), training_indices=members.tolist()))
        choices.append(dict(training_indices=members.tolist(), pivot_atoms=[a, b],
                            candidate_scores=history, selected=chosen))
    shared = SharedRadialInteraction(physical, old.chart, lengths, tuple(references), radial_continuation)
    zero = EnvelopedHermiteResidual.from_dict(old.residual.to_dict())
    zero.coefficients = np.zeros_like(zero.coefficients)
    field = ScanCompletedPairInteraction(PairResidualInteraction(shared, old.chart, zero), ())
    output.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output/'model.json', field.to_dict(), allow_nan=False)
    atomic_json_write(output/'construction.json', dict(
        schema='matrix.capture.shared-radial-construction.v1', host=host,
        authorization='User approved shared radial baseline, 2026-12-11',
        observations_sha256=sha256_file(datafile), fixed_metric_parent_sha256=sha256_file(selected),
        training_count=len(train), excluded_count=len(held), new_qm_points=0,
        excluded_targets_used=False, width_in_whitened_metric=1., radial_choices=choices,
        symmetry_reference_count=len(references), potential_id=field.potential_id), allow_nan=False)
    # Independent implementation checks, performed after construction is frozen.
    subset = np.r_[train[::49], held[::4]]
    de, dg = shared.correction(x[subset]); h = 2e-5
    fd = np.zeros_like(dg)
    for atom in range(x.shape[1]):
        for axis in range(3):
            plus = x[subset].copy(); minus = plus.copy()
            plus[:, atom, axis] += h; minus[:, atom, axis] -= h
            fd[:, atom, axis] = (shared.correction(plus)[0]-shared.correction(minus)[0])/(2*h)*BOHR_ANGSTROM
    _, jac = shared.chart.jets(x[subset])
    weights, dw = shared.partition.partition(q[subset, 1:]/lengths, jac[:, :, 1:]/lengths)
    symmetry_error = 0.; gradient_symmetry_error = 0.
    for permutation in permutations:
        p = np.asarray(permutation, int); atom_map = np.arange(x.shape[1])
        atom_map[list(groups[0])] = np.asarray(groups[0])[p[1:1+na]-1]
        atom_map[list(groups[1])] = np.asarray(groups[1])[p[1+na:1+na+nb]-(1+na)]
        se, sg = shared.correction(x[subset][:, atom_map])
        symmetry_error = max(symmetry_error, float(abs(se-de).max()))
        gradient_symmetry_error = max(gradient_symmetry_error, float(abs(sg-dg[:, atom_map]).max()))
    rt = ScanCompletedPairInteraction.from_dict(json.loads((output/'model.json').read_text()))
    roundtrip = float(abs(rt.predict_jets(x[subset], data['frames'][subset])-
                          field.predict_jets(x[subset], data['frames'][subset])).max())
    correction, _ = shared.correction(x)
    active = np.zeros(len(x), bool)
    for ref, window in zip(shared.references, shared.windows):
        a, b = ref['pivot_atoms']; radius = np.linalg.norm(x[:, b]-x[:, a], axis=1)
        lo, hi = ref['curve']['radii'][0], ref['curve']['radii'][-1]
        active |= (radius > lo-window.transition_width)&(radius < hi+window.transition_width)
    checks = dict(cartesian_fd_max=float(abs(fd-dg).max()), weight_sum_max=float(abs(weights.sum(1)-1).max()),
        weight_derivative_sum_max=float(abs(dw.sum(1)).max()), permutation_energy_max=symmetry_error,
        permutation_gradient_max=gradient_symmetry_error, roundtrip_max=roundtrip,
        active_training=int(active[train].sum()), active_controls=int(active[held].sum()),
        nonzero_training=int((abs(correction[train]) > 1e-14).sum()),
        nonzero_controls=int((abs(correction[held]) > 1e-14).sum()))
    checks['passed'] = bool(checks['cartesian_fd_max'] < 1e-7 and symmetry_error < 1e-10
                            and gradient_symmetry_error < 1e-9 and roundtrip == 0.
                            and checks['weight_sum_max'] < 1e-12 and checks['weight_derivative_sum_max'] < 1e-12)
    atomic_json_write(output/'checks.json', checks, allow_nan=False)
    print(json.dumps(checks), flush=True)
    if not checks['passed']: raise ValueError('shared radial implementation checks failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'selected', 'output'): parser.add_argument(name, type=Path)
    args = parser.parse_args(); build(*(getattr(args, n).resolve() for n in ('source', 'selected', 'output')))
