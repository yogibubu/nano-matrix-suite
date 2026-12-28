"""Compare energy-selected Ritz spaces with an immutable saved full reference.

This diagnostic changes neither the Hamiltonian nor the property partition.
It measures whether remote harmonic occupations contribute to specified roots;
it does not qualify transition moments or a reduced production cascade.
"""
import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits


def reference_blocks(reference, origin, target_mask=None):
    """Yield mixed blocks and implicit singleton roots exactly once."""
    size=len(reference['states']);owned=np.zeros(size,bool)
    count=int(reference['block_count'])
    for k in range(count):
        ix=np.asarray(reference[f'indices_{k}'],np.int64)
        if (np.any(ix<0) or np.any(ix>=size) or len(np.unique(ix))!=len(ix)
                or np.any(owned[ix])):
            raise ValueError('Distinct disjoint reference block indices required')
        owned[ix]=True
        if target_mask is None or np.any(target_mask[ix]):
            yield k,ix,reference[f'h_{k}'],reference[f'c_{k}']
    for i in np.flatnonzero(~owned):
        if target_mask is not None and not target_mask[i]:continue
        diagonal=float(reference['deperturbed_cm'][i])
        np.testing.assert_allclose(diagonal,reference['energies_cm'][i],atol=1e-7,rtol=1e-12)
        yield count+int(i),np.array([i]),np.array([[diagonal+origin]]),np.ones((1,1))


def seed_target_roots(hamiltonian, harmonic_selection, number_of_roots):
    """Seed low diagonal states even when anharmonic shifts cross the padding."""
    selected=np.asarray(harmonic_selection,dtype=bool).copy()
    if hamiltonian.shape!=(len(selected),len(selected)) or not 0<number_of_roots<=len(selected):
        raise ValueError('A compatible Hamiltonian and positive feasible root count are required')
    lowest=np.argsort(np.real(np.diag(hamiltonian)),kind='stable')[:number_of_roots]
    selected[lowest]=True
    return selected


def seed_reference_support(selected,vectors,targets):
    """Represent every known target root coherently in the initial trial space.

    The 0.01 omitted-norm budget sets only an initial guess. Final eigenpairs
    still have to satisfy the requested full residual and root-matching tests.
    """
    selected=np.asarray(selected,bool).copy();vectors=np.asarray(vectors)
    targets=np.asarray(targets,bool)
    if vectors.shape!=(len(selected),len(targets)) or not np.any(targets):
        raise ValueError('Compatible saved reference eigenvectors and target mask required')
    from matrix_trinity.coherent_state_support import compact_root_columns
    support,_=compact_root_columns(vectors[:,targets],.01)
    selected[np.unique(support.indices)]=True
    return selected


def residual_selected_roots(hamiltonian, initial, root_count, *, tolerance_cm=1e-5,
                            batch_size=32, maximum_iterations=100):
    """Enlarge a Ritz basis by omitted residuals, without a coupling cutoff.

    Every omitted row is tested, including rows far from the target energy.
    Diagonal gaps rank additions; only the unweighted full residual stops the
    iteration. This diagnoses a finite saved Hamiltonian, not an unknown PES.
    """
    selected = np.asarray(initial, bool).copy()
    if (root_count < 1 or selected.sum() < root_count or tolerance_cm <= 0
            or batch_size < 1 or maximum_iterations < 1):
        raise ValueError('Enough initial states and positive solver controls required')
    diagonal = hamiltonian.diagonal().real
    history = []
    for iteration in range(maximum_iterations):
        rows = np.flatnonzero(selected)
        h = hamiltonian[np.ix_(rows, rows)]
        values, vectors = eigh(h, subset_by_index=(0, root_count-1), check_finite=False)
        outside = np.flatnonzero(~selected)
        residual = hamiltonian[np.ix_(outside, rows)] @ vectors
        internal_residual = h @ vectors - vectors*values[None, :]
        norms = np.sqrt(np.sum(abs(residual)**2, axis=0) + np.sum(abs(internal_residual)**2, axis=0))
        maximum = float(np.max(norms, initial=0.))
        history.append(dict(iteration=iteration, states=len(rows), maximum_residual_cm=maximum))
        if maximum <= tolerance_cm:
            return dict(converged=True, indices=rows, energies=values, vectors=vectors,
                        maximum_residual_cm=maximum, history=history)
        gap = np.maximum(abs(diagonal[outside, None]-values[None, :]), 1.)
        scores = np.max(abs(residual)/gap, axis=1)
        if not len(outside):
            return dict(converged=False, indices=rows, energies=values, vectors=vectors,
                        maximum_residual_cm=maximum, history=history)
        count = min(batch_size, len(outside))
        chosen = np.argpartition(scores, len(scores)-count)[-count:]
        selected[outside[chosen]] = True
    return dict(converged=False, indices=rows, energies=values, vectors=vectors,
                maximum_residual_cm=maximum, history=history)


def compare_block(hamiltonian, vectors, energies, selected, targets):
    """Match targeted full roots to Ritz vectors by their actual overlap."""
    rows = np.flatnonzero(selected)
    target_ids = np.flatnonzero(targets)
    if len(rows) < len(target_ids):
        return dict(complete=False, reason='Fewer basis states than targeted roots')
    h = hamiltonian[np.ix_(rows, rows)]
    values, trial = eigh(h, check_finite=False)
    projected = vectors[np.ix_(rows, target_ids)]
    overlaps = abs(projected.conj().T @ trial)**2
    full_ids, trial_ids = linear_sum_assignment(-overlaps)
    errors = abs(values[trial_ids] - energies[target_ids[full_ids]])
    tails = np.maximum(0., 1. - np.sum(abs(projected)**2, axis=0))
    return dict(complete=True, selected_states=len(rows), roots=len(target_ids),
                maximum_energy_error_cm=float(np.max(errors, initial=0.)),
                sum_squared_energy_errors_cm2=float(errors @ errors),
                maximum_omitted_full_root_weight=float(np.max(tails, initial=0.)),
                minimum_matched_overlap=float(np.min(overlaps[full_ids, trial_ids], initial=1.)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compute-host', required=True)
    parser.add_argument('--ceiling-cm', type=float, required=True)
    parser.add_argument('--padding-cm', type=float, nargs='+', required=True)
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--graph-selected', action='store_true',
        help='Evaluate only admitted columns with the general selected-polyad solver')
    parser.add_argument('--residual-tolerance-cm', type=float, default=1e-5)
    parser.add_argument('--resume-roots',type=Path)
    parser.add_argument('--seed-reference-support',action='store_true')
    parser.add_argument('--additions-per-iteration',type=int,default=32)
    parser.add_argument('--selection-workspace-mib',type=float,default=512.)
    args = parser.parse_args()
    if args.additions_per_iteration<1 or not np.isfinite(args.selection_workspace_mib) or args.selection_workspace_mib<=0:
        raise ValueError('Positive selection batch size and workspace required')
    if args.graph_selected and not args.adaptive:
        raise ValueError('Graph selection requires the adaptive comparison')
    if socket.gethostname() != args.compute_host or args.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if not np.isfinite(args.ceiling_cm) or args.ceiling_cm <= 0 or any(not np.isfinite(p) or p < 0 for p in args.padding_cm):
        raise ValueError('Positive finite ceiling and nonnegative finite paddings required')
    started = time.monotonic()
    resumed=None;resume_digest=None
    if args.resume_roots is not None:
        from requalify_cascade import sha
        resume_digest=sha(args.resume_roots)
        with np.load(args.resume_roots) as previous:
            resumed={key:previous[key] for key in previous.files if key.startswith('original_indices_')}
            resumed_identity=str(previous['reference_identity'])
    with np.load(args.model/'reference.npz') as ref:
        if resumed is not None and resumed_identity!=str(ref['identity']):
            raise ValueError('Warm-start roots belong to a different immutable reference')
        states = ref['states']; frequencies = ref['frequencies_cm']
        harmonic = states @ frequencies
        energies = ref['energies_cm']
        origin = float(ref['zero_point_cm'] - frequencies.sum()/2)
        target = (energies >= -1e-9) & (energies <= args.ceiling_cm)
        results = []
        for padding in args.padding_cm:
            keep = harmonic <= args.ceiling_cm + padding
            results.append(dict(padding_cm=padding, selected_states=int(keep.sum()),
                                full_roots=int(target.sum()), blocks=[]))
        adaptive_blocks = []; selected_archive = {}
        for k,ix,h,c in reference_blocks(ref,origin,target):
            if not np.any(target[ix]):
                continue
            if np.max(abs(h.imag), initial=0.) <= 1e-12:
                h = np.ascontiguousarray(h.real)
            for record in results:
                keep = harmonic[ix] <= args.ceiling_cm + record['padding_cm']
                comparison = compare_block(h, c, energies[ix]+origin, keep, target[ix])
                record['blocks'].append(dict(block=k, full_states=len(ix), **comparison))
            if args.adaptive:
                nroots = int(target[ix].sum())
                initial = seed_target_roots(h, harmonic[ix] <= args.ceiling_cm + max(args.padding_cm), nroots)
                if resumed is not None and f'original_indices_{k}' in resumed:
                    previous_indices=resumed[f'original_indices_{k}']
                    if not np.all(np.isin(previous_indices,ix)):
                        raise ValueError('Warm-start occupations belong to a different reference block')
                    initial|=np.isin(ix,previous_indices)
                if args.seed_reference_support:initial=seed_reference_support(initial,c,target[ix])
                selection_started = time.monotonic()
                if args.graph_selected:
                    from matrix_trinity.selected_polyad import solve_selected_polyad
                    occupations = [tuple(map(int, s)) for s in states[ix]]
                    lookup = {s:i for i,s in enumerate(occupations)}
                    def diagonal(s):
                        i = lookup[s]; return h[i,i]
                    def connections(s):
                        j = lookup[s]; column = h[:,j]
                        return {occupations[i]:column[i] for i in np.flatnonzero(column)
                                if i != j}
                    solved = solve_selected_polyad([occupations[i] for i in np.flatnonzero(initial)],
                        diagonal, connections, nroots, residual_tolerance_cm=args.residual_tolerance_cm,
                        additions_per_iteration=args.additions_per_iteration,
                        maximum_workspace_bytes=int(args.selection_workspace_mib*1024**2),
                        observer=lambda row:print(json.dumps(dict(adaptive_iteration=dict(block=k,**row))),flush=True))
                    reduced = dict(indices=np.array([lookup[tuple(s)] for s in solved['states']]),
                        energies=solved['energies_cm'], vectors=solved['coefficients'],
                        converged=solved['converged'], maximum_residual_cm=float(max(solved['residuals_cm'])),
                        history=solved['history'])
                    selected_archive[f'original_indices_{k}'] = ix[reduced['indices']]
                    selected_archive[f'coefficients_{k}'] = reduced['vectors']
                    selected_archive[f'energies_cm_{k}'] = reduced['energies']-origin
                else:
                    reduced = residual_selected_roots(h, initial, nroots,
                        tolerance_cm=args.residual_tolerance_cm)
                selection_seconds = time.monotonic()-selection_started
                rows = reduced['indices']; trial = reduced['vectors']
                full_ids = np.flatnonzero(target[ix])
                overlaps = abs(c[np.ix_(rows, full_ids)].conj().T @ trial)**2
                old, new = linear_sum_assignment(-overlaps)
                errors = abs(reduced['energies'][new] - energies[ix[full_ids[old]]] - origin)
                record = dict(block=k, full_states=len(ix), selected_states=len(rows), roots=nroots,
                    converged=reduced['converged'], maximum_residual_cm=reduced['maximum_residual_cm'],
                    maximum_energy_error_cm=float(np.max(errors, initial=0.)),
                    minimum_matched_overlap=float(np.min(overlaps[old, new], initial=1.)),
                    selection_seconds=selection_seconds,
                    history=reduced['history'])
                adaptive_blocks.append(record)
                print(json.dumps(dict(adaptive_block=record)), flush=True)
            h = c = None
        for record in results:
            blocks = record['blocks']
            record['complete'] = all(b['complete'] for b in blocks)
            if record['complete']:
                record.update(
                    maximum_energy_error_cm=max(b['maximum_energy_error_cm'] for b in blocks),
                    rms_energy_error_cm=float(np.sqrt(sum(b['sum_squared_energy_errors_cm2'] for b in blocks)/int(target.sum()))),
                    maximum_omitted_full_root_weight=max(b['maximum_omitted_full_root_weight'] for b in blocks),
                    minimum_matched_overlap=min(b['minimum_matched_overlap'] for b in blocks))
            print(json.dumps({k:v for k,v in record.items() if k != 'blocks'}), flush=True)
        report = dict(host=socket.gethostname(), reference_identity=str(ref['identity']),
                      full_states=len(states), ceiling_cm=args.ceiling_cm,
                      comparisons=results, elapsed_s=time.monotonic()-started,
                      scope='Finite-reference Ritz-space diagnostic; moments and production cascade unmodified')
        report['warm_start']=dict(reference_support=args.seed_reference_support,initial_seed_omitted_norm=.01,
            additions_per_iteration=args.additions_per_iteration,
            selection_workspace_mib=args.selection_workspace_mib,
            archive=str(args.resume_roots) if args.resume_roots is not None else None,sha256=resume_digest)
        if args.resume_roots is not None and sha(args.resume_roots)!=resume_digest:
            raise ValueError('Warm-start archive changed during selection')
        if args.adaptive:
            if sum(b['roots'] for b in adaptive_blocks)!=int(target.sum()):
                raise ValueError('Targeted root inventory is incomplete')
            report['adaptive'] = dict(blocks=adaptive_blocks,
                selected_states=sum(b['selected_states'] for b in adaptive_blocks),
                targeted_roots=int(target.sum()),
                converged=all(b['converged'] for b in adaptive_blocks),
                maximum_residual_cm=max(b['maximum_residual_cm'] for b in adaptive_blocks),
                maximum_energy_error_cm=max(b['maximum_energy_error_cm'] for b in adaptive_blocks),
                selection_seconds=sum(b['selection_seconds'] for b in adaptive_blocks))
            print(json.dumps({k:v for k,v in report['adaptive'].items() if k != 'blocks'}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.pending.json')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(args.output)
    if args.graph_selected:
        selected_archive['reference_identity'] = np.array(report['reference_identity'])
        selected_archive['scope'] = np.array('Selected targeted roots; transition moments not qualified')
        np.savez_compressed(args.output.with_suffix('.roots.npz'), **selected_archive)


if __name__ == '__main__':
    with threadpool_limits(limits=16):
        main()
