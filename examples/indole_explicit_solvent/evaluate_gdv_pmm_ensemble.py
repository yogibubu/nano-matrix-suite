#!/usr/bin/env python3
"""One isolated-solute APOC-PMM cache, then CYPHER centroid corrections.

The electronic reference and cached absolute PMM values do not depend on cluster
labels, their count, selected representatives or accurate centroid energies.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from matrix_apoc.pmm import load_pmm_reference, evaluate_pmm_ensemble, assign_pmm_roots
from matrix_cypher.electronic_ensemble import anchor_cached_electronic_values
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters
from matrix_link.electronic_pmm import export_gdv_pmm_reference

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM_GDV = .529177210903
MODEL = 'isolated-solute-common-reference-pmm.v2'


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    p.add_argument('--vacuum-checkpoint', type=Path, required=True)
    p.add_argument('--gdv', required=True)
    args = p.parse_args(); root = args.run_directory
    plan = json.loads((root/'control_plan.json').read_text())
    with np.load(root/'membership.npz', allow_pickle=False) as z:
        labels, replica, representative, frame_ids = (z[k] for k in (
            'labels', 'replica_indices', 'representative_indices', 'frame_ids'))
    reference_file = root/'reference_isolated'/'reference.npz'
    if not reference_file.exists():
        export_gdv_pmm_reference(args.vacuum_checkpoint, root/'reference_isolated',
            np.empty(0), np.empty((0, 3)), gdv_executable=args.gdv)
    reference = load_pmm_reference(reference_file)
    if len(reference.point_charges_electron) or np.any(reference.reference_atomic_potential_hartree_per_electron):
        raise ValueError('the common isolated-solute reference must have no solvent field')
    reference_digest = hashlib.sha256(reference_file.read_bytes()).hexdigest()
    triplet = tip3p_fb_parameters().charges_e
    sources = {str(r): hashlib.sha256((root/'frames'/f'replica_{r}.npz').read_bytes()).hexdigest()
               for r in np.unique(replica)}
    identity = dict(model=MODEL, isolated_reference_sha256=reference_digest,
                    trajectory_arrays_sha256=sources, charges_e=triplet.tolist(),
                    frame_ids_sha256=hashlib.sha256(frame_ids.tobytes()).hexdigest(),
                    md_angstrom_to_bohr=ANGSTROM_TO_BOHR,
                    gdv_bohr_to_angstrom=BOHR_TO_ANGSTROM_GDV)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = root/'results'; out.mkdir(exist_ok=True)
    cache = out/'pmm_absolute.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z['identity_sha256']) != fingerprint or not np.array_equal(z['frame_ids'], frame_ids):
                raise ValueError('existing absolute PMM cache differs; preserve it')
            absolute = z['absolute_energies_ev'].copy()
            character = z['character_overlaps'].copy()
        print('Reusing the cluster-independent absolute PMM cache.', flush=True)
    else:
        absolute = np.empty((len(labels), len(reference.excitation_energies_hartree)))
        eigenvectors = np.empty((len(labels), absolute.shape[1], absolute.shape[1]))
        character = np.empty(len(labels))
        for r in np.unique(replica):
            selected = np.flatnonzero(replica == r)
            with np.load(root/'frames'/f'replica_{r}.npz', allow_pickle=False) as z:
                frames = z['frames_bohr']/(ANGSTROM_TO_BOHR*BOHR_TO_ANGSTROM_GDV)
            np.testing.assert_allclose(frames[:, :16],
                np.broadcast_to(reference.coordinates_bohr, frames[:, :16].shape), atol=1e-7, rtol=0)
            bath = frames[:, 16:]; q = np.tile(triplet, bath.shape[1]//3)
            batch = evaluate_pmm_ensemble(reference, bath, q)
            for i, index in enumerate(selected):
                vectors = batch['eigenvectors'][i]
                order = assign_pmm_roots(vectors)
                absolute[index] = batch['excitation_energies_hartree'][i, order]*HARTREE_TO_EV
                eigenvectors[index] = vectors[:, order]
                character[index] = min(abs(vectors[j, order[j]]) for j in [0, 1])
            print(f'Absolute PMM cache: replica {r}, {len(selected)} frames.', flush=True)
        atomic_npz(cache, absolute_energies_ev=absolute, eigenvectors=eigenvectors,
                   character_overlaps=character, frame_ids=frame_ids,
                   identity_sha256=np.array(fingerprint), model=np.array(MODEL))
        (out/'pmm_absolute_identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    # The cache stage above never reads the partition or accurate centroid data.
    vacuum_ev = reference.excitation_energies_hartree[[1, 0]]*HARTREE_TO_EV
    anchors = []; anchor_hashes = {}
    for k in range(len(representative)):
        tag = f'C{k+1:03d}'; path = root/'references'/tag/'reference.npz'
        accurate = load_pmm_reference(path)
        anchors.append(accurate.excitation_energies_hartree[[1, 0]]*HARTREE_TO_EV)
        anchor_hashes[tag] = hashlib.sha256(path.read_bytes()).hexdigest()
    anchors = np.array(anchors)
    reduced = anchor_cached_electronic_values(absolute[:, [1, 0]], labels, representative, anchors)
    rows = []
    for k, rep in enumerate(representative):
        members = np.flatnonzero(labels == k); tag = f'C{k+1:03d}'
        row = dict(cluster=tag, frames=len(members), population=float(reduced['cluster_populations'][k]),
                   representative_correction_max_ev=float(abs(reduced['fluctuations'][rep]).max()),
                   minimum_character_overlap=float(character[members].min()))
        for state, col in [('Lb', 0), ('La', 1)]:
            values = reduced['fluctuations'][members, col]
            row.update({f'{state}_TDA_centroid_excitation_ev': float(anchors[k, col]),
                f'{state}_PMM_centroid_excitation_ev': float(reduced['centroid_pmm_values'][k, col]),
                f'{state}_representative_shift_ev': float(anchors[k, col]-vacuum_ev[col]),
                f'{state}_mean_fluctuation_ev': float(reduced['cluster_mean_fluctuations'][k, col]),
                f'{state}_fluctuation_sd_ev': float(reduced['cluster_standard_deviations'][k, col]),
                f'{state}_corrected_shift_ev': float(reduced['cluster_means'][k, col]-vacuum_ev[col]),
                f'{state}_fluctuation_min_ev': float(values.min()),
                f'{state}_fluctuation_max_ev': float(values.max())})
        rows.append(row); print(json.dumps(row), flush=True)
    atomic_npz(out/'ensemble.npz', frame_labels=labels, replica_indices=replica,
               energies_ev=reduced['values'], fluctuations_ev=reduced['fluctuations'],
               absolute_pmm_energies_ev=absolute, character_overlaps=character,
               model=np.array(MODEL), pmm_cache_identity_sha256=np.array(fingerprint))
    summary = dict(owner='APOC', reduction_owner='CYPHER', backend_owner='LINK',
        protocol_id=plan['protocol_id'], application_protocol_id='apoc-common-reference-pmm.v2',
        model=MODEL, electronic_reference='isolated solute', isolated_reference_sha256=reference_digest,
        pmm_cache_identity_sha256=fingerprint, cache_depends_on_clustering=False,
        correction_definition='E_TDA(centroid)+E_PMM(member)-E_PMM(centroid)',
        frames=len(labels), clusters=rows, accurate_centroid_sha256=anchor_hashes,
        approximation='one fixed isolated-solute orbital/root space; atomic Mulliken potential projection',
        representative_shift_ev=dict(zip(['Lb', 'La'], (reduced['centroid_only_mean']-vacuum_ev).tolist())),
        full_ensemble_shift_ev=dict(zip(['Lb', 'La'], (reduced['corrected_mean']-vacuum_ev).tolist())),
        mean_fluctuation_ev=dict(zip(['Lb', 'La'], (reduced['corrected_mean']-reduced['centroid_only_mean']).tolist())),
        replica_mean_shift_ev={str(r): dict(zip(['Lb', 'La'],
            (reduced['values'][replica == r].mean(axis=0)-vacuum_ev).tolist())) for r in np.unique(replica)},
        direct_control_status='pending', sampled_controls_are_not_full_electronic_certification=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (out/'clusters.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k != 'clusters'}), flush=True)


if __name__ == '__main__': main()
