"""Certify full finite-operator identity and the resolved-prefix path bound."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from verify_cascade_probabilities import load_acquired, model_columns, reference_columns
from matrix_trinity.mode_blocks import VibrationalModePartition


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','partition','occupation-diagonal','verified-probabilities','reference-export','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();z=np.load(a.inputs/'reference.npz');states=z['states']
    partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    q=np.load(a.occupation_diagonal)
    new,energies,mechanics,_,_=model_columns(z,partition,bridge_ratio=0.,harmonic_quadratic=np.diag(q['quadratic_cm']))
    old=reference_columns(z);acquired,_=load_acquired(a.inputs,z)
    report=json.loads(a.verified_probabilities.read_text());probabilities=report['probabilities']
    preparation=json.loads((a.inputs/'results/q3/preparation.json').read_text())
    for name in ('field','dipole'):
        actual=hashlib.sha256((a.inputs/f'inputs/{name}.npz').read_bytes()).hexdigest()
        if actual!=preparation[f'reference_{name}_sha256']:raise ValueError('field/property provenance mismatch')
    predicted=states@q['linear_cm']+np.einsum('ni,ij,nj->n',states,q['quadratic_cm'],states)
    diagonal_error=float(max(abs(predicted-z['deperturbed_cm'])))
    harmonic_shift=np.sum(states[:,partition.harmonic_modes]*(states[:,partition.harmonic_modes]-1)*np.diag(q['quadratic_cm'])[list(partition.harmonic_modes)],axis=1)
    if mechanics['omitted_edges'] or max(abs(harmonic_shift))>1e-12 or diagonal_error>1e-8:
        raise ValueError('full finite Hamiltonian identity not established')
    if probabilities['verified_sources']!=len(acquired) or probabilities['missing_transition_rows']:
        raise ValueError('all acquired probability columns required')
    if max(probabilities['maximum_branching_L1'])>1e-8 or max(probabilities['maximum_rate_L1'])>1e-8:
        raise ValueError('probability replay exceeds the finite-operator identity tolerance')
    if sum(row['new_downward_channels'] for row in probabilities['source_rows']):
        raise ValueError('downward graph changed; path bound requires a separate ordering audit')
    carrier=np.asarray(preparation['carrier_modes_one_based'])-1
    lookup={tuple(s):i for i,s in enumerate(states)}
    rows=[lookup[tuple(np.eye(states.shape[1],dtype=int)[k])] for k in carrier]
    with np.load(a.inputs/'inputs/dipole.npz') as dipole:weights=np.sum(dipole['D1'][:,carrier]**2,axis=0)
    def population(columns):
        x=np.asarray(abs(columns[rows,:]).power(2).T@weights).ravel();return x/x.sum()
    initial_old=population(old);initial_new=population(new)
    with np.load(a.reference_export) as saved:
        np.testing.assert_allclose(initial_old,saved['initial_population'],atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(z['energies_cm'],saved['energies_cm'],atol=1e-10,rtol=0)
    tv=float(abs(initial_new-initial_old).sum()/2)
    bound=(len(states)-1)*max(probabilities['maximum_branching_L1'])/2+tv
    certificate=dict(states=len(states),reference_resonance_matrices_retained=int(z['block_count']),
        retained_intergroup_edges=mechanics['retained_bridges'],omitted_accepted_edges=mechanics['omitted_edges'],
        full_diagonal_max_error_cm=diagonal_error,harmonic_self_ladder_max_error_cm=float(max(abs(harmonic_shift))),
        eigenvector_max_coefficient_error=float(abs(new-old).max()),initial_population_total_variation=tv,
        resolved_prefix_path_total_variation_bound=bound,
        path_bound_assumptions='Same finite acyclic downward graph; all acquired columns verified; unacquired sources are the same absorbing boundaries; at most states-1 emissions per path.',
        operator_identity_scope='All 3507 states: diagonal checked on every primitive state, every saved accepted resonance edge retained, full effective dipole unchanged. This proves equality of the finite effective model also for unacquired transitions, without assigning numerical reference rates to missing sources.',
        limitation='The original unresolved first-hit probability remains explicit; no missing rate was acquired or imputed.',
        new_electronic_jobs=0,new_property_acquisitions=0,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (a.inputs/'reference.npz',a.partition,a.occupation_diagonal,a.verified_probabilities,a.reference_export,Path(__file__))})
    a.output.write_text(json.dumps(certificate,indent=2)+'\n');print(json.dumps(certificate,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
