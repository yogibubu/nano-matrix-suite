"""Compare saved PDVCI bases by the campaign's existing overlap assignment.

No Hamiltonian is recomputed. This is a finite-basis frequency/root control,
not a molecular-intensity certificate.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.rovibrational_protocol import ACCEPTANCE_V1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--refinement',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--targets',type=int,nargs='+',default=[0,1,4,5,6])
    a=parser.parse_args()
    host=require_compute_host()
    ids=[json.loads((p/'source_identity.json').read_text()) for p in (a.baseline,a.refinement)]
    for key in ('model_sha256','field_sha256'):
        if ids[0].get(key)!=ids[1].get(key):
            raise ValueError('Cannot compare different molecular operators or block bases: '+key)
    files=[p/'pdvci_states.pkl' for p in (a.baseline,a.refinement)]
    old,new=[pickle.loads(p.read_bytes()) for p in files]
    if ids[0]['block_basis_sha256']==ids[1]['block_basis_sha256']:
        lookup={row:i for i,row in enumerate(new.states)}
        if any(row not in lookup for row in old.states):
            raise ValueError('Refinement does not contain the complete saved baseline')
        rows=np.array([lookup[row] for row in old.states])
        projected=new.approximate_wavefunctions[rows]
    else:
        # Reuse the existing exact pruned-product tensor transform, with
        # rectangular local overlaps in place of quadrature function tables.
        from matrix_trinity.native_tensor_projection import evaluate_pruned_product
        blocks=[pickle.loads((p.parent/'block_operators.pkl').read_bytes())
                for p in (a.baseline,a.refinement)]
        parents=[b.get('natural_identity',{}).get('parent_block_basis_sha256',i['block_basis_sha256'])
                 for b,i in zip(blocks,ids)]
        if parents[0]!=parents[1]:
            raise ValueError('Natural contractions have different parent operators')
        transforms=[b.get('natural_transforms',tuple(np.eye(len(e)) for e in b['block_energies_cm']))
                    for b in blocks]
        tables=[v.conj().T@u for u,v in zip(*transforms)]
        expanded=evaluate_pruned_product(np.array(new.states),tables,new.approximate_wavefunctions)
        shape=tuple(u.shape[1] for u in transforms[0])
        projected=expanded[np.ravel_multi_index(np.array(old.states).T,shape)]
    if any(i<0 or i>=len(old.energies_cm) for i in a.targets):
        raise ValueError('Target root outside saved baseline')
    overlap=old.approximate_wavefunctions[:,a.targets].conj().T@projected
    ii,jj=linear_sum_assignment(-abs(overlap)**2)
    assigned=jj[np.argsort(ii)]
    origins=[r.energies_cm-r.energies_cm[0] for r in (old,new)]
    lines=[]
    for i,j in zip(a.targets,assigned):
        lines.append(dict(baseline_root=i,refinement_root=int(j),
            baseline_origin_cm=float(origins[0][i]),refinement_origin_cm=float(origins[1][j]),
            frequency_change_cm=float(origins[1][j]-origins[0][i]),
            squared_overlap=float(abs(overlap[a.targets.index(i),j])**2)))
    vectors=new.approximate_wavefunctions[:,assigned]
    if np.max(abs(vectors.imag))<1e-14:
        vectors=vectors.real
    h=np.load(a.refinement/'source_hamiltonian.npy',mmap_mode='r')
    residual=np.linalg.norm(h@vectors-vectors*new.energies_cm[assigned],axis=0)
    report=dict(host=host,method='PDVCI',baseline_configurations=len(old.states),
        refinement_configurations=len(new.states),same_molecular_operator=True,
        checkpoint_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
        identities=ids,targets=lines,finite_candidate_eigen_residuals_cm=residual.tolist(),
        frequency_control_passed=all(abs(r['frequency_change_cm'])<=ACCEPTANCE_V1['frequency_cm'] for r in lines),
        root_tracking_passed=all(r['squared_overlap']>=ACCEPTANCE_V1['minimum_root_overlap'] for r in lines),
        physical_dipole_control_completed=False,molecular_intensity_accepted=False,
        scope='basis/root control only; residuals are within the finite candidate projection')
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
