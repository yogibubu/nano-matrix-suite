"""Reuse PDVCI state-averaged natural modals on saved correlated block roots."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.mcscf import natural_modal_chart_from_states
from matrix_pdvci.symmetry import ProductSymmetry
from matrix_trinity.polyspherical_kinetic import contract_modal_product_blocks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks',type=Path,required=True)
    parser.add_argument('--seed',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--levels',type=int,nargs='+',default=[8,12,16])
    parser.add_argument('--roots',type=int,default=8)
    a=parser.parse_args()
    host=require_compute_host()
    a.output.mkdir(parents=True,exist_ok=True)
    parent_file=a.blocks/'block_operators.pkl'
    seed_file=a.seed/'pdvci_states.pkl'
    parent=pickle.loads(parent_file.read_bytes())
    seed=pickle.loads(seed_file.read_bytes())
    dims=tuple(len(e) for e in parent['block_energies_cm'])
    if not 1<=a.roots<=len(seed.energies_cm) or any(not 1<=n<=min(dims) for n in a.levels):
        raise ValueError('saved root and natural dimension limits required')
    identity=dict(parent_block_basis_sha256=hashlib.sha256(parent_file.read_bytes()).hexdigest(),
                  seed_checkpoint_sha256=hashlib.sha256(seed_file.read_bytes()).hexdigest(),
                  roots=list(range(a.roots)),weights=[1/a.roots]*a.roots,
                  owner='matrix_pdvci.mcscf.natural_modal_chart_from_states')
    seed_id=json.loads((a.seed/'source_identity.json').read_text())
    if seed_id['block_basis_sha256']!=identity['parent_block_basis_sha256']:
        raise ValueError('saved roots and parent block operator differ')
    identity_file=a.output/'input_identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text())!=identity:
        raise ValueError('preserve previous natural modal seed identity')
    identity_file.write_text(json.dumps(identity,indent=2)+'\n')
    characters=tuple(tuple((int(c),) for c in t) for t in parent['block_characters'])
    symmetry=ProductSymmetry(characters)
    checkpoint=a.output/'natural_basis.pkl'
    if checkpoint.exists():
        transforms=pickle.loads(checkpoint.read_bytes())
    else:
        transforms=natural_modal_chart_from_states(seed.approximate_wavefunctions[:,:a.roots],
            dims,dims,weights=np.ones(a.roots)/a.roots,symmetry=symmetry,
            occupations=np.array(seed.states))[0]
        transforms=tuple(np.real_if_close(u) for u in transforms)
        temporary=checkpoint.with_suffix('.tmp')
        temporary.write_bytes(pickle.dumps(transforms,protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(checkpoint)
    for n in a.levels:
        output=a.output/f'L{n}'
        output.mkdir(exist_ok=True)
        target=output/'block_operators.pkl'
        if target.exists():
            print('RESUMED_NATURAL_BLOCKS',n,flush=True)
            continue
        local=[];energies=[];labels=[]
        for u,e,c in zip(transforms,parent['block_energies_cm'],parent['block_characters']):
            v=u[:,:n]
            diagonal=np.real(np.einsum('ia,i,ia->a',v.conj(),np.asarray(e),v))
            order=np.argsort(diagonal,kind='stable')
            local.append(v[:,order]);energies.append(diagonal[order]-diagonal.min())
            labels.append(np.asarray(c)[:n][order])
        operators={}
        for name,terms in parent['operators'].items():
            operators[name]=contract_modal_product_blocks(terms,dims,
                tuple((i,) for i in range(len(dims))),local)
        record=dict(parent,operators=operators,
            block_vectors=[u@v for u,v in zip(parent['block_vectors'],local)],
            block_energies_cm=energies,block_characters=labels,
            natural_transforms=local,natural_identity=identity,
            input_identity=dict(identity,natural_levels=n),
            modal_energy_role='conditional Hamiltonian expectation; complete products, no energy pruning')
        temporary=target.with_suffix('.tmp')
        temporary.write_bytes(pickle.dumps(record,protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(target)
        (output/'natural_identity.json').write_text(json.dumps(dict(identity,
            host=host,natural_levels=n,finite_product_size=n**len(dims)),indent=2)+'\n')
        print('PREPARED_NATURAL_BLOCKS',n,n**len(dims),flush=True)


if __name__=='__main__':
    main()
