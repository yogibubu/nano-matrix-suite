"""Validate published C1 RasOrb representations before basis projection.

Molcas ordering: center, angular momentum, magnetic component, radial shell.
Magnetic components ascend in the native PySCF real-harmonic convention.
The representation is qualified against the full published MO metric.
The production basis remains jun; jul is used only to read published orbitals.
"""
import argparse
import json
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
from pyscf import gto, lib


def load_c1_rasorb(path):
    text=Path(path).read_text()
    info=[line.split() for line in text.split('#INFO')[1].split('#')[0].splitlines()
          if line.strip() and not line.startswith('*')]
    nsym=int(info[0][1]);dimensions=list(map(int,info[1]));assert nsym==1
    blocks=re.split(r'\* ORBITAL\s+(\d+)\s+(\d+)\s*\n',text.split('#ORB')[1].split('#')[0])
    columns=[]
    for i in range(1,len(blocks),3):
        assert int(blocks[i])==1 and int(blocks[i+1])==len(columns)+1
        columns.append(np.fromstring(blocks[i+2].replace('D','E'),sep=' '))
    c=np.array(columns).T;assert c.shape==(dimensions[0],dimensions[0])
    types=''.join(line.split()[1] for line in text.split('#INDEX')[1].splitlines()
                  if line.strip() and not line.startswith('*'))
    assert len(types)==c.shape[1]
    return c,np.array(list(types))


def molcas_order(mol):
    keys=[];radials={}
    for shell in range(mol.nbas):
        atom=mol.bas_atom(shell);l=mol.bas_angular(shell)
        for contraction in range(mol.bas_nctr(shell)):
            radial=radials.get((atom,l),0);radials[atom,l]=radial+1
            for m in range(-l,l+1):
                keys.append((atom,l,m,radial))
    assert len(keys)==mol.nao_nr()
    return sorted(range(len(keys)),key=lambda i:keys[i])


def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    results={}
    basis=json.loads((args.inputs/'source_jul_basis.json').read_text())['basis']
    for name in ['pyrazine','pyridazne','pyrimidine','acetaldehyde','acetone','napthalene']:
        coords='\n'.join((args.inputs/(name+'.xyz')).read_text().splitlines()[2:])
        # Built-in PySCF Dunning tables prune free-primitive coefficients from
        # contracted columns. The span is equivalent, but the AO coefficients
        # are not transferable without this full source representation.
        mol=gto.M(atom=coords,basis=basis,
                  symmetry=False,unit='Angstrom',verbose=0)
        raw,types=load_c1_rasorb(args.inputs/(name+'.RasOrb'))
        assert raw.shape[0]==mol.nao_nr(),(name,raw.shape,mol.nao_nr())
        c=np.empty_like(raw);c[molcas_order(mol),:]=raw
        occupied=np.flatnonzero(np.isin(types,['i','2']))
        selected=c[:,occupied]
        gram=selected.T@mol.intor_symmetric('int1e_ovlp')@selected
        error=float(np.max(abs(gram-np.eye(len(occupied)))))
        results[name]=dict(source_basis_dimension=mol.nao_nr(),core=int(sum(types=='i')),
                           active=int(sum(types=='2')),core_active_orthonormality_error=error,
                           status='PASS' if error<1e-7 else 'FAIL')
        np.savez(args.output/(name+'.npz'),mo_coeff=selected,types=types[occupied])
        lib.chkfile.save_mol(mol,str(args.output/(name+'.chk')))
        print(name,results[name],flush=True)
    (args.output/'qualification.json').write_text(json.dumps(results,indent=2)+'\n')
    assert all(r['status']=='PASS' for r in results.values())


if __name__=='__main__':main()
