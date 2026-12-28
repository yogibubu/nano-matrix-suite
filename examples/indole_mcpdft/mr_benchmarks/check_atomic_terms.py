"""Read-only S^2 and L^2 term diagnostics from frozen atomic CASSCF files."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import fci,lib
from pyscf.mcscf.addons import _make_rdm12_on_mo

L2={'Be':(0,2),'C':(2,6),'Nplus':(2,6),'N':(0,6),'Oplus':(0,6),'O':(2,6)}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    results=[]
    algebra_errors=[]
    for resultfile in sorted(args.root.glob('*/*/*/result.json')):
        folder=resultfile.parent;data=json.loads(resultfile.read_text())
        mol=lib.chkfile.load_mol(str(folder/'scf.chk'))
        wave=np.load(folder/'wavefunction.npz')
        ncas=data['ncas'];nelec=tuple(data['nelecas']);ncore=1
        c=wave['mo_coeff'][:,:ncore+ncas]
        d1,d2=fci.direct_spin1.make_rdm12(wave['ci'],ncas,nelec)
        full1,full2=_make_rdm12_on_mo(d1,d2,ncore,ncas,ncore+ncas)
        a=mol.intor('int1e_cg_irxp',comp=3)
        np.testing.assert_allclose(a+a.transpose(0,2,1),0,rtol=0,atol=1e-10)
        sinv=np.linalg.inv(mol.intor('int1e_ovlp'))
        one=-sum(x@sinv@x for x in a)
        angular=np.array(['spdfghi'.index(label[2][-1]) for label in mol.ao_labels(fmt=False)])
        exact=mol.intor('int1e_ovlp')*(angular*(angular+1))[None,:]
        np.testing.assert_allclose(one,exact,rtol=0,atol=1e-8)
        algebra_errors.append(float(np.max(abs(one-exact))))
        projected=np.einsum('ip,xij,jq->xpq',c,a,c)
        value=float(np.einsum('pq,qp->',c.T@one@c,full1)-np.einsum('xpq,xrs,pqrs->',projected,projected,full2))
        atom=folder.parent.parent.name;term=folder.name
        expected=L2[atom][0 if term=='ground' else 1]
        results.append(dict(atom=atom,ncas=ncas,state=term,L2=value,expected_L2=expected,deviation=value-expected,spin_square=data['spin_square']))
    (args.root/'angular_operator_checks.json').write_text(json.dumps(dict(max_L2_one_electron_algebra_error=max(algebra_errors),status='PASS'),indent=2))
    (args.root/'term_diagnostics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
