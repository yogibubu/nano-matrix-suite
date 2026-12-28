"""Independent DFA assembly and MP2 MO sums for the standard reference control."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import ao2mo,dft,lib
from run_g2_subset import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    checks=[]
    for name in ['N','H2O','N2']:
        folder=args.root/name;point=json.loads((folder/'result.json').read_text());chk=folder/'scf.chk'
        assert sha(chk)==point['checkpoint_sha256']
        mol=lib.chkfile.load_mol(str(chk));stored=lib.chkfile.load(str(chk),'scf')
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(stored);mf.converged=True;mf.grids.level=4
        dm=mf.make_rdm1();vj,k=mf.get_jk(mol,dm)
        xhf=-.5*np.einsum('sij,sji->',k,dm) if mol.spin else -.25*np.einsum('ij,ji->',k,dm)
        ex=(mf._numint.nr_uks if mol.spin else mf._numint.nr_rks)(mol,mf.grids,'GGA_X_PBE',dm)[1]
        ec=(mf._numint.nr_uks if mol.spin else mf._numint.nr_rks)(mol,mf.grids,'GGA_C_PBE',dm)[1]
        base=float(mf.to_hf().energy_tot(dm=dm))-.5*xhf+.5*ex+.875*ec
        np.testing.assert_allclose(base,point['SCF_energy_hartree'],rtol=0,atol=1e-8)
        row=dict(species=name,independent_DFA_error_hartree=float(abs(base-point['SCF_energy_hartree'])))
        if not mol.spin:
            c=stored['mo_coeff'];e=stored['mo_energy'];occ=stored['mo_occ']>0
            eo,ev=e[occ],e[~occ]
            integrals=ao2mo.general(mol,(c[:,occ],c[:,~occ],c[:,occ],c[:,~occ]),compact=False).reshape(len(eo),len(ev),len(eo),len(ev))
            denom=eo[:,None,None,None]+eo[None,None,:,None]-ev[None,:,None,None]-ev[None,None,None,:]
            amplitude=integrals/denom
            os=float(np.einsum('iajb,iajb->',integrals,amplitude));ss=os-float(np.einsum('iajb,ibja->',amplitude,integrals))
            np.testing.assert_allclose([ss,os],[point['MP2_ss'],point['MP2_os']],rtol=0,atol=1e-9)
            row['independent_MP2_max_error_hartree']=max(abs(ss-point['MP2_ss']),abs(os-point['MP2_os']))
        assert sha(chk)==point['checkpoint_sha256'];checks.append(row)
    output=dict(status='PASS',driver_sha256=sha(Path(__file__)),checks=checks)
    (args.root/'independent_checks.json').write_text(json.dumps(output,indent=2));print(json.dumps(output),flush=True)


if __name__=='__main__':main()
