"""Independent MO-sum MP2 checks and native DFA reconstruction for HF33 MOs."""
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
    source=args.root/'result.json';result=json.loads(source.read_text())
    assert result['status']=='PASS' and len(result['rows'])==55
    checks=[]
    for name in ['N','H2O','N2']:
        point=result['points'][name];chk=args.root/name/'scf.chk'
        assert sha(chk)==point['checkpoint_sha256']
        mol=lib.chkfile.load_mol(str(chk));mol.verbose=0
        stored=lib.chkfile.load(str(chk),'scf');mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(stored);mf.converged=True;mf.grids.level=4
        dm=mf.make_rdm1();vj,k=mf.get_jk(mol,dm)
        xhf=float(-.5*np.einsum('sij,sji->',k,dm)) if mol.spin else float(-.25*np.einsum('ij,ji->',k,dm))
        ex=float((mf._numint.nr_uks if mol.spin else mf._numint.nr_rks)(mol,mf.grids,'GGA_X_PBE',dm)[1])
        # HF energy contains full exchange; replace 67% by PBEx and add PBEc.
        parent=float(mf.to_hf().energy_tot(dm=dm))-.67*xhf+.67*ex+point['PBE_ss']+point['PBE_os']
        np.testing.assert_allclose(parent,point['parent_HF33_fullPBEc_energy'],rtol=0,atol=1e-8)
        final=parent-.33*point['PBE_ss']+.33*point['MP2_ss']
        np.testing.assert_allclose(final,point['energy_hartree'],rtol=0,atol=1e-8)
        row=dict(species=name,spin_2Ms=mol.spin,independent_final_error_hartree=abs(final-point['energy_hartree']))
        if not mol.spin:
            c=stored['mo_coeff'];e=stored['mo_energy'];occ=stored['mo_occ']>0
            eo,ev=e[occ],e[~occ]
            integrals=ao2mo.general(mol,(c[:,occ],c[:,~occ],c[:,occ],c[:,~occ]),compact=False).reshape(len(eo),len(ev),len(eo),len(ev))
            denom=eo[:,None,None,None]+eo[None,None,:,None]-ev[None,:,None,None]-ev[None,None,None,:]
            amplitude=integrals/denom
            os=float(np.einsum('iajb,iajb->',integrals,amplitude));ss=os-float(np.einsum('iajb,ibja->',amplitude,integrals))
            np.testing.assert_allclose([ss,os],[point['MP2_ss'],point['MP2_os']],rtol=0,atol=1e-9)
            row['independent_MP2_max_error_hartree']=max(abs(ss-point['MP2_ss']),abs(os-point['MP2_os']))
        assert sha(chk)==point['checkpoint_sha256'];row['checkpoint_unchanged']=True;checks.append(row)
    out=dict(status='PASS',driver_sha256=sha(Path(__file__)),source_sha256=sha(source),host=platform.node(),checks=checks)
    (args.root/'independent_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()
