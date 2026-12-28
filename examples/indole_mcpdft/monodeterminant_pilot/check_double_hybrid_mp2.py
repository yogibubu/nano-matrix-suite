"""Independent occupied/virtual MO sum for closed-shell MP2 spin energies."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import ao2mo,lib
from run_g2_subset import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    results=[]
    for name in ['H2O','N2']:
        chk=args.previous/name/'PBE20_C100/scf.chk'
        mol=lib.chkfile.load_mol(str(chk));scf=lib.chkfile.load(str(chk),'scf')
        c=scf['mo_coeff'];e=scf['mo_energy'];occ=scf['mo_occ']>0
        co,cv=c[:,occ],c[:,~occ];eo,ev=e[occ],e[~occ]
        integrals=ao2mo.general(mol,(co,cv,co,cv),compact=False).reshape(len(eo),len(ev),len(eo),len(ev))
        denominator=eo[:,None,None,None]+eo[None,None,:,None]-ev[None,:,None,None]-ev[None,None,None,:]
        amplitudes=integrals/denominator
        os=float(np.einsum('iajb,iajb->',integrals,amplitudes))
        ss=os-float(np.einsum('iajb,ibja->',amplitudes,integrals))
        point=json.loads((args.output/name/'result.json').read_text())
        np.testing.assert_allclose([ss,os],[point['MP2_ss'],point['MP2_os']],rtol=0,atol=1e-9)
        results.append(dict(name=name,direct_ss=ss,direct_os=os,max_error_hartree=max(abs(ss-point['MP2_ss']),abs(os-point['MP2_os']))))
    h=json.loads((args.output/'H/result.json').read_text())
    np.testing.assert_allclose([h['MP2_ss'],h['MP2_os']],0,rtol=0,atol=1e-12)
    result=dict(driver_sha256=sha(Path(__file__)),status='PASS',closed_shell_independent_MO_sum=results,one_electron_MP2_zero=True)
    (args.output/'independent_mp2_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
