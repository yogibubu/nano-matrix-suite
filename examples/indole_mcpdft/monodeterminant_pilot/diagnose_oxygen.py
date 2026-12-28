"""Read-only derivative/grid diagnostic on the retained unconverged O state."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,lib
from spin_pbe_scf import make_eval_xc


def main():
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    mol=lib.chkfile.load_mol(str(args.checkpoint))
    mol.verbose=0
    stored=lib.chkfile.load(str(args.checkpoint),'scf')
    rows=[]
    for level in [4,5]:
        mf=dft.UKS(mol)
        mf.xc='HF'
        mf.define_xc_(make_eval_xc(.2,.8,1.),xctype='GGA',hyb=.2)
        mf.grids.level=level
        mf.mo_coeff,mf.mo_occ=stored['mo_coeff'],stored['mo_occ']
        dm=mf.make_rdm1()
        fock=mf.get_hcore()+mf.get_veff(dm=dm)
        gradient=mf.get_grad(mf.mo_coeff,mf.mo_occ,fock)
        blocks=[]
        for s in [0,1]:
            occ=np.flatnonzero(mf.mo_occ[s]>0)
            vir=np.flatnonzero(mf.mo_occ[s]==0)
            block=mf.mo_coeff[s][:,vir].T@fock[s]@mf.mo_coeff[s][:,occ]
            blocks.append((s,occ,vir,block))
        s,occ,vir,block=max(blocks,key=lambda b:np.max(abs(b[3])))
        av,oi=np.unravel_index(np.argmax(abs(block)),block.shape)
        a,i=vir[av],occ[oi]
        derivative=[]
        for step in [1e-3,1e-4]:
            energy=[]
            for sign in [1,-1]:
                coeff=np.array(mf.mo_coeff).copy()
                old_i,old_a=coeff[s,:,i].copy(),coeff[s,:,a].copy()
                angle=sign*step
                coeff[s,:,i]=np.cos(angle)*old_i+np.sin(angle)*old_a
                coeff[s,:,a]=-np.sin(angle)*old_i+np.cos(angle)*old_a
                varied=mf.make_rdm1(coeff,mf.mo_occ)
                energy.append(float(mf.energy_tot(dm=varied)))
            derivative.append(dict(step=step,numerical=(energy[0]-energy[1])/(2*step),
                                   analytic=float(2*block[av,oi])))
        rows.append(dict(grid_level=level,energy_hartree=float(mf.energy_tot(dm=dm)),
                         orbital_gradient_norm=float(np.linalg.norm(gradient)),
                         orbital_pair=dict(spin=s,occupied=int(i),virtual=int(a)),
                         energy_derivative_checks=derivative))
    result=dict(host=platform.node(),rows=rows,
                scope='Fixed checkpoint only: no SCF, no changed convergence criterion and no production grid substitution.')
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
