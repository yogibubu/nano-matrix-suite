"""Small independent TDA-H20 and adjoint-budget qualification controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft,gto,lib
from verify_mc_pbe_gradients import host_check,make_reference
import mc_pbe_gradients as owner
from resume_indole_gradient_response import configure_response_iterations

H20='0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE'


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();host_check();lib.num_threads(1)
    a.output.mkdir(exist_ok=True,parents=True)
    def tda_point(displacement,gradient=False):
        mol=gto.M(atom=[('H',(0.,0.,0.)),('H',(0.,0.,1.4+displacement))],unit='Bohr',basis='sto-3g',verbose=0)
        mf=dft.RKS(mol);mf.xc=H20;mf.grids.level=4;mf.conv_tol=1e-12;mf.kernel();assert mf.converged
        td=mf.TDA();td.nstates=1;td.conv_tol=1e-10;td.kernel();assert all(td.converged)
        x,y=td.xy[0];matrix,_=td.get_ab();exact=np.linalg.eigvalsh(matrix.reshape(x.size,x.size))[0]
        assert abs(float(td.e[0])-exact)<1e-10
        vind,_=td.gen_vind();residual=float(np.linalg.norm(vind(x.ravel()[None])[0]-td.e[0]*x.ravel()))
        assert residual<1e-9 and abs(2*np.vdot(x,x).real-1)<1e-9
        value=float(mf.e_tot+td.e[0])
        return value,td.nuc_grad_method().kernel(state=1) if gradient else None,residual
    _,grad,residual=tda_point(0.,True)
    step=1e-4;plus=tda_point(step)[0];minus=tda_point(-step)[0]
    error=abs((plus-minus)/(2*step)-grad[1,2]);assert error<1e-5
    mol=gto.M(atom='H 0 0 0; H 0 0 .76',basis='cc-pvdz',verbose=0)
    model=make_reference(mol,a.output/'MC_reference')
    before=owner.energy_and_gradient(model,0)
    originals=configure_response_iterations(owner,240,a.output/'response_vectors')
    after=owner.energy_and_gradient(model,0)
    warm=owner.energy_and_gradient(model,0)
    warm_error=float(np.max(abs(warm[1]-after[1])))
    assert warm_error<1e-9 and abs(warm[0]-after[0])<1e-10
    for name,parent in originals.items():setattr(owner,name,parent)
    difference=float(np.max(abs(before[1]-after[1])))
    assert abs(before[0]-after[0])<1e-10 and difference<1e-9
    result=dict(status='PASS',scope='Small independent implementation controls, not indole spectra',TDA_H20_dense_matrix_energy_check=True,TDA_H20_eigen_residual=residual,TDA_H20_nuclear_derivative_error_hartree_per_bohr=error,MC_budget_extension_energy_difference_hartree=abs(before[0]-after[0]),MC_budget_extension_gradient_difference_hartree_per_bohr=difference,MC_response_budget=240,MC_checkpoint_restart_gradient_difference=warm_error)
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
