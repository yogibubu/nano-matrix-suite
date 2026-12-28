"""Independent fixed-RDM MM-charge checks for native and research MC-PDFT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import gto, lib, mcpdft, qmmm, scf
from mc_pbe_gradients import energy_and_gradient


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(2)
    mol=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='sto-3g',unit='Angstrom',verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12)
    reference=mcpdft.CASSCF(mf,'tPBE',2,2,grids_level=4)
    reference.conv_tol=1e-10;reference.kernel()
    assert reference.converged
    density=reference.make_rdm1()
    site=np.array([[3.,1.,.5]]) # bohr
    with mol.with_rinv_origin(site[0]):
        rinv=mol.intor('int1e_rinv')
    analytical=float(np.sum(mol.atom_charges()/np.linalg.norm(mol.atom_coords()-site,axis=1))-np.einsum('ij,ji->',density,rinv))
    records=[]
    for q in [-.1,0.,.1]:
        embedded=qmmm.mm_charge(scf.RHF(mol),site,[q],unit='Bohr')
        mc=mcpdft.CASSCF(embedded,'tPBE',2,2,grids_level=4)
        mc.mo_coeff=reference.mo_coeff.copy();mc.ci=reference.ci.copy()
        mc.e_mcscf=reference.e_mcscf;mc.e_cas=reference.e_cas;mc.converged=True
        native=float(mc.energy_tot()[0])
        ours=energy_and_gradient(mc,0,with_gradient=False)[0]
        np.testing.assert_allclose(mc.get_hcore()-mf.get_hcore(),-q*rinv,rtol=0,atol=1e-12)
        records.append(dict(charge=q,native=native,research=ours))
    for key in ['native','research']:
        derivative=(records[2][key]-records[0][key])/.2
        assert abs(derivative-analytical)<1e-8
        assert abs(records[2][key]+records[0][key]-2*records[1][key])<1e-9
    result=dict(status='PASS',scope='Frozen-RDM embedding propagation and complete nuclear/electronic electrostatics; not a solvent-response or indole calculation',analytical_charge_derivative_hartree=analytical,records=records,maximum_derivative_error_hartree=max(abs((records[2][key]-records[0][key])/.2-analytical) for key in ['native','research']))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
