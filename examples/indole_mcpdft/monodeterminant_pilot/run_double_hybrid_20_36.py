"""User-approved 20/36 spin-component DH on frozen full-correlation PBE20 MOs.

E = E(PBE20/fullC)-.20 C_PBE_ss-.36 C_PBE_os+.20 E_MP2_ss+.36 E_MP2_os.
These are post-SCF energies on the preceding hybrid orbitals, not weighted-C
SCF orbitals. Preserve all original checkpoints. No fitting or orbital update.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import dft,lib,mp
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha,HA_KCAL


def main():
    p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    source=json.loads((args.previous/'result.json').read_text())
    assert len(source['statistics_common_molecules'])==55
    params=source['request']['models']['PBE20_C100']
    assert params['exchange']==.2 and params['parallel']==params['antiparallel']==1.
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),functional_helper_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                 source_result_sha256=sha(args.previous/'result.json'),basis=source['request']['basis'],
                 HF_exchange=.2,PBE_exchange=.8,PBE_parallel=.8,PBE_antiparallel=.64,MP2_parallel=.2,MP2_antiparallel=.36,
                 orbital_source='Frozen previous PBE20_C100 orbitals and Kohn-Sham eigenvalues, explicitly selected by user',
                 orbital_optimization=False,parameter_fitting=False,grid_level=4,pyscf_version=pyscf.__version__,threads=8,
                 MP2='Conventional all-electron RMP2/UMP2 on stored canonical RKS/UKS orbitals; no frozen core or density fitting')
    identity=args.output/'request.json'
    if identity.exists():assert json.loads(identity.read_text())==request
    else:identity.write_text(json.dumps(request,indent=2))
    points={}
    for name,old in source['scf_results']['PBE20_C100'].items():
        folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
        pointfile=folder/'result.json'
        chk=args.previous/name/'PBE20_C100/scf.chk'
        assert sha(chk)==old['checkpoint_sha256']
        if pointfile.exists():
            point=json.loads(pointfile.read_text());assert point['source_checkpoint_sha256']==sha(chk);points[name]=point;continue
        mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000;mol.verbose=4
        mol.output=str(folder/'native.log');mol.stdout=open(mol.output,'w')
        stored=lib.chkfile.load(str(chk),'scf')
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(stored);mf.converged=True;mf.xc=params['native'];mf.grids.level=4
        dm=mf.make_rdm1();mos=np.asarray(mf.mo_coeff).copy();eigenvalues=np.asarray(mf.mo_energy).copy()
        recomputed=float(mf.energy_tot(dm=dm))
        np.testing.assert_allclose(recomputed,old['energy_hartree'],rtol=0,atol=1e-8)
        gaps=[]
        for energies,occ in zip(mf.mo_energy,mf.mo_occ) if mol.spin else [(mf.mo_energy,mf.mo_occ)]:
            if np.any(occ>0) and np.any(occ==0):gaps.append(float(np.min(energies[occ==0])-np.max(energies[occ>0])))
        assert min(gaps)>1e-8,(name,'Nonpositive occupied-virtual gap',gaps)
        spin_dm=dm if mol.spin else np.stack([dm/2,dm/2])
        ni=mf._numint
        make_rho,nset,nao=ni._gen_rho_evaluator(mol,spin_dm,hermi=1,with_lapl=False)
        total=parallel=0.
        for ao,mask,weights,coords in ni.block_loop(mol,mf.grids,mol.nao_nr(),1,2000):
            rho=np.asarray([make_rho(i,ao,mask,'GGA') for i in range(2)])
            empty=np.zeros_like(rho[0])
            exc=dft.libxc.eval_xc('GGA_C_PBE',rho,spin=1,deriv=0)[0]
            ss=rho[0,0]*dft.libxc.eval_xc('GGA_C_PBE',(rho[0],empty),spin=1,deriv=0)[0]
            ss+=rho[1,0]*dft.libxc.eval_xc('GGA_C_PBE',(empty,rho[1]),spin=1,deriv=0)[0]
            total+=float(weights@(rho[:,0].sum(axis=0)*exc));parallel+=float(weights@ss)
        opposite=total-parallel
        base=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        base.__dict__.update(stored);base.converged=True;base.grids.level=4;base.xc='HF'
        base.define_xc_(make_eval_xc(.2,.8,.64),xctype='GGA',hyb=.2)
        weighted=float(base.energy_tot(dm=dm))
        expected=recomputed-.2*parallel-.36*opposite
        np.testing.assert_allclose(weighted,expected,rtol=0,atol=1e-8)
        perturbation=mp.MP2(mf)
        perturbation.max_memory=16000
        perturbation.kernel()
        mp_ss=float(perturbation.e_corr_ss);mp_os=float(perturbation.e_corr_os)
        np.testing.assert_allclose(mp_ss+mp_os,perturbation.e_corr,rtol=0,atol=1e-10)
        energy=weighted+.2*mp_ss+.36*mp_os
        assert np.isfinite(energy)
        np.testing.assert_array_equal(mf.mo_coeff,mos);np.testing.assert_array_equal(mf.mo_energy,eigenvalues)
        assert sha(chk)==old['checkpoint_sha256']
        point=dict(name=name,energy_hartree=energy,PBE20_energy_hartree=recomputed,PBE_ss=parallel,PBE_os=opposite,
                   MP2_ss=mp_ss,MP2_os=mp_os,weighted_DFT_energy_hartree=weighted,weighted_DFT_check_error_hartree=abs(weighted-expected),
                   min_orbital_gap_hartree=min(gaps),source_checkpoint_sha256=sha(chk),spin_2Ms=mol.spin,qualified=True)
        pointfile.write_text(json.dumps(point,indent=2));points[name]=point
        print('DH COMPLETE',name,energy,flush=True)
    rows=[]
    import re
    for oldrow in source['atomization_rows']:
        name=oldrow['molecule'];record=source['request']['geometry_and_thermochemistry_records'][name]
        elements=re.findall(r'[A-Z][a-z]?',record['symbols'])
        value=(sum(points[e]['energy_hartree'] for e in elements)-points[name]['energy_hartree'])*HA_KCAL
        rows.append(dict(molecule=name,atomization_kcal_mol=value,reference_atomization_kcal_mol=oldrow['reference_atomization_kcal_mol'],
                         error_kcal_mol=value-oldrow['reference_atomization_kcal_mol'],PBE20_error_kcal_mol=oldrow['PBE20_C100']['error_kcal_mol']))
    errors=np.asarray([r['error_kcal_mol'] for r in rows])
    stats=dict(MAE_kcal_mol=float(np.mean(abs(errors))),RMSE_kcal_mol=float(np.sqrt(np.mean(errors**2))),bias_kcal_mol=float(np.mean(errors)),max_absolute_error_kcal_mol=float(np.max(abs(errors))))
    result=dict(request=request,host=platform.node(),points=points,atomization_rows=rows,statistics=stats,
                limitation='Post-SCF spin-component model on the approved PBE20/full-correlation orbitals. Not standard PBE0-DH/1DH; fixed geometry electronic atomizations, nonrelativistic all-electron. No orbital-response or gradient qualification.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print('DH BENCHMARK COMPLETE',json.dumps(stats),flush=True)


if __name__=='__main__':main()
