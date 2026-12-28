"""Independent native evaluations at fitted MC/DH weights; no optimization."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,lib,mcpdft,scf
from pyscf.mcpdft import otfnal
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('research',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    mf_file=args.research/'correlation_fit_fixed_x20/result.json';df_file=args.benchmark/'dh_correlation_fit_x20/result.json'
    mcfit=read(mf_file);dhfit=read(df_file);checks=[]
    args.output.mkdir(parents=True,exist_ok=True)
    for profile in ['4','8']:
        f=next(f for f in mcfit['profiles'][profile]['fits'] if f['scope']=='pooled_8' and len(f['free_channels'])==2)
        w=f['weights'];ss,os=w['CAS_parallel'],w['CAS_antiparallel']
        cases=[(args.research/'atomic_sfaee6_qualified'/'O'/profile/'ground',args.research/'atomic_sfaee6_qualified'/'O'/profile/'ground/scf.chk'),
               (args.research/'molecular_excitation_pilot/N2/Au',args.research/'molecular_excitation_pilot/N2/rhf.chk')]
        for folder,chk in cases:
            record=read(folder/'result.json');wavefile=folder/'wavefunction.npz'
            assert sha(wavefile)==record['wavefunction_sha256']
            original_chk_sha=sha(chk);mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000
            mol.output=str(args.output/('MC_'+profile+'_'+folder.name+'_'+folder.parent.name+'.log'));mol.stdout=open(mol.output,'w')
            mf=scf.ROHF(mol) if mol.spin else scf.RHF(mol)
            mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;data=np.load(wavefile)
            fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=1-os)
            model=mcpdft.CASSCF(mf,fnal,record['ncas'],tuple(record['nelecas']),grids_level=4)
            model.mo_coeff=data['mo_coeff'].copy();model.ci=data['ci'].copy();model.e_mcscf=record['energies_hartree']['CASSCF'];model.converged=True
            model.compute_pdft_energy_(dump_chk=False)
            independently=float(model.e_tot)+(ss-.2)*record['Kss']+(os-.2)*record['Kos']+(os-ss)*record['Css']
            expected=record['energies_hartree']['average20']+(ss-.2)*(record['Kss']-record['Css'])+(os-.2)*(record['Kos']-record['Cos'])
            np.testing.assert_allclose(independently,expected,rtol=0,atol=1e-8)
            np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(model.ci,data['ci'])
            assert sha(wavefile)==record['wavefunction_sha256'] and sha(chk)==original_chk_sha
            checks.append(dict(model='MC',profile=profile,state=str(folder),absolute_error_hartree=abs(independently-expected)))
    old=read(args.benchmark/'dh_20_36_3f12/result.json')
    for f in dhfit['fits']:
        w=f['weights']
        for name in ['N','H2O','N2']:
            point=old['points'][name];chk=args.benchmark/'g2_1_3f12_extended'/name/'PBE20_C100/scf.chk'
            assert sha(chk)==point['source_checkpoint_sha256']
            mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000
            mol.output=str(args.output/(f['label']+'_'+name+'.log'));mol.stdout=open(mol.output,'w')
            mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
            mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;mf.grids.level=4;mf.xc='HF'
            mf.define_xc_(make_eval_xc(.2,w['PBE_parallel'],w['PBE_antiparallel']),xctype='GGA',hyb=.2)
            dm=mf.make_rdm1();mo=np.asarray(mf.mo_coeff).copy()
            native=float(mf.energy_tot(dm=dm))+w['MP2_parallel']*point['MP2_ss']+w['MP2_antiparallel']*point['MP2_os']
            expected=point['PBE20_energy_hartree']+w['MP2_parallel']*(point['MP2_ss']-point['PBE_ss'])+w['MP2_antiparallel']*(point['MP2_os']-point['PBE_os'])
            np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8);np.testing.assert_array_equal(mf.mo_coeff,mo)
            assert sha(chk)==point['source_checkpoint_sha256']
            checks.append(dict(model='DH',fit=f['label'],state=name,absolute_error_hartree=abs(native-expected)))
    result=dict(status='PASS',driver_sha256=sha(Path(__file__)),mc_fit_sha256=sha(mf_file),dh_fit_sha256=sha(df_file),host=platform.node(),
                checks=checks,max_error_hartree=max(c['absolute_error_hartree'] for c in checks),orbital_or_wavefunction_update=False)
    (args.output/'native_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
