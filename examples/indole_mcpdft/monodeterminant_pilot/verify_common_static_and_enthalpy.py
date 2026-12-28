"""Validate the common-state occupation law and fixed-SS DH enthalpy fit."""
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
    p=argparse.ArgumentParser()
    for arg in ['research','indole','benchmark','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    common_file=args.research/'common_static_occupation_law/result.json';law=read(common_file)
    selected=next(f for f in law['fits'] if f['kind']=='bounded_law');b=selected['indole_excluded_from_fit']['common_coefficient']
    prior=read(args.indole/'spin_20_30_jun/result.json');spin=read(args.indole/'spin_pbe_controls_jun/result.json');channels=read(args.indole/'independent_spin_scaling_jun/result.json')
    reference=args.indole/'mc25_basis_active/junccpvtz';wavefile=reference/'wavefunction.npz';data=np.load(wavefile)
    assert sha(wavefile)==prior['request']['reference_sha256']
    from pyscf import gto
    from pyscf.gto.basis import parse_gaussian
    mol=gto.M(atom='\n'.join((args.indole/'indole_published.xyz').read_text().splitlines()[2:]),unit='Angstrom',
        basis={e:parse_gaussian.load(str(args.indole/'basis/jun-cc-pvtz.gbs'),e) for e in ['C','N','H']},
        spin=0,max_memory=64000,verbose=4,output=str(args.output/'indole_common_native.log'))
    mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'),'scf'));mf.converged=True
    fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=1-b)
    model=mcpdft.CASSCF(mf,fnal,9,10,grids_level=4).state_average_([1/3]*3)
    model.mo_coeff,model.mo_energy=data['mo_coeff'].copy(),data['mo_energy'].copy();model.ci=list(data['ci'].copy())
    model.e_mcscf=data['energies'].copy();model.e_cas=data['e_cas'].copy();model.fcisolver.e_states=data['energies'].copy();model.converged=True
    model.compute_pdft_energy_(dump_chk=False)
    kos=np.array([r['opposite_spin_cumulant_interaction_hartree'] for r in spin['spin_interaction_diagnostics']])
    css=np.array([r['PBE_parallel'] for r in channels['on_top_channels']]);cos=np.array([r['PBE_antiparallel'] for r in channels['on_top_channels']])
    independently=np.asarray(model.e_states)+(b-.2)*(kos+css)
    expected=np.array(prior['native_average_energies_hartree'])+(b-.2)*(kos-cos)
    np.testing.assert_allclose(independently,expected,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
    assert sha(wavefile)==prior['request']['reference_sha256']
    checks=[dict(model='MC_common_indole',coefficient=b,error_hartree=float(np.max(abs(independently-expected))))]
    enthalpy_file=args.benchmark/'dh_opposite_enthalpy_fit/result.json';fit=read(enthalpy_file);old=read(args.benchmark/'dh_20_36_3f12/result.json')
    for f in fit['fits'][:2]:
        b=f['MP2_antiparallel']
        for name in ['H2O','N2']:
            record=old['points'][name];chk=args.benchmark/'g2_1_3f12_extended'/name/'PBE20_C100/scf.chk'
            assert sha(chk)==record['source_checkpoint_sha256']
            mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000
            mol.output=str(args.output/('DH_'+f['label']+'_'+name+'.log'));mol.stdout=open(mol.output,'w')
            mf=dft.RKS(mol);mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;mf.grids.level=4;mf.xc='HF'
            mf.define_xc_(make_eval_xc(.2,.8,1-b),xctype='GGA',hyb=.2);dm=mf.make_rdm1()
            native=float(mf.energy_tot(dm=dm))+.2*record['MP2_ss']+b*record['MP2_os']
            expected=record['PBE20_energy_hartree']+.2*(record['MP2_ss']-record['PBE_ss'])+b*(record['MP2_os']-record['PBE_os'])
            np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8);assert sha(chk)==record['source_checkpoint_sha256']
            checks.append(dict(model='DH_enthalpy_'+f['label'],state=name,error_hartree=float(abs(native-expected))))
    output=dict(status='PASS',driver_sha256=sha(Path(__file__)),common_law_sha256=sha(common_file),enthalpy_fit_sha256=sha(enthalpy_file),host=platform.node(),
                checks=checks,max_error_hartree=max(c['error_hartree'] for c in checks),orbital_optimization=False)
    (args.output/'native_validation.json').write_text(json.dumps(output,indent=2));print(json.dumps(output),flush=True)


if __name__=='__main__':main()
