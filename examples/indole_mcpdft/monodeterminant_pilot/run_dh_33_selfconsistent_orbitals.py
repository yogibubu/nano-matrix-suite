"""Rebuild the parent full-PBEc hybrid orbitals at HF33, then evaluate DH33/0.

Generating SCF: 33% HF + 67% PBEx + full PBEc.
Final energy: parent SCF - .33 PBEss + .33 MP2ss; MP2os coefficient zero.
Previous HF50 checkpoints are only initial guesses and remain immutable.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
import pyscf
from pyscf import dft,lib,mp
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha,HA_KCAL

XC='0.33*HF+0.67*GGA_X_PBE,GGA_C_PBE'


def read(path):return json.loads(path.read_text())


def statistics(error):
    return dict(n=len(error),MAE_kcal_mol=float(np.mean(abs(error))),RMSE_kcal_mol=float(np.sqrt(np.mean(error**2))),
                bias_kcal_mol=float(np.mean(error)),max_abs_kcal_mol=float(max(abs(error))))


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    standard_folder=args.benchmark/'standard_pbe0_dh_control'
    old=read(standard_folder/'result.json');old_checks=read(standard_folder/'independent_checks.json')
    assert old_checks['status']=='PASS'
    source=read(args.benchmark/'g2_1_3f12_extended/result.json')
    assert old['request']['source_result_sha256']==sha(args.benchmark/'g2_1_3f12_extended/result.json')
    frozen_file=args.benchmark/'dh_33_zero_opposite/result.json';frozen=read(frozen_file);assert frozen['status']=='PASS'
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),functional_helper_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                 standard50_sha256=sha(standard_folder/'result.json'),thermochemistry_sha256=sha(args.benchmark/'g2_1_3f12_extended/result.json'),
                 frozen33_sha256=sha(frozen_file),SCF_xc=XC,HF_exchange=.33,MP2_parallel=.33,MP2_antiparallel=0.,
                 PBE_exchange=.67,PBE_parallel=.67,PBE_antiparallel=1.,generating_PBE_parallel=1.,generating_PBE_antiparallel=1.,
                 orbital_optimization=True,geometry_optimization=False,parameter_fitting=False,basis=source['request']['basis'],
                 grid_level=4,SCF_tolerance=1e-10,max_scf_cycles=100,threads=8,frozen_core=0,pyscf_version=pyscf.__version__,
                 previous_procedure_qualified=old_checks['status'],orbital_policy='New full-PBE-correlation HF33 hybrid orbitals; stored HF50 orbitals only as initial guesses')
    identity=args.output/'request.json'
    if identity.exists():assert read(identity)==request
    else:identity.write_text(json.dumps(request,indent=2)+'\n')
    points={};failed=[]
    for name,prior in old['points'].items():
        folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
        resultfile=folder/'result.json';chk=folder/'scf.chk';seed_chk=standard_folder/name/'scf.chk'
        assert sha(seed_chk)==prior['checkpoint_sha256']
        if resultfile.exists():
            record=read(resultfile);assert record['converged'] and sha(chk)==record['checkpoint_sha256']
            points[name]=record;continue
        if (folder/'unconverged.json').exists():failed.append(name);continue
        mol=lib.chkfile.load_mol(str(seed_chk));mol.max_memory=16000
        mol.output=str(folder/'native.log');mol.stdout=open(mol.output,'a');mol.verbose=4
        reference=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        reference.__dict__.update(lib.chkfile.load(str(seed_chk),'scf'));reference.converged=True;reference.grids.level=4;reference.xc=old['request']['xc']
        np.testing.assert_allclose(reference.energy_tot(dm=reference.make_rdm1()),prior['SCF_energy_hartree'],rtol=0,atol=1e-8)
        seed=reference.make_rdm1()
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc=XC;mf.conv_tol=1e-10;mf.max_cycle=100;mf.grids.level=4;mf.chkfile=str(chk)
        scf_record=folder/'scf_qualified.json'
        if chk.exists():
            reference.__dict__.update(lib.chkfile.load(str(chk),'scf'));seed=reference.make_rdm1()
        if scf_record.exists():
            scf_data=read(scf_record);assert sha(chk)==scf_data['checkpoint_sha256']
            mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;energy=scf_data['energy_hartree']
            np.testing.assert_allclose(mf.energy_tot(dm=mf.make_rdm1()),energy,rtol=0,atol=1e-8)
        else:
            energy=float(mf.kernel(dm0=seed))
            if not mf.converged:
                (folder/'unconverged.json').write_text(json.dumps(dict(name=name,status='Unconverged; checkpoint retained and excluded',last_energy=energy),indent=2))
                failed.append(name);print('UNQUALIFIED SCF',name,flush=True);continue
            scf_record.write_text(json.dumps(dict(energy_hartree=energy,checkpoint_sha256=sha(chk)),indent=2))
        dm=mf.make_rdm1();s=mf.get_ovlp();f=mf.get_fock(dm=dm)
        residual=max(np.linalg.norm(x@y@s-s@y@x) for x,y in zip(f,dm)) if mol.spin else np.linalg.norm(f@dm@s-s@dm@f)
        assert residual<1e-4,(name,residual)
        count=float(np.einsum('ij,ji->',dm.sum(axis=0) if mol.spin else dm,s));np.testing.assert_allclose(count,mol.nelectron,rtol=0,atol=1e-7)
        gaps=[float(np.min(e[o==0])-np.max(e[o>0])) for e,o in (zip(mf.mo_energy,mf.mo_occ) if mol.spin else [(mf.mo_energy,mf.mo_occ)]) if np.any(o==0) and np.any(o>0)]
        assert min(gaps)>1e-8,(name,gaps)
        spin_dm=dm if mol.spin else np.stack([dm/2,dm/2]);ni=mf._numint
        make_rho,_,_=ni._gen_rho_evaluator(mol,spin_dm,hermi=1,with_lapl=False)
        css=ec=0.
        for ao,mask,weights,coords in ni.block_loop(mol,mf.grids,mol.nao_nr(),1,2000):
            rho=np.asarray([make_rho(i,ao,mask,'GGA') for i in range(2)]);empty=np.zeros_like(rho[0])
            c=dft.libxc.eval_xc('GGA_C_PBE',rho,spin=1,deriv=0)[0]
            ss=rho[0,0]*dft.libxc.eval_xc('GGA_C_PBE',(rho[0],empty),spin=1,deriv=0)[0]
            ss+=rho[1,0]*dft.libxc.eval_xc('GGA_C_PBE',(empty,rho[1]),spin=1,deriv=0)[0]
            ec+=float(weights@(rho[:,0].sum(axis=0)*c));css+=float(weights@ss)
        native_c=float((ni.nr_uks if mol.spin else ni.nr_rks)(mol,mf.grids,'GGA_C_PBE',dm)[1])
        np.testing.assert_allclose(ec,native_c,rtol=0,atol=1e-9)
        weighted=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        weighted.__dict__.update(lib.chkfile.load(str(chk),'scf'));weighted.converged=True;weighted.grids=mf.grids;weighted.xc='HF'
        weighted.define_xc_(make_eval_xc(.33,.67,1.),xctype='GGA',hyb=.33)
        dfa=float(weighted.energy_tot(dm=dm));np.testing.assert_allclose(dfa,energy-.33*css,rtol=0,atol=1e-8)
        coefficients=np.asarray(mf.mo_coeff).copy();eigenvalues=np.asarray(mf.mo_energy).copy()
        perturbation=mp.MP2(mf);perturbation.max_memory=16000;perturbation.kernel()
        ss=float(perturbation.e_corr_ss);os=float(perturbation.e_corr_os)
        np.testing.assert_allclose(ss+os,perturbation.e_corr,rtol=0,atol=1e-10)
        final=dfa+.33*ss
        np.testing.assert_array_equal(mf.mo_coeff,coefficients);np.testing.assert_array_equal(mf.mo_energy,eigenvalues)
        assert sha(seed_chk)==prior['checkpoint_sha256']
        record=dict(name=name,converged=True,parent_HF33_fullPBEc_energy=energy,energy_hartree=final,
                    PBE_ss=css,PBE_os=ec-css,MP2_ss=ss,MP2_os=os,MP2_os_weight=0.,
                    native_DFA_error_hartree=abs(dfa-energy+.33*css),electrons=count,fock_commutator_norm=float(residual),
                    spin_2Ms=mol.spin,spin_square=float(mf.spin_square()[0]) if mol.spin else 0.,
                    minimum_gap_hartree=min(gaps),checkpoint_sha256=sha(chk),seed_checkpoint_sha256=sha(seed_chk))
        resultfile.write_text(json.dumps(record,indent=2)+'\n');points[name]=record
        print('HF33 ORBITALS AND MP2 COMPLETE',name,final,flush=True)
    rows=[];missing=[];records=source['request']['geometry_and_thermochemistry_records']
    for oldrow in old['rows']:
        name=oldrow['molecule'];d=records[name];elements=re.findall(r'[A-Z][a-z]?',d['symbols'])
        if any(e not in points for e in elements+[name]):missing.append(name);continue
        atom_h=sum(records[e]['enthalpy'] for e in elements)
        correction=d['ZPE']+d['thermal correction']-sum(records[e]['thermal correction'] for e in elements)
        de=(sum(points[e]['energy_hartree'] for e in elements)-points[name]['energy_hartree'])*HA_KCAL
        parent_de=(sum(points[e]['parent_HF33_fullPBEc_energy'] for e in elements)-points[name]['parent_HF33_fullPBEc_energy'])*HA_KCAL
        hf=atom_h-de+correction;parent_hf=atom_h-parent_de+correction
        error=hf-d['enthalpy'];np.testing.assert_allclose(error,-(de-oldrow['reference_atomization_kcal_mol']),rtol=0,atol=1e-9)
        rows.append(dict(molecule=name,DeltaHf=hf,error_kcal_mol=error,parent_hybrid_error_kcal_mol=parent_hf-d['enthalpy']))
    result=dict(request=request,host=platform.node(),status='PASS' if not missing else 'INCOMPLETE',points=points,rows=rows,
                failed_scf=failed,missing_molecules=missing,statistics=statistics(np.array([r['error_kcal_mol'] for r in rows])) if rows else None,
                parent_hybrid_statistics=statistics(np.array([r['parent_hybrid_error_kcal_mol'] for r in rows])) if rows else None,
                prior_frozen50_orbitals_statistics=frozen['statistics'],
                limitation='New canonical HF33/full-PBEc generating orbitals and recalculated conventional MP2. Final spin-scaled DFA differs from the orbital-generating hybrid; only the parent hybrid orbitals are self-consistent. No orbital-response, geometry or external-validation claim.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result['status'],result['statistics'],flush=True)


if __name__=='__main__':main()
