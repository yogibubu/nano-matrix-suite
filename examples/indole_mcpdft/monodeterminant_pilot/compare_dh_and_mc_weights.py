"""Approved frozen-orbital DH 20/30 and fixed-exchange MC 30/30 controls.

No new SCF, CASSCF, MP2 amplitudes or coefficient fitting. Recombine retained
components, then check selected states through independent native functionals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
import pyscf
from pyscf import dft,gto,lib,mcpdft,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import otfnal
from spin_pbe_scf import make_eval_xc

EV=27.211386245981
HA_KCAL=627.5094740631


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def write(path,data):path.write_text(json.dumps(data,indent=2))


def stats(errors):
    errors=np.asarray(errors)
    return dict(n=len(errors),MAE=float(np.mean(abs(errors))),RMSE=float(np.sqrt(np.mean(errors**2))),
                bias=float(np.mean(errors)),maximum=float(np.max(abs(errors))))


def describe(energy,target):
    energy=np.asarray(energy);v=(energy-energy[0])*EV
    diff=np.array([v[1]-target['Lb_ev'],v[2]-target['La_ev']])
    return dict(energies_hartree=energy.tolist(),Lb_ev=float(v[1]),La_ev=float(v[2]),gap_ev=float(v[2]-v[1]),
                errors_ev=diff.tolist(),RMS_ev=float(np.sqrt(np.mean(diff**2))))


def main():
    p=argparse.ArgumentParser()
    for arg in ['dh','dh_scf','atoms','indole','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),callback_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                 source_dh_sha256=sha(args.dh/'result.json'),source_scf_sha256=sha(args.dh_scf/'result.json'),
                 source_atomic_sha256=sha(args.atoms/'result.json'),source_indole_sha256=sha(args.indole/'spin_20_30_jun/result.json'),
                 exchange=.2,DH_MP2_parallel=.2,DH_MP2_antiparallel=.3,DH_PBE_parallel=.8,DH_PBE_antiparallel=.7,
                 MC_CAS_parallel=.3,MC_CAS_antiparallel=.3,MC_on_top_parallel=.7,MC_on_top_antiparallel=.7,
                 orbital_optimization=False,parameter_fitting=False,grid_level=4,pyscf_version=pyscf.__version__,threads=8,
                 host=platform.node(),policy='Original orbitals, CI coefficients and MP2 components reused unchanged.')
    identity=args.output/'request.json'
    if identity.exists():assert read(identity)==request
    else:write(identity,request)

    dhfile=args.output/'dh20_30.json'
    if not dhfile.exists():
        old=read(args.dh/'result.json');old_scf=read(args.dh_scf/'result.json')
        assert old['request']['source_result_sha256']==sha(args.dh_scf/'result.json')
        energies={};max_error=0.
        for name,point in old['points'].items():
            value=point['PBE20_energy_hartree']+.2*(point['MP2_ss']-point['PBE_ss'])+.3*(point['MP2_os']-point['PBE_os'])
            alt=point['energy_hartree']-.06*(point['MP2_os']-point['PBE_os'])
            np.testing.assert_allclose(value,alt,rtol=0,atol=1e-10)
            energies[name]=float(value)
        checks=[]
        for name in ['H2O','N2']:
            chk=args.dh_scf/name/'PBE20_C100/scf.chk'
            assert sha(chk)==old['points'][name]['source_checkpoint_sha256']
            mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000
            mol.output=str(args.output/f'DH_{name}_native.log');mol.stdout=open(mol.output,'w')
            mf=dft.RKS(mol);assert mol.spin==0
            mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;mf.grids.level=4;mf.xc='HF'
            mf.define_xc_(make_eval_xc(.2,.8,.7),xctype='GGA',hyb=.2)
            dm=mf.make_rdm1();mos=mf.mo_coeff.copy()
            native=float(mf.energy_tot(dm=dm))+.2*old['points'][name]['MP2_ss']+.3*old['points'][name]['MP2_os']
            error=abs(native-energies[name]);max_error=max(max_error,error)
            np.testing.assert_allclose(native,energies[name],rtol=0,atol=1e-8)
            np.testing.assert_array_equal(mf.mo_coeff,mos)
            assert sha(chk)==old['points'][name]['source_checkpoint_sha256']
            checks.append(dict(name=name,native_energy_hartree=native,error_hartree=error))
        rows=[]
        for row in old['atomization_rows']:
            name=row['molecule'];symbols=old_scf['request']['geometry_and_thermochemistry_records'][name]['symbols']
            atoms=re.findall(r'[A-Z][a-z]?',symbols)
            value=(sum(energies[e] for e in atoms)-energies[name])*HA_KCAL
            rows.append(dict(molecule=name,reference_atomization_kcal_mol=row['reference_atomization_kcal_mol'],
                error_kcal_mol=value-row['reference_atomization_kcal_mol'],atomization_kcal_mol=value,
                DH20_36_error_kcal_mol=row['error_kcal_mol'],PBE20_error_kcal_mol=row['PBE20_error_kcal_mol']))
        result=dict(request=request,basis=old['request']['basis'],energies_hartree=energies,rows=rows,
                    statistics_kcal_mol=stats([r['error_kcal_mol'] for r in rows]),native_checks=checks,
                    max_native_error_hartree=max_error,source_MP2_independent_checks=read(args.dh/'independent_mp2_checks.json'))
        write(dhfile,result);print('DH20/30 COMPLETE',json.dumps(result['statistics_kcal_mol']),flush=True)

    # The native MC implementation accepts independent wavefunction exchange
    # and total cumulant-correlation weights. No spin correction is needed for
    # equal 30/30 correlation, making this a direct independent control.
    fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.3,fnal_x=.8,fnal_c=.7)
    atomicfile=args.output/'mc30_30_atoms.json'
    if not atomicfile.exists():
        old=read(args.atoms/'result.json');points={}
        for path in sorted(args.atoms.glob('*/*/*/result.json')):
            point=read(path);assert point['converged']
            base=point['energies_hartree']
            value=base['ours20_30']+.1*(point['Kss']-point['Css'])
            alt=base['average20']+.1*(point['Kss']+point['Kos']-point['Css']-point['Cos'])
            np.testing.assert_allclose(value,alt,rtol=0,atol=1e-10)
            points[str(path.parent.relative_to(args.atoms))]=dict(energy_hartree=float(value),source_sha256=sha(path))
        checks=[]
        for key in ['Be/4/excited','O/8/ground']:
            folder=args.atoms/key;record=read(folder/'result.json');wavefile=folder/'wavefunction.npz'
            assert sha(wavefile)==record['wavefunction_sha256']
            chk=folder/'scf.chk';mol=lib.chkfile.load_mol(str(chk));mol.max_memory=16000
            mol.output=str(args.output/('MC_'+key.replace('/','_')+'_native.log'));mol.stdout=open(mol.output,'w')
            mf=scf.ROHF(mol) if mol.spin else scf.RHF(mol)
            mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True
            data=np.load(wavefile)
            model=mcpdft.CASSCF(mf,fnal,record['ncas'],tuple(record['nelecas']),grids_level=4)
            model.mo_coeff=data['mo_coeff'].copy();model.ci=data['ci'].copy()
            model.e_mcscf=record['energies_hartree']['CASSCF'];model.converged=True
            model.compute_pdft_energy_(dump_chk=False)
            error=abs(float(model.e_tot)-points[key]['energy_hartree'])
            np.testing.assert_allclose(model.e_tot,points[key]['energy_hartree'],rtol=0,atol=1e-8)
            np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(model.ci,data['ci'])
            assert sha(wavefile)==record['wavefunction_sha256']
            checks.append(dict(state=key,error_hartree=error))
        rows=[]
        for row in old['rows']:
            prefix=row['atom']+'/'+str(row['ncas'])+'/'
            gap=(points[prefix+'excited']['energy_hartree']-points[prefix+'ground']['energy_hartree'])*EV
            rows.append(dict(atom=row['atom'],ncas=row['ncas'],reference_ev=row['reference_ev'],gap_ev=gap,error_ev=gap-row['reference_ev']))
        common=old['statistics_common_atoms']
        statistics={str(n):stats([r['error_ev'] for r in rows if r['ncas']==n and r['atom'] in common]) for n in [4,8]}
        result=dict(request=request,native_functional=fnal,points=points,rows=rows,statistics_ev=statistics,
                    statistics_common_atoms=common,native_checks=checks,scope='Same five common qualified gaps; Oplus CAS4 remains excluded.')
        write(atomicfile,result);print('MC30/30 ATOMS COMPLETE',json.dumps(statistics),flush=True)

    indolefile=args.output/'mc30_30_indole.json'
    if not indolefile.exists():
        prior=read(args.indole/'spin_20_30_jun/result.json')
        spin=read(args.indole/'spin_pbe_controls_jun/result.json')
        scan=read(args.indole/'independent_spin_scaling_jun/result.json')
        ref=args.indole/'mc25_basis_active/junccpvtz';wavefile=ref/'wavefunction.npz'
        assert sha(wavefile)==prior['request']['reference_sha256']
        baseline=np.asarray(prior['selected_point']['energies_hartree'])
        kss=np.array([x['same_spin_cumulant_interaction_hartree'] for x in spin['spin_interaction_diagnostics']])
        css=np.array([x['PBE_parallel'] for x in scan['on_top_channels']])
        predicted=baseline+.1*(kss-css)
        mol=gto.M(atom='\n'.join((args.indole/'indole_published.xyz').read_text().splitlines()[2:]),unit='Angstrom',
            basis={e:parse_gaussian.load(str(args.indole/'basis/jun-cc-pvtz.gbs'),e) for e in ['C','N','H']},
            charge=0,spin=0,max_memory=64000,verbose=4,output=str(args.output/'MC_indole_native.log'))
        mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(ref/'rhf.chk'),'scf'));mf.converged=True
        data=np.load(wavefile)
        model=mcpdft.CASSCF(mf,fnal,9,10,grids_level=4).state_average_([1/3]*3)
        model.mo_coeff,model.mo_energy=data['mo_coeff'].copy(),data['mo_energy'].copy()
        model.ci=list(data['ci'].copy());model.e_mcscf=data['energies'].copy();model.e_cas=data['e_cas'].copy()
        model.fcisolver.e_states=data['energies'].copy();model.converged=True
        model.compute_pdft_energy_(dump_chk=False)
        native=np.asarray(model.e_states)
        np.testing.assert_allclose(native,predicted,rtol=0,atol=1e-8)
        np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
        assert sha(wavefile)==prior['request']['reference_sha256']
        result=dict(request=request,native_functional=fnal,reference_wavefunction_sha256=sha(wavefile),
                    baseline20_30=describe(baseline,prior['request']['targets']),MC30_30=describe(native,prior['request']['targets']),
                    reference=prior['request']['targets'],max_native_error_hartree=float(np.max(abs(native-predicted))),
                    limitation='Frozen state-specific energies; same different-geometry DFT/MRCI contextual reference; not CMS/L-PDFT.')
        write(indolefile,result);print('MC30/30 INDOLE COMPLETE',json.dumps(result['MC30_30']),flush=True)


if __name__=='__main__':main()
