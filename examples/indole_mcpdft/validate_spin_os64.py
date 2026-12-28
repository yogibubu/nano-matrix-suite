"""User-requested 0.64 on-top antiparallel coefficient on frozen indole.

Exchange and CAS parallel stay 0.20; CAS antiparallel becomes 0.36.
No CASSCF optimization, new fitting, or identification with a standard DH.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import gto,lib,mcpdft,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import otfnal
from spin_channels_and_published_pbe import sha,EV


def describe(energy):
    energy=np.asarray(energy)
    gaps=(energy-energy[0])*EV
    return dict(energies_hartree=energy.tolist(),Lb_ev=float(gaps[1]),La_ev=float(gaps[2]),gap_ev=float(gaps[2]-gaps[1]))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    priorfile=args.root/'spin_20_30_jun/result.json'
    spinfile=args.root/'spin_pbe_controls_jun/result.json'
    scanfile=args.root/'independent_spin_scaling_jun/result.json'
    prior=json.loads(priorfile.read_text());spin=json.loads(spinfile.read_text());scan=json.loads(scanfile.read_text())
    reference=args.root/'mc25_basis_active/junccpvtz';wavefile=reference/'wavefunction.npz'
    assert sha(wavefile)==prior['request']['reference_sha256']
    assert prior['max_native_recombination_error_hartree']<1e-8
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),reference_sha256=sha(wavefile),
                 prior_sha256=sha(priorfile),spin_sha256=sha(spinfile),scan_sha256=sha(scanfile),
                 user_prescription=dict(exchange=.2,CAS_parallel=.2,CAS_antiparallel=.36,on_top_exchange=.8,on_top_parallel=.8,on_top_antiparallel=.64),
                 basis='jun-cc-pVTZ',ncas=9,nelecas=10,weights=[1/3]*3,grid_level=4,pyscf_version=pyscf.__version__,
                 orbital_optimization=False,parameter_fitting=False)
    identity=args.output/'request.json'
    if identity.exists():assert json.loads(identity.read_text())==request
    else:identity.write_text(json.dumps(request,indent=2))
    if (args.output/'result.json').exists():print('Qualified 0.64 result retained');return
    kos=np.array([r['opposite_spin_cumulant_interaction_hartree'] for r in spin['spin_interaction_diagnostics']])
    css=np.array([r['PBE_parallel'] for r in scan['on_top_channels']])
    cos=np.array([r['PBE_antiparallel'] for r in scan['on_top_channels']])
    baseline=np.array(prior['selected_point']['energies_hartree'])
    predicted=baseline+.06*(kos-cos)
    data=np.load(wavefile)
    mol=gto.M(atom='\n'.join((args.root/'indole_published.xyz').read_text().splitlines()[2:]),unit='Angstrom',
              basis={e:parse_gaussian.load(str(args.root/'basis/jun-cc-pvtz.gbs'),e) for e in ['C','N','H']},
              charge=0,spin=0,max_memory=64000,verbose=4,output=str(args.output/'native.log'))
    mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'),'scf'));mf.converged=True
    # Independent native evaluation with uniform 0.64 on-top correlation;
    # restore 0.80 in the parallel channel and 0.36 in CAS antiparallel.
    fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=.64)
    model=mcpdft.CASSCF(mf,fnal,9,10,grids_level=4).state_average_([1/3]*3)
    model.mo_coeff,model.mo_energy=data['mo_coeff'].copy(),data['mo_energy'].copy()
    model.ci=list(data['ci'].copy());model.e_mcscf=data['energies'].copy();model.e_cas=data['e_cas'].copy()
    model.fcisolver.e_states=data['energies'].copy();model.converged=True
    model.compute_pdft_energy_(dump_chk=False)
    independently=np.asarray(model.e_states)+.16*(kos+css)
    np.testing.assert_allclose(independently,predicted,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
    assert sha(wavefile)==request['reference_sha256']
    target=prior['request']['targets']
    rows=[]
    for label,energies in [('on_top_OS_0.70',baseline),('on_top_OS_0.64',independently)]:
        d=describe(energies);diff=np.array([d['Lb_ev']-target['Lb_ev'],d['La_ev']-target['La_ev']])
        rows.append(dict(label=label,**d,errors_ev=diff.tolist(),RMS_ev=float(np.sqrt(np.mean(diff**2)))))
    result=dict(request=request,host=platform.node(),rows=rows,reference=target,native_functional=fnal,
                max_native_recombination_error_hartree=float(np.max(abs(independently-predicted))),
                limitation='Frozen state-specific energies; same different-geometry DFT/MRCI contextual target. Not CMS/L-PDFT eigenvalues or a derived double-hybrid functional.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
