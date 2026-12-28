"""Determine a localized-hole response from constrained orbital relaxation.

No experimental/benchmark target enters. Three symmetry-separated CAS(8,7)
states reuse the qualified SA3 wavefunction. Odd-reflection (pi) orbitals
are frozen; sigma orbitals and CI coefficients relax. Both old and relaxed
references are evaluated by the same frozen-coefficient energy expression.
Their difference defines one spectral correction operator, not three fitted
functional coefficients. The calculation tests, rather than assumes, that
this response is dominated by the singly occupied n sector.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import fci,lib,mcscf,scf,symm

from natural_static_measure import indices
from pbe_family_bridge import state_energy
from run_atomic_sfaee import evaluate,sha

EV=27.211386245988


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    source=args.root/'pyridine_sa3_cas87';wave=source/'wavefunction.npz';data=np.load(wave)
    original=json.loads((source/'result.json').read_text());assert original['status']=='PASS' and sha(wave)==original['wavefunction_sha256']
    checkpoint=args.root/'pyridine_sa3_reference/rhf.chk';mol=lib.chkfile.load_mol(str(checkpoint))
    mol.output=str(args.output/'native.log');mol.stdout=open(mol.output,'a')
    mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(checkpoint),'scf'));mf.converged=True
    labels=symm.label_orb_symm(mol,mol.irrep_name,mol.symm_orb,data['mo_coeff'])
    frozen=np.flatnonzero(np.isin(labels,['B1','A2'])).tolist()
    active_pi=np.array([i for i in frozen if 17<=i<24]);assert len(active_pi)==6
    request=dict(driver_sha256=sha(Path(__file__)),energy_helper_sha256=sha(Path(evaluate.__code__.co_filename)),
                 source_sha256=sha(source/'result.json'),source_wavefunction_sha256=sha(wave),
                 source_RHF_checkpoint_sha256=sha(checkpoint),ncas=7,nelecas=8,states=['A1','B1','B2'],
                 frozen_orbitals_one_based=[i+1 for i in frozen],frozen_rule='All B1/A2 orbitals; pi active subspace fixed.',
                 scale=.67,power=6,shared_descriptor=original['descriptor'],shared_coefficients=original['coefficients'],
                 parameter_fitting=False,uses_target_energies=False,threads=8,grid_level=4,
                 solver='newton_casscf',SCF_repeated=False,CASSCF_tolerance=1e-8,FCI_tolerance=1e-10,max_macro_cycles=60,
                 purpose='Measure sigma-sector relaxation with identical energy expression; no blind additive perturbation correlation.')
    identity=args.output/'request.json'
    if identity.exists():
        previous=json.loads(identity.read_text())
        if previous!=request:
            a=dict(previous);b=dict(request)
            for k in ['driver_sha256','threads','solver']:a.pop(k,None);b.pop(k,None)
            assert a==b
            history=args.output/'execution_history.json'
            entries=json.loads(history.read_text()) if history.exists() else []
            entries.append(dict(previous_request=previous,new_driver_sha256=request['driver_sha256'],
                                reason='Equivalent Newton CASSCF solver; identical objective, frozen space, roots and convergence tolerances; resume checkpoint.'))
            history.write_text(json.dumps(entries,indent=2)+'\n');identity.write_text(json.dumps(request,indent=2)+'\n')
    else:identity.write_text(json.dumps(request,indent=2)+'\n')
    baselines=[];energies=[];records=[];ds=[];retained=[]
    for i,irrep in enumerate(request['states']):
        folder=args.output/irrep;folder.mkdir(exist_ok=True)
        ref=mcscf.CASSCF(mf,7,8);ref.conv_tol=1e-8;ref.max_cycle_macro=60;ref.frozen=frozen
        ref.fcisolver=fci.solver(mol,singlet=True,symm=True);ref.fcisolver.wfnsym=irrep;ref.fcisolver.conv_tol=1e-10
        ref=ref.newton();ref.conv_tol=1e-8;ref.max_cycle_macro=60
        ref.chkfile=str(folder/'casscf.chk');dest=folder/'wavefunction.npz'
        if dest.exists():
            d=np.load(dest);ref.mo_coeff=d['mo_coeff'];ref.ci=d['ci'];ref.e_tot=float(d['energy']);ref.converged=True
        else:
            mo=data['mo_coeff'].copy();ci=data['ci'][i].copy()
            if Path(ref.chkfile).exists():
                d=lib.chkfile.load(ref.chkfile,'mcscf');mo=d['mo_coeff'];ci=d.get('ci',ci)
            ref.kernel(mo,ci0=ci);assert ref.converged
            np.savez(dest,mo_coeff=ref.mo_coeff,ci=ref.ci,energy=ref.e_tot)
        ref.e_cas=ref.e_tot-ref.get_h1eff()[1]
        singular=np.linalg.svd(data['mo_coeff'][:,active_pi].T@mf.get_ovlp()@ref.mo_coeff[:,active_pi],compute_uv=False)
        np.testing.assert_allclose(singular,1,atol=1e-9,rtol=0);retained.append(singular.tolist())
        done=folder/'result.json'
        if done.exists():
            record=json.loads(done.read_text());assert record['wavefunction_sha256']==sha(dest)
        else:
            record=evaluate(mf,ref,folder);record['wavefunction_sha256']=sha(dest)
            done.write_text(json.dumps(record,indent=2)+'\n')
        baseline=json.loads((source/irrep/'result.json').read_text())
        before=state_energy(baseline,original['descriptor']);after=state_energy(record,original['descriptor'])
        np.testing.assert_allclose(before,original['operator_hartree'][i][i],atol=1e-11,rtol=0)
        baselines.append(before);energies.append(after);records.append(record)
        ds.append(indices(fci.direct_spin1.make_rdm1s(ref.ci,7,(4,4)),core=17)['I_ND'])
        print('SIGMA_RESPONSE_COMPLETE',irrep,'delta_eV',(after-before)*EV,flush=True)
    delta=(np.array(energies)-baselines)*EV
    old=(np.array(baselines)[1:]-baselines[0])*EV;new=(np.array(energies)[1:]-energies[0])*EV
    correction=np.diag(delta/EV)
    np.testing.assert_allclose(np.diag(np.array(original['operator_hartree'])+correction),energies,atol=1e-11,rtol=0)
    assert sha(wave)==request['source_wavefunction_sha256'] and sha(checkpoint)==request['source_RHF_checkpoint_sha256']
    result=dict(status='PASS',host=platform.node(),request=request,baseline_energies_hartree=baselines,
                relaxed_energies_hartree=energies,spectral_correction_operator_hartree=correction.tolist(),
                total_energy_changes_ev=delta.tolist(),baseline_excitation_ev=old.tolist(),relaxed_excitation_ev=new.tolist(),
                excitation_changes_ev=(new-old).tolist(),n_hole_lowering_ev=float(old[0]-new[0]),
                pi_spectator_change_ev=float(new[1]-old[1]),relaxed_indices=ds,frozen_pi_overlap_singular_values=retained,
                scope='Physical constrained-reference response, with common original coefficients. No external targets, no fitted strength, no changes to scale or exponent. Not yet a universal orbital correction functional.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('SIGMA_RESPONSE_VERIFIED',new.tolist(),flush=True)


if __name__=='__main__':main()
