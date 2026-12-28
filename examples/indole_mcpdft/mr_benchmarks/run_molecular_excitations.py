"""Three held-out molecular excitations from EE27, fixed published geometries.

N2: separate singlet SS-CASSCF references (6,6), Ag / Au / B2g.
H2CO: equal two-state SA-CASSCF(12,10), A1/A2, full valence.
Jun-cc-pVTZ replaces the source's jul-cc-pVTZ per the user's basis policy.
Reuse the qualified atomic/indole energy and spin-component evaluator unchanged.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import fci,gto,lib,mcscf,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcscf import avas
from run_atomic_sfaee import evaluate,sha,EV


def main():
    p=argparse.ArgumentParser();p.add_argument('basis',type=Path);p.add_argument('geometries',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),energy_helper_sha256=sha(Path(__file__).with_name('run_atomic_sfaee.py')),
                 basis='jun-cc-pVTZ',basis_sha256=sha(args.basis),geometry_sha256={n:sha(args.geometries/n) for n in ['N2.xyz','formalde.xyz']},
                 source_DOI='10.1021/acs.jpclett.0c02956',source_tables='SI S1 and S5; geometry ZIP s002',
                 original_basis='jul-cc-pVTZ',source_reference_geometry_note='SI states that its theoretical best estimates use slightly different geometries',
                 pyscf_version=pyscf.__version__,threads=8,SCF_tolerance=1e-10,CASSCF_tolerance=1e-8,max_macro_cycles=60,grid_level=4,
                 N2=dict(ncas=6,nelecas=6,roots=['Ag','Au','B2g'],state_specific=True,core_irreps={'Ag':2,'B1u':2}),
                 H2CO=dict(ncas=10,nelecas=12,roots=['A1','A2'],state_weights=[.5,.5],active_selection='Full valence AVAS at threshold 0.2; exact (12,10) count required'),
                 models=['tPBE','tPBE0','average20','ours20_30'],parameter_fitting=False)
    identity=args.output/'request.json'
    if identity.exists():assert json.loads(identity.read_text())==request
    else:identity.write_text(json.dumps(request,indent=2))
    for species,geom,sym,states in [('N2','N2.xyz','D2h',['Ag','Au','B2g']),('H2CO','formalde.xyz','C2v',['A1','A2'])]:
        parent=args.output/species;parent.mkdir(parents=True,exist_ok=True)
        ncas,nelec=(6,6) if species=='N2' else (10,12)
        mol=gto.M(atom='\n'.join((args.geometries/geom).read_text().splitlines()[2:]),unit='Angstrom',symmetry=sym,spin=0,
                  basis={e:parse_gaussian.load(str(args.basis),e) for e in (['N'] if species=='N2' else ['C','O','H'])},
                  verbose=4,max_memory=16000,output=str(parent/'native.log'))
        mf=scf.RHF(mol);mf.conv_tol=1e-10;mf.chkfile=str(parent/'rhf.chk')
        if Path(mf.chkfile).exists():mf.init_guess='chkfile'
        mf.kernel();assert mf.converged
        mc=mcscf.CASSCF(mf,ncas,nelec);mc.conv_tol=1e-8;mc.max_cycle_macro=60
        if species=='N2':
            initial=mcscf.sort_mo_by_irrep(mc,mf.mo_coeff,{'Ag':1,'B1u':1,'B2u':1,'B3u':1,'B2g':1,'B3g':1},cas_irrep_ncore={'Ag':2,'B1u':2})
            for irrep in states:
                folder=parent/irrep;folder.mkdir(parents=True,exist_ok=True)
                done=folder/'result.json'
                if done.exists():assert json.loads(done.read_text())['converged'];continue
                model=mcscf.CASSCF(mf,ncas,nelec);model.conv_tol=1e-8;model.max_cycle_macro=60
                model.fcisolver=fci.solver(mol,singlet=True,symm=True);model.fcisolver.wfnsym=irrep;model.fcisolver.conv_tol=1e-10
                model.chkfile=str(folder/'casscf.chk');ci=None;mo=initial.copy()
                if Path(model.chkfile).exists():
                    stored=lib.chkfile.load(model.chkfile,'mcscf');mo=stored['mo_coeff'];ci=stored.get('ci')
                model.kernel(mo,ci0=ci);assert model.converged
                np.savez(folder/'wavefunction.npz',mo_coeff=model.mo_coeff,ci=model.ci)
                result=evaluate(mf,model,folder)
                ss=float(fci.spin_op.spin_square(model.ci,ncas,model.nelecas)[0]);np.testing.assert_allclose(ss,0,rtol=0,atol=1e-7)
                result.update(converged=True,state_irrep=irrep,spin_square=ss,ncas=ncas,nelecas=model.nelecas,wavefunction_sha256=sha(folder/'wavefunction.npz'))
                done.write_text(json.dumps(result,indent=2));print('MOLECULAR STATE COMPLETE',species,irrep,result['energies_hartree'],flush=True)
        else:
            folder=parent/'SA2';folder.mkdir(parents=True,exist_ok=True);mc.chkfile=str(folder/'casscf.chk')
            solvers=[]
            for irrep in states:
                solver=fci.solver(mol,singlet=True,symm=True);solver.wfnsym=irrep;solver.conv_tol=1e-10;solvers.append(solver)
            mc=mcscf.state_average_mix_(mc,solvers,[.5,.5])
            wave=folder/'wavefunction.npz'
            if wave.exists():
                data=np.load(wave);mc.mo_coeff=data['mo_coeff'].copy();mc.ci=list(data['ci'].copy());energies=data['energies'].copy();mc.converged=True
            else:
                count,electrons,initial=avas.avas(mf,['C 2s','C 2p','O 2s','O 2p','H 1s'],threshold=.2,canonicalize=True,verbose=4)
                assert (count,electrons)==(10,12),('Full-valence AVAS mismatch; do not silently change CAS',count,electrons)
                ci=None
                if Path(mc.chkfile).exists():
                    data=lib.chkfile.load(mc.chkfile,'mcscf');initial=data['mo_coeff'];ci=data.get('ci')
                mc.kernel(initial,ci0=ci);assert mc.converged
                energies=np.asarray(mc.fcisolver.e_states)
                np.savez(wave,mo_coeff=mc.mo_coeff,ci=np.asarray(mc.ci),energies=energies)
            for index,irrep in enumerate(states):
                dest=parent/irrep;dest.mkdir(parents=True,exist_ok=True);done=dest/'result.json'
                if done.exists():assert json.loads(done.read_text())['converged'];continue
                ref=mcscf.CASSCF(mf,ncas,nelec);ref.mo_coeff=mc.mo_coeff.copy();ref.ci=mc.ci[index].copy();ref.e_tot=float(energies[index])
                core_energy=ref.get_h1eff()[1];ref.e_cas=ref.e_tot-core_energy;ref.converged=True
                result=evaluate(mf,ref,dest)
                ss=float(fci.spin_op.spin_square(ref.ci,ncas,ref.nelecas)[0]);np.testing.assert_allclose(ss,0,rtol=0,atol=1e-7)
                result.update(converged=True,state_irrep=irrep,spin_square=ss,ncas=ncas,nelecas=ref.nelecas,shared_SA_wavefunction_sha256=sha(wave))
                done.write_text(json.dumps(result,indent=2));print('MOLECULAR STATE COMPLETE',species,irrep,result['energies_hartree'],flush=True)
    rows=[]
    for species,ground,excited,label,target in [('N2','Ag','Au','1Sigma_u-',9.91),('N2','Ag','B2g','1Pi_g',9.33),('H2CO','A1','A2','1A2_n_pi*',3.97)]:
        base=json.loads((args.output/species/ground/'result.json').read_text());upper=json.loads((args.output/species/excited/'result.json').read_text())
        gaps={m:(upper['energies_hartree'][m]-base['energies_hartree'][m])*EV for m in base['energies_hartree']}
        rows.append(dict(species=species,state=label,reference_ev=target,gaps_ev=gaps,errors_ev={m:e-target for m,e in gaps.items()}))
    result=dict(request=request,host=platform.node(),rows=rows,MAE_ev={m:float(np.mean([abs(r['errors_ev'][m]) for r in rows])) for m in rows[0]['gaps_ev']},
                limitation='Three selected molecular transitions, not complete EE27; source geometries retained but theoretical targets differ slightly in geometry. Jun instead of original jul basis. State-specific PDFT energies on frozen CASSCF references, not multistate-Hamiltonian energies.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print('MOLECULAR EXCITATION BENCHMARK COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':main()
