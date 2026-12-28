"""User-requested seven molecular cases, preserving published CAS content.

Six C1 state-average references start from qualified published orbitals.
Cyclopentadiene uses the explicitly authorized C2v geometry and separate
singlet references, with published symmetry-resolved active/core counts.
All electronic work is guarded to Mac Studio. Completed states are reused.
"""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto, lib, mcscf, scf
from pyscf.gto.basis import parse_gaussian
from scipy.optimize import linear_sum_assignment

from natural_static_measure import indices
from pbe_family_bridge import base_and_channels
from reference_spectral_mc import RootReference
from run_atomic_sfaee import evaluate, sha as _sha


def sha(path):
    return _sha(Path(path))


CASES={
    'pyrazine':(10,10,3,4.15,'n_pi_star'),
    'pyridazne':(10,10,2,3.83,'n_pi_star'),
    'pyrimidine':(10,10,2,4.45,'n_pi_star'),
    'acetaldehyde':(12,12,2,4.31,'n_pi_star'),
    'acetone':(12,12,2,4.48,'n_pi_star'),
    'napthalene':(10,10,2,4.00,'pi_pi_star'),
    'cyclopent':(4,4,2,5.55,'pi_pi_star'),
}


def symmetrized_cyclopent(path):
    lines=Path(path).read_text().splitlines();atoms=[x.split()[0] for x in lines[2:] if x.strip()]
    xyz=np.array([list(map(float,x.split()[1:4])) for x in lines[2:] if x.strip()])
    c=xyz[np.array(atoms)=='C'];origin=c.mean(axis=0)
    z=c[:4].mean(axis=0)-c[4];z/=np.linalg.norm(z)
    _,_,v=np.linalg.svd(c-origin);normal=v[-1];y=np.cross(z,normal);y/=np.linalg.norm(y)
    x=np.cross(y,z);frame=np.column_stack([x,y,z]);q=(xyz-origin)@frame
    result=np.zeros_like(q)
    for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        op=np.diag([sx,sy,1]);mapped=np.zeros_like(q)
        for element in set(atoms):
            ix=np.flatnonzero(np.array(atoms)==element)
            distance=np.linalg.norm((q[ix]@op)[:,None,:]-q[ix][None,:,:],axis=2)
            a,b=linear_sum_assignment(distance);mapped[ix[a]]=q[ix[b]]@op
        result+=mapped/4
    error=np.linalg.norm(result-q,axis=1)
    assert error.max()<.002
    geometry='\n'.join(f'{a} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}' for a,p in zip(atoms,result))
    return geometry,dict(authorized=True,original_geometry_sha256=sha(path),
                         maximum_symmetrization_displacement_angstrom=float(error.max()),
                         RMS_symmetrization_displacement_angstrom=float(np.sqrt(np.mean(error**2))),
                         rigid_frame=frame.tolist(),original_origin=origin.tolist())


def main():
    p=argparse.ArgumentParser()
    for name in ['root','basis','species','output']:p.add_argument(name,type=str)
    args=p.parse_args();root=Path(args.root);out=Path(args.output);basis=Path(args.basis)
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);out.mkdir(parents=True,exist_ok=True)
    prior=json.loads((root/'reference_spectral_molecular_benchmark/result.json').read_text());assert prior['status']=='PASS'
    name=args.species;ncas,nelec,nroots,target,character=CASES[name]
    geom=root/'ee27_extension_inputs'/(name+'.xyz');geometry='\n'.join(geom.read_text().splitlines()[2:]);geometry_note={}
    if name=='cyclopent':geometry,geometry_note=symmetrized_cyclopent(geom)
    request=dict(driver_sha256=sha(Path(__file__)),energy_helper_sha256=sha(Path(evaluate.__code__.co_filename)),
                 geometry_sha256=sha(geom),basis_sha256=sha(basis),basis='jun-cc-pVTZ',
                 species=name,ncas=ncas,nelecas=nelec,roots=nroots,source_DOI='10.1021/acs.jpclett.0c02956',
                 source_tables='S1 and S5',target_ev=target,target_character=character,
                 scale=.67,power=6,parameter_fitting=False,SCF_tolerance=1e-10,CASSCF_tolerance=1e-8,
                 FCI_tolerance=1e-10,max_macro_cycles=60,grid_level=4,threads=8,
                 pyscf_version=pyscf.__version__,geometry_note=geometry_note,
                 reference='C2v state-specific A1/B2' if name=='cyclopent' else 'Equal-weight lowest-singlet SA'+str(nroots))
    req=out/'request.json'
    if req.exists():
        prior_request=json.loads(req.read_text())
        if prior_request!=request:
            old=dict(prior_request);new=dict(request);old.pop('driver_sha256');new.pop('driver_sha256')
            assert old==new, 'Scientific request changed; preserve its separate protocol.'
            history=out/'driver_history.json'
            entries=json.loads(history.read_text()) if history.exists() else []
            entries.append(dict(previous_request=prior_request,new_driver_sha256=request['driver_sha256'],
                                reason='Path-type bookkeeping repair; scientific protocol unchanged; resume checkpoints.'))
            history.write_text(json.dumps(entries,indent=2)+'\n');req.write_text(json.dumps(request,indent=2)+'\n')
    else:req.write_text(json.dumps(request,indent=2)+'\n')
    if (out/'raw_result.json').exists():
        assert json.loads((out/'raw_result.json').read_text())['status']=='REFERENCE_COMPLETE';return
    (out/'geometry.xyz').write_text(str(len([x for x in geometry.splitlines() if x.strip()]))+'\nProduction geometry\n'+geometry+'\n')
    elements=sorted({x.split()[0] for x in geometry.splitlines() if x.strip()})
    logpath=out/'native.log'
    completed_scf=(logpath.exists() and 'converged SCF energy =' in logpath.read_text())
    if logpath.exists():
        import shutil
        archived=out/('native.'+sha(logpath)[:16]+'.log')
        if not archived.exists():shutil.copy2(logpath,archived)
    mol=gto.M(atom=geometry,unit='Angstrom',symmetry='C2v' if name=='cyclopent' else False,spin=0,
              basis={e:parse_gaussian.load(str(basis),e) for e in elements},
              verbose=4,max_memory=32000,output=str(out/'native.log'))
    mf=scf.RHF(mol);mf.conv_tol=1e-10;mf.chkfile=str(out/'rhf.chk')
    if Path(mf.chkfile).exists():
        stored=lib.chkfile.load(mf.chkfile,'scf');mf.__dict__.update(stored);mf.converged=True
        # An interrupted SCF is re-converged; a completed reference is retained.
        if not (out/'SCF_COMPLETE.json').exists() and not completed_scf:mf.init_guess='chkfile';mf.kernel()
    else:mf.kernel()
    assert mf.converged
    (out/'SCF_COMPLETE.json').write_text(json.dumps(dict(energy_hartree=float(mf.e_tot),checkpoint_sha256=sha(mf.chkfile)))+'\n')
    base=mcscf.CASSCF(mf,ncas,nelec);base.conv_tol=1e-8;base.max_cycle_macro=60
    if name=='cyclopent':
        initial=mcscf.sort_mo_by_irrep(base,mf.mo_coeff,{'B1':2,'A2':2},cas_irrep_ncore={'A1':9,'B1':1,'B2':6})
        labels=['A1','B2'];wavefiles=[];models=[];energies=[];cis=[]
        for irrep in labels:
            folder=out/irrep;folder.mkdir(exist_ok=True);wave=folder/'wavefunction.npz'
            model=mcscf.CASSCF(mf,ncas,nelec);model.conv_tol=1e-8;model.max_cycle_macro=60
            model.fcisolver=fci.solver(mol,singlet=True,symm=True);model.fcisolver.wfnsym=irrep;model.fcisolver.conv_tol=1e-10
            model.chkfile=str(folder/'casscf.chk')
            if wave.exists():
                d=np.load(wave);model.mo_coeff=d['mo_coeff'];model.ci=d['ci'];model.e_tot=float(d['energy']);model.converged=True
            else:
                guess=initial.copy();ci=None
                if Path(model.chkfile).exists():
                    d=lib.chkfile.load(model.chkfile,'mcscf');guess=d['mo_coeff'];ci=d.get('ci')
                model.kernel(guess,ci0=ci);assert model.converged
                np.savez(wave,mo_coeff=model.mo_coeff,ci=model.ci,energy=model.e_tot)
            model.e_cas=model.e_tot-model.get_h1eff()[1]
            models.append(model);energies.append(model.e_tot);cis.append(model.ci);wavefiles.append(wave)
    else:
        qualified=json.loads((root/'ee27_orbital_qualification/qualification.json').read_text())[name]
        assert qualified['status']=='PASS' and qualified['active']==ncas and qualified['core']==base.ncore
        base.fcisolver=fci.solver(mol,singlet=True,symm=False);base.fcisolver.conv_tol=1e-10
        model=mcscf.state_average_(base,[1/nroots]*nroots);model.chkfile=str(out/'casscf.chk')
        wave=out/'wavefunction.npz';labels=['S'+str(i) for i in range(nroots)]
        if wave.exists():
            d=np.load(wave);mo=d['mo_coeff'];cis=d['ci'];energies=d['energies'];model.converged=True
        else:
            published=np.load(root/'ee27_orbital_qualification'/(name+'.npz'))['mo_coeff']
            source_mol=lib.chkfile.load_mol(str(root/'ee27_orbital_qualification'/(name+'.chk')))
            initial=mcscf.project_init_guess(model,published,prev_mol=source_mol)
            np.testing.assert_allclose(initial.T@mf.get_ovlp()@initial,np.eye(mol.nao_nr()),atol=1e-9,rtol=0)
            cross=gto.intor_cross('int1e_ovlp',source_mol,mol)
            singular=np.linalg.svd(published[:,model.ncore:model.ncore+ncas].T@cross@initial[:,model.ncore:model.ncore+ncas],compute_uv=False)
            (out/'projection.json').write_text(json.dumps(dict(source_orthonormality_error=qualified['core_active_orthonormality_error'],
                                     active_subspace_cross_overlap_singular_values=singular.tolist()),indent=2)+'\n')
            ci=None
            if Path(model.chkfile).exists():
                d=lib.chkfile.load(model.chkfile,'mcscf');initial=d['mo_coeff'];ci=d.get('ci')
            model.kernel(initial,ci0=ci);assert model.converged
            mo=model.mo_coeff;cis=np.asarray(model.ci);energies=np.asarray(model.fcisolver.e_states)
            np.savez(wave,mo_coeff=mo,ci=cis,energies=energies)
        models=[];wavefiles=[wave]*nroots
        for i in range(nroots):
            ref=mcscf.CASSCF(mf,ncas,nelec);ref.mo_coeff=mo.copy();ref.ci=cis[i].copy();ref.e_tot=float(energies[i]);ref.e_cas=ref.e_tot-ref.get_h1eff()[1];ref.converged=True;models.append(ref)
        np.testing.assert_allclose(np.einsum('iab,jab->ij',cis,cis),np.eye(nroots),atol=1e-9,rtol=0)
    print('CASSCF_REFERENCE_COMPLETE',name,flush=True)
    fingerprints={str(w):sha(w) for w in set(wavefiles)};records=[];ds=[]
    for i,(label,ref) in enumerate(zip(labels,models)):
        folder=out/label;folder.mkdir(exist_ok=True);done=folder/'result.json'
        if done.exists():record=json.loads(done.read_text());assert record['wavefunction_sha256']==sha(wavefiles[i])
        else:
            record=evaluate(mf,ref,folder)
            spin=float(fci.spin_op.spin_square(ref.ci,ncas,ref.nelecas)[0]);np.testing.assert_allclose(spin,0,atol=1e-7,rtol=0)
            record.update(converged=True,spin_square=spin,ncas=ncas,nelecas=ref.nelecas,
                          wavefunction_sha256=sha(wavefiles[i]),root=label)
            done.write_text(json.dumps(record,indent=2)+'\n')
        records.append(record);ds.append(indices(fci.direct_spin1.make_rdm1s(ref.ci,ncas,ref.nelecas),core=ref.ncore)['I_ND'])
        print('NATIVE_STATE_COMPLETE',name,label,flush=True)
    parts=np.array([base_and_channels(r) for r in records]);projectors=np.array([np.diag(np.eye(nroots)[i]) for i in range(nroots)])
    reference=RootReference(np.diag(energies),projectors,np.array(ds),*(np.diag(parts[:,i]) for i in range(4)))
    h,d,c=reference.operator(np.full(nroots,1/nroots));control=np.array([r['energies_hartree']['tPBE0'] for r in records])
    for f,digest in fingerprints.items():assert sha(f)==digest
    result=dict(status='REFERENCE_COMPLETE',request=request,host=platform.node(),labels=labels,indices=ds,
                descriptor=d,coefficients=c,operator_hartree=h.real.tolist(),tPBE0_energies_hartree=control.tolist(),
                wavefunction_fingerprints=fingerprints,assignment_status='Pending independent character/root verification')
    (out/'raw_result.json').write_text(json.dumps(result,indent=2)+'\n');print('MOLECULAR_REFERENCE_COMPLETE',name,flush=True)


if __name__=='__main__':main()
