"""Retain published occupied active orbitals; remove non-pi active virtuals.

Reuses the qualified full-space CI rotation and zero-occupation projection
previously used to obtain pyridine CAS(8,7). No source checkpoint is changed.
"""
import argparse,json,platform,subprocess
from pathlib import Path
import numpy as np
from pyscf import fci,gto,lib,mcscf,scf,symm
from natural_static_measure import indices
from pbe_family_bridge import base_and_channels
from reference_spectral_mc import RootReference
from run_ee27_extension import sha
from run_atomic_sfaee import evaluate

CONFIG={
 'pyrazine':(10,8,10,6),'pyridazne':(10,8,10,6),'pyrimidine':(10,8,10,6),
 'acetaldehyde':(12,7,12,2),'acetone':(12,7,12,2),'H2CO':(10,7,12,2),
 'N2_Ag':(6,5,6,4),'N2_Au':(6,5,6,4),'N2_B2g':(6,5,6,4),
}


def mirror_active(mol,active,npi):
    xyz=mol.atom_coords();heavy=xyz[np.array(mol.atom_charges())>1]
    center=heavy.mean(axis=0);_,s,v=np.linalg.svd(heavy-center)
    if len(s)<2 or s[1]<1e-6:center=xyz.mean(axis=0);_,s,v=np.linalg.svd(xyz-center)
    normal=v[-1];rng=np.random.default_rng(20261224)
    points=np.vstack([xyz+rng.normal(size=xyz.shape)*1.3 for _ in range(20)])
    reflected=points-2*np.outer((points-center)@normal,normal)
    a=mol.eval_gto('GTOval_sph',points)@active;b=mol.eval_gto('GTOval_sph',reflected)@active
    k=np.linalg.lstsq(a,b,rcond=None)[0];res=float(np.linalg.norm(a@k-b)/np.linalg.norm(b))
    assert res<1e-6
    k=(k+k.T)/2;ev,q=np.linalg.eigh(k)
    np.testing.assert_allclose(ev[:npi],-1,atol=1e-6,rtol=0);np.testing.assert_allclose(ev[npi:],1,atol=1e-6,rtol=0)
    return q[:,:npi],q[:,npi:],dict(reflection_residual=res,reflection_eigenvalues=ev.tolist())


def occupied_and_pi_virtual(mol,active,ground_density,nelec,new_m):
    """Standard AVAS valence-p projector, applied only to the virtual sector.

    Occupied sigma functions can be odd under the molecular reflection
    (e.g. methyl C-H combinations); reflection alone is not a pi selector.
    The occupied subspace is retained in full, as explicitly requested.
    """
    nocc=nelec//2;k=new_m-nocc
    occ,q=np.linalg.eigh(ground_density);order=np.argsort(occ)[::-1];q=q[:,order];occ=occ[order]
    occupied=q[:,:nocc];virtual=q[:,nocc:]
    xyz=mol.atom_coords();charges=np.array(mol.atom_charges());heavy=xyz[charges>1]
    center=heavy.mean(axis=0);_,s,v=np.linalg.svd(heavy-center)
    if len(s)<2 or s[1]<1e-6:center=xyz.mean(axis=0);_,s,v=np.linalg.svd(xyz-center)
    normal=v[-1]
    oxygen=np.flatnonzero(charges==8)
    if len(oxygen):
        o=int(oxygen[0]);carbons=np.flatnonzero(charges==6)
        c=int(carbons[np.argmin(np.linalg.norm(xyz[carbons]-xyz[o],axis=1))]);atoms=[o,c]
    else:atoms=np.flatnonzero(charges>1).tolist()
    ref=gto.M(atom=[(mol.atom_symbol(i),p.tolist()) for i,p in enumerate(xyz)],unit='Bohr',
              basis='minao',spin=mol.spin,charge=mol.charge,symmetry=False,verbose=0)
    b=np.zeros((ref.nao_nr(),len(atoms)))
    for j,atom in enumerate(atoms):
        for i,label in enumerate(ref.ao_labels(fmt=False)):
            if label[0]==atom and label[2].endswith('p') and label[3] in ['x','y','z']:
                b[i,j]=normal[['x','y','z'].index(label[3])]
    assert np.linalg.matrix_rank(b)==len(atoms)
    sref=ref.intor_symmetric('int1e_ovlp');cross=gto.intor_cross('int1e_ovlp',mol,ref)
    y=(active@virtual).T@cross@b
    projector=y@np.linalg.solve(b.T@sref@b,y.T)
    scores,u=np.linalg.eigh(projector);order=np.argsort(scores)[::-1];scores=scores[order];u=u[:,order]
    assert scores[k-1]>scores[k]+1e-6
    rotation=np.column_stack([occupied,virtual@u[:,:k],virtual@u[:,k:]])
    return rotation,dict(method='Ground-natural occupied space retained; AVAS minimal valence-p projection on virtual sector.',
                         occupied_ground_natural_occupations=occ[:nocc].tolist(),virtual_pi_scores=scores.tolist(),
                         valence_pi_atoms_zero_based=atoms,retained_pi_virtuals=k)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('species');p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'raw_result.json').exists():
        assert json.loads((args.output/'raw_result.json').read_text())['status']=='REFERENCE_COMPLETE';return
    old_m,new_m,nelec,npi=CONFIG[args.species];is_n2=args.species.startswith('N2_')
    if is_n2:
        label=args.species.split('_',1)[1];parent=args.root/'molecular_excitation_pilot/N2';wave=parent/label/'wavefunction.npz'
        d=np.load(wave);cis=[d['ci']];old_energies=[json.loads((parent/label/'result.json').read_text())['energies_hartree']['CASSCF']];labels=[label]
    elif args.species=='H2CO':
        parent=args.root/'molecular_excitation_pilot/H2CO';wave=parent/'SA2/wavefunction.npz';d=np.load(wave);cis=list(d['ci']);old_energies=d['energies'];labels=['A1','A2']
    else:
        parent=args.root/'ee27_extension'/args.species;wave=parent/'wavefunction.npz';d=np.load(wave);cis=list(d['ci']);old_energies=d['energies'];labels=['S'+str(i) for i in range(len(cis))]
        assert json.loads((parent/'raw_result.json').read_text())['status']=='REFERENCE_COMPLETE'
    before=sha(wave);checkpoint=parent/'rhf.chk';mol=lib.chkfile.load_mol(str(checkpoint))
    mol.output=str(args.output/'native.log');mol.stdout=open(mol.output,'a')
    mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(checkpoint),'scf'));mf.converged=True
    core=(mol.nelectron-nelec)//2;mo=d['mo_coeff'].copy();active=mo[:,core:core+old_m]
    density=sum(sum(fci.direct_spin1.make_rdm1s(ci,old_m,(nelec//2,)*2)) for ci in cis)/len(cis)
    if is_n2:
        orbital_labels=symm.label_orb_symm(mol,mol.irrep_name,mol.symm_orb,mo)[core:core+old_m]
        drop=np.flatnonzero(orbital_labels=='B1u');assert len(drop)==1
        order=[i for i in range(old_m) if i not in drop]+drop.tolist();rotation=np.eye(old_m)[:,order]
        note=dict(removed_irrep='B1u',removed_sigma_star=True)
    else:
        ground_density=sum(fci.direct_spin1.make_rdm1s(cis[0],old_m,(nelec//2,)*2))
        rotation,note=occupied_and_pi_virtual(mol,active,ground_density,nelec,new_m)
    np.testing.assert_allclose(rotation.T@rotation,np.eye(old_m),atol=1e-9,rtol=0)
    initial=mo.copy();initial[:,core:core+old_m]=active@rotation
    rotated=[fci.addons.transform_ci_for_orbital_rotation(ci,old_m,(nelec//2,)*2,rotation) for ci in cis]
    old=mcscf.CASSCF(mf,old_m,nelec);h1,ecore=old.get_h1eff(initial);h2=old.get_h2eff(initial)
    replay=[fci.direct_spin1.energy(h1,h2,ci,old_m,(nelec//2,)*2)+ecore for ci in rotated]
    np.testing.assert_allclose(replay,old_energies,atol=1e-8,rtol=0)
    strings=fci.cistring.make_strings(range(old_m),nelec//2);valid=np.flatnonzero(strings<(1<<new_m))
    np.testing.assert_array_equal(strings[valid],fci.cistring.make_strings(range(new_m),nelec//2))
    projected=[ci[np.ix_(valid,valid)] for ci in rotated];norms=[float(np.vdot(ci,ci).real) for ci in projected]
    assert min(norms)>1e-8;projected=[ci/np.sqrt(n) for ci,n in zip(projected,norms)]
    request=dict(driver_sha256=sha(__file__),source_wavefunction_sha256=before,source_checkpoint_sha256=sha(checkpoint),
        species=args.species,old_ncas=old_m,ncas=new_m,nelecas=nelec,labels=labels,policy='Keep occupied active orbitals; active virtuals exclusively pi-star.',
        scale=.67,power=6,parameter_fitting=False,threads=8,grid_level=4,conv_tol=1e-8,FCI_tolerance=1e-10,max_macro_cycles=60,
        energy_helper_sha256=sha(evaluate.__code__.co_filename))
    identity=args.output/'request.json'
    if identity.exists():
        prior=json.loads(identity.read_text());a=dict(prior);b=dict(request);a.pop('driver_sha256');b.pop('driver_sha256')
        assert a==b
        if prior!=request:
            (args.output/('request.'+prior['driver_sha256'][:12]+'.json')).write_text(json.dumps(prior,indent=2)+'\n')
            identity.write_text(json.dumps(request,indent=2)+'\n')
    else:identity.write_text(json.dumps(request,indent=2)+'\n')
    note.update(CI_retained_norms=norms,full_space_rotation_energy_error_hartree=float(np.max(abs(np.array(replay)-old_energies))))
    (args.output/'reduction.json').write_text(json.dumps(note,indent=2)+'\n')
    model=mcscf.CASSCF(mf,new_m,nelec);model.conv_tol=1e-8;model.max_cycle_macro=60;model.chkfile=str(args.output/'casscf.chk')
    if mol.symmetry:
        solvers=[]
        for label in labels:
            solver=fci.solver(mol,singlet=True,symm=True);solver.wfnsym=label;solver.conv_tol=1e-10;solvers.append(solver)
        if len(labels)>1:model=mcscf.state_average_mix_(model,solvers,[1/len(labels)]*len(labels))
        else:model.fcisolver=solvers[0]
    else:
        # Exact singlet sector: the S^2 constraint has zero energy on admitted states.
        model.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0);model.fcisolver.conv_tol=1e-10
        model=mcscf.state_average_(model,[1/len(labels)]*len(labels))
    dest=args.output/'wavefunction.npz'
    if dest.exists():
        z=np.load(dest);model.mo_coeff=z['mo_coeff'];new_cis=list(z['ci']);energies=z['energies'];model.converged=True
    else:
        ci0=projected if len(labels)>1 else projected[0]
        if Path(model.chkfile).exists():
            z=lib.chkfile.load(model.chkfile,'mcscf')
            if z and 'mo_coeff' in z:initial=z['mo_coeff'];ci0=z.get('ci',ci0)
        model.kernel(initial,ci0=ci0);assert model.converged
        new_cis=list(model.ci) if len(labels)>1 else [model.ci]
        energies=np.asarray(model.fcisolver.e_states) if len(labels)>1 else np.array([model.e_tot])
        np.savez(dest,mo_coeff=model.mo_coeff,ci=np.asarray(new_cis),energies=energies)
    records=[];ds=[]
    for i,label in enumerate(labels):
        folder=args.output/label;folder.mkdir(exist_ok=True);done=folder/'result.json'
        ref=mcscf.CASSCF(mf,new_m,nelec);ref.mo_coeff=model.mo_coeff.copy();ref.ci=new_cis[i];ref.e_tot=float(energies[i]);ref.e_cas=ref.e_tot-ref.get_h1eff()[1];ref.converged=True
        if done.exists():record=json.loads(done.read_text());assert record['wavefunction_sha256']==sha(dest)
        else:
            record=evaluate(mf,ref,folder);record.update(converged=True,wavefunction_sha256=sha(dest),ncas=new_m,nelecas=ref.nelecas,
                    spin_square=float(fci.spin_op.spin_square(ref.ci,new_m,ref.nelecas)[0]));assert record['spin_square']<1e-7
            done.write_text(json.dumps(record,indent=2)+'\n')
        records.append(record);ds.append(indices(fci.direct_spin1.make_rdm1s(ref.ci,new_m,ref.nelecas),core=core)['I_ND'])
        print('PI_VIRTUAL_STATE_COMPLETE',args.species,label,flush=True)
    parts=np.array([base_and_channels(r) for r in records]);nr=len(labels)
    physical=RootReference(np.diag(energies),np.array([np.diag(np.eye(nr)[i]) for i in range(nr)]),np.array(ds),*(np.diag(parts[:,i]) for i in range(4)))
    h,dmean,c=physical.operator([1/nr]*nr)
    assert sha(wave)==before
    out=dict(status='REFERENCE_COMPLETE',request=request,host=platform.node(),labels=labels,indices=ds,descriptor=dmean,coefficients=c,
             operator_hartree=h.real.tolist(),tPBE0_energies_hartree=[r['energies_hartree']['tPBE0'] for r in records],
             wavefunction_sha256=sha(dest),reduction=note,scope='N2 state operators require common three-state reassembly; other systems already use one operator per full root set.')
    (args.output/'raw_result.json').write_text(json.dumps(out,indent=2)+'\n');print('PI_VIRTUAL_REFERENCE_COMPLETE',args.species,flush=True)


if __name__=='__main__':main()
