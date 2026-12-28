"""Matched explicit QM/MM indole shifts: TDA-PBE0 and research MC-PDFT.

Fixed TIP3P-FB charges; no continuum. Electronic work is restricted to the
verified Oracle, Mac Studio and user-authorized NEO compute hosts.
Existing references/checkpoints are retained, and completed points are reused.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pyscf
from threadpoolctl import threadpool_limits
from scipy.linalg import cholesky, qr, solve_triangular
from pyscf import fci, gto, lib, mcscf, mcpdft, qmmm, scf, dft
from mc_pbe_gradients import energy_and_gradient
from matrix_smith.curvilinear_tunneling import mass_eckart_align

EV=27.211386245988


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def assign(old_transitions, projected, norms):
    scores=np.array([[float(abs(np.vdot(t,u))**2/(np.vdot(t,t).real*n)) for u,n in zip(projected,norms,strict=True)] for t in old_transitions])
    ranking=sorted((sum(scores[i,p[i]] for i in range(2)),p) for p in itertools.permutations(range(len(projected)),2))
    order=ranking[-1][1];margin=float(ranking[-1][0]-ranking[-2][0])
    accepted=margin>1e-3 and min(scores[i,order[i]] for i in range(2))>.1
    return order,dict(scores=scores.tolist(),score_margin=margin,accepted=bool(accepted),root_indices_zero_based=dict(zip(['Lb','La'],order)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('clusters',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('output',type=Path);parser.add_argument('point',choices=['vacuum','C001','C002','C003','C004','C005','C006']);parser.add_argument('--threads',type=int,default=12);parser.add_argument('--method',choices=['MC','TD','TDA','both'],default='both');parser.add_argument('--inspect-only',action='store_true');parser.add_argument('--scf-source',type=Path)
    args=parser.parse_args()
    host=platform.node()
    allowed=(platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14') or (platform.system()=='Linux' and host in {'oracle.sns.it','neo.sns.it'})
    assert allowed, 'Electronic work requires verified Oracle, Mac Studio or user-authorized NEO'
    lib.num_threads(args.threads)
    _runtime_limits=(threadpool_limits(limits=1,user_api='blas'),threadpool_limits(limits=args.threads,user_api='openmp'))
    clusters=args.clusters.resolve();reference=args.reference.resolve();output=args.output.resolve()/args.point
    output.mkdir(exist_ok=True,parents=True)
    point=args.point;embedded=point!='vacuum'
    geometry=clusters/'representatives'/point/'qm_region.xyz' if embedded else clusters/'vacuum_indole.xyz'
    chargefile=clusters/'representatives'/point/'outer_charges.pc' if embedded else None
    qm_count=json.loads((clusters/'representatives'/point/'reference.json').read_text())['qm_water_count'] if embedded else 0
    basis=json.loads((clusters/'matched_jun_basis.json').read_text())
    source=reference/'mc25_basis_active/junccpvtz';wave=source/'wavefunction.npz';refchk=source/'rhf.chk'
    request=dict(point=point,driver_sha256=sha(__file__),MC_owner_sha256=sha(energy_and_gradient.__code__.co_filename),geometry_sha256=sha(geometry),charges_sha256=sha(chargefile) if embedded else None,basis_sha256=sha(clusters/'matched_jun_basis.json'),reference_wavefunction_sha256=sha(wave),reference_checkpoint_sha256=sha(refchk),basis='jun-cc-pVTZ',QM_water_count=qm_count,continuum=False,TD=dict(xc='PBE0',approximation='Tamm-Dancoff approximation' if args.method in {'TDA','both'} else 'full coupled X/Y singlet response',roots=8,tolerance=1e-8,max_cycle=200,grid_level=4),MC=dict(CAS=[10,9],weights=[1/3]*3,states=['S0','Lb','La'],reference='common SA-CASSCF',functional='research PBE rational bridge; common scalar coefficient from the three reference states',CASSCF_tolerance=1e-8,FCI_tolerance=1e-10,max_macro_cycles=60,grid_level=4),SCF=dict(tolerance=1e-10,max_cycle=100,density_fitting=False),threads=args.threads,host=host,pyscf_version=pyscf.__version__,selected_method=args.method,SCF_source=None if args.scf_source is None else str(args.scf_source.resolve()))
    identity=output/('request.json' if args.method=='both' else f'request_{args.method}.json')
    if identity.exists():assert json.loads(identity.read_text())==request
    else:save(identity,request)
    if args.method=='both' and (output/'result.json').exists():
        assert json.loads((output/'result.json').read_text())['status']=='PASS';return
    oldmol=lib.chkfile.load_mol(str(refchk));z=np.load(wave,allow_pickle=False)
    rows=[line.split() for line in geometry.read_text().splitlines()[2:]]
    elements=[row[0] for row in rows];xyz=np.array([[float(v) for v in row[1:4]] for row in rows])
    masses=oldmol.atom_mass_list();reference_xyz=oldmol.atom_coords()*lib.param.BOHR
    aligned,rotation=mass_eckart_align(xyz[:16],reference_xyz,masses,return_rotation=True)
    assert np.max(abs(aligned-reference_xyz))<1e-10
    center=np.average(xyz[:16],weights=masses,axis=0);target=np.average(reference_xyz,weights=masses,axis=0)
    transformed=(xyz-center)@rotation+target
    save(output/'frame_alignment.json',dict(rotation=rotation.tolist(),moving_center_angstrom=center.tolist(),reference_center_angstrom=target.tolist(),maximum_solute_coordinate_residual_angstrom=float(abs(aligned-reference_xyz).max()),owner='matrix_smith.curvilinear_tunneling.mass_eckart_align',all_QM_and_MM_coordinates_transformed_together=True))
    mol=gto.M(atom=list(zip(elements,transformed)),unit='Angstrom',basis=basis,charge=0,spin=0,max_memory=64000,verbose=4,output=str(output/'native.log'))
    assert mol.natm==16+3*qm_count
    assert mol.nao==449+67*qm_count
    if embedded:
        pc=np.loadtxt(chargefile,skiprows=1);assert abs(pc[:,0].sum())<1e-10
        pc[:,1:]=(pc[:,1:]-center)@rotation+target
        assert len(pc)==int((clusters/'representatives'/point/'full_environment.xyz').read_text().splitlines()[0])-mol.natm
    shift=mol.atom_coords()[:16]-oldmol.atom_coords()
    np.testing.assert_allclose(shift,np.broadcast_to(shift.mean(axis=0),shift.shape),rtol=0,atol=2e-8)
    old_s=oldmol.intor_symmetric('int1e_ovlp');overlap=mol.intor_symmetric('int1e_ovlp')
    np.testing.assert_allclose(overlap[:449,:449],old_s,rtol=0,atol=2e-8)
    core=(oldmol.nelectron-10)//2;oldactive=z['mo_coeff'][:,core:core+9]
    oldt=[sum(fci.direct_spin1.trans_rdm1s(z['ci'][0],z['ci'][j],9,(5,5))) for j in [1,2]]
    # The archived physical CASSCF order is S0, Lb, La. Assignment of every
    # produced response is explicit and independent of its energy order.
    project=oldactive.T@overlap[:449,:]
    if args.inspect_only:
        print(json.dumps(dict(status='PASS',mode='INPUT_INSPECTION_ONLY_NO_ELECTRONIC_SOLVE',host=host,pyscf_version=pyscf.__version__,point=point,method=args.method,AO_count=mol.nao,QM_atoms=mol.natm,outer_charge_count=len(pc) if embedded else 0)),flush=True)
        return
    def factory(kind,folder):
        mf=dft.RKS(mol) if kind in {'TD','TDA'} else scf.RHF(mol)
        if embedded:mf=qmmm.mm_charge(mf,pc[:,1:],pc[:,0],unit='Angstrom')
        if kind in {'TD','TDA'}:mf.xc='PBE0';mf.grids.level=4
        mf.conv_tol=1e-10;mf.max_cycle=100;mf.chkfile=str(folder/'scf.chk')
        return mf
    def ground(kind,folder):
        mf=factory(kind,folder);done=folder/'scf_complete.json'
        if done.exists():
            record=json.loads(done.read_text());assert record['request_sha256']==sha(identity)
            mf.__dict__.update(lib.chkfile.load(mf.chkfile,'scf'));mf.converged=True
            return mf
        dm=None
        if kind in {'TD','TDA'} and args.scf_source is not None:
            source_dir=args.scf_source.resolve();assert (source_dir/'scf_complete.json').exists()
            source_request=source_dir.parent/'request_TD.json'
            if not source_request.exists():source_request=source_dir.parent/'request.json'
            origin=json.loads(source_request.read_text())
            for key in ['basis_sha256','geometry_sha256','charges_sha256','QM_water_count','SCF']:
                assert origin[key]==request[key], f'SCF source mismatch: {key}'
            assert origin['TD']['xc']=='PBE0'
            chk=source_dir/'scf.chk';old_mol=lib.chkfile.load_mol(str(chk))
            np.testing.assert_allclose(old_mol.atom_coords(),mol.atom_coords(),rtol=0,atol=1e-10)
            old=lib.chkfile.load(str(chk),'scf');dm=mf.make_rdm1(old['mo_coeff'],old['mo_occ'])
            assert abs(np.einsum('ij,ji->',dm,overlap)-mol.nelectron)<1e-7
            mf.__dict__.update(old);mf.converged=True
            lib.chkfile.save_mol(mol,mf.chkfile);lib.chkfile.dump(mf.chkfile,'scf',old)
            save(done,dict(request_sha256=sha(identity),energy_hartree=float(old['e_tot']),source_checkpoint_sha256=sha(chk),source_request_sha256=sha(source_request),reused_complete_SCF_without_restart=True))
            return mf
        if Path(mf.chkfile).exists():
            d=lib.chkfile.load(mf.chkfile,'scf');dm=mf.make_rdm1(d['mo_coeff'],d['mo_occ'])
        elif not embedded:
            candidate=refchk if kind=='MC' else reference/'td_vacuum/scf.chk'
            old=lib.chkfile.load(str(candidate),'scf');dm=mf.make_rdm1(old['mo_coeff'],old['mo_occ'])
            energy=float(mf.energy_tot(dm=dm))
            if abs(energy-float(old['e_tot']))<1e-8:
                mf.__dict__.update(old);mf.converged=True
                lib.chkfile.save_mol(mol,mf.chkfile);lib.chkfile.dump(mf.chkfile,'scf',old)
                save(done,dict(request_sha256=sha(identity),energy_hartree=energy,reused_checkpoint=str(candidate),energy_reconstruction_error_hartree=abs(energy-float(old['e_tot']))))
                return mf
        mf.kernel(dm0=dm)
        if not mf.converged:raise RuntimeError(f'{point} {kind} SCF unconverged; checkpoint retained')
        save(done,dict(request_sha256=sha(identity),energy_hartree=float(mf.e_tot)))
        return mf
    results={}
    # MC first: this reuses the already completed isolated CAS reference.
    for kind in (['MC','TDA'] if args.method=='both' else [args.method]):
        folder=output/kind;folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():
            results[kind]=json.loads((folder/'result.json').read_text());continue
        mf=ground(kind,folder)
        if kind=='MC':
            mc=mcscf.CASSCF(mf,9,10)
            mc.fcisolver=fci.addons.fix_spin_(fci.direct_spin1.FCI(mol),ss=0)
            mc.fcisolver.conv_tol=1e-10
            mc=mc.state_average_([1/3]*3)
            mc.conv_tol=1e-8;mc.max_cycle_macro=60;mc.chkfile=str(folder/'casscf.chk')
            dest=folder/'wavefunction.npz'
            if dest.exists():
                w=np.load(dest);mc.mo_coeff=w['mo_coeff'];mc.ci=list(w['ci']);energies=w['energies'];mc.converged=True
            elif not embedded:
                mc.mo_coeff=z['mo_coeff'].copy();mc.ci=list(z['ci'].copy());energies=z['energies'].copy();mc.converged=True
                h1,e0=mc.get_h1eff();h2=mc.get_h2eff()
                replay=np.array([fci.direct_spin1.energy(h1,h2,c,9,(5,5))+e0 for c in mc.ci])
                np.testing.assert_allclose(replay,energies,rtol=0,atol=2e-7)
                np.savez(dest,mo_coeff=mc.mo_coeff,ci=np.array(mc.ci),energies=energies)
            else:
                initial=np.zeros((mol.nao,9));initial[:449]=oldactive
                occupied=mf.mo_coeff[:,mf.mo_occ>0]
                occupied-=initial@(initial.T@overlap@occupied)
                eigenvalues,vectors=np.linalg.eigh(occupied.T@overlap@occupied)
                ncore=(mol.nelectron-10)//2
                selected=np.argsort(eigenvalues)[-ncore:]
                assert min(eigenvalues[selected])>1e-8
                coremo=occupied@vectors[:,selected]/np.sqrt(eigenvalues[selected])
                chol=cholesky(overlap,lower=True)
                q,_=qr(chol.T@np.column_stack([coremo,initial]),mode='full')
                initialmo=solve_triangular(chol.T,q)
                # Preserve the exact old active basis, including its CI phase.
                initialmo[:,ncore:ncore+9]=initial
                np.testing.assert_allclose(initialmo.T@overlap@initialmo,np.eye(mol.nao),rtol=0,atol=1e-7)
                ci0=list(z['ci'].copy())
                if Path(mc.chkfile).exists():
                    checkpoint=lib.chkfile.load(mc.chkfile,'mcscf');initialmo=checkpoint['mo_coeff'];ci0=checkpoint.get('ci',ci0)
                mc.kernel(initialmo,ci0=ci0)
                if not mc.converged:raise RuntimeError(f'{point} CASSCF unconverged; checkpoint retained')
                energies=np.asarray(mc.fcisolver.e_states)
                np.savez(dest,mo_coeff=mc.mo_coeff,ci=np.array(mc.ci),energies=energies)
            ncore=(mol.nelectron-10)//2;active=mc.mo_coeff[:,ncore:ncore+9]
            cross=project@active
            transitions=[sum(fci.direct_spin1.trans_rdm1s(mc.ci[0],mc.ci[j],9,(5,5))) for j in [1,2]]
            order,assignment=assign(oldt,[cross@t@cross.T for t in transitions],[float(np.vdot(t,t).real) for t in transitions])
            model=mcpdft.CASSCF(mf,'tPBE',9,10,grids_level=4).state_average_([1/3]*3)
            model.mo_coeff=mc.mo_coeff;model.ci=mc.ci;model.e_mcscf=energies.copy();model.e_cas=energies-mc.get_h1eff()[1];model.fcisolver.e_states=energies.copy();model.converged=True
            values=[];coefficients=[]
            for i in range(3):
                e,_,info=energy_and_gradient(model,i,with_gradient=False);values.append(e);coefficients.append(info)
            np.testing.assert_allclose([v['descriptor'] for v in coefficients],coefficients[0]['descriptor'],rtol=0,atol=1e-13)
            excitation=(np.array(values[1:])-values[0])*EV
            spins=[float(fci.spin_op.spin_square(c,9,(5,5))[0]) for c in mc.ci]
            assert max(abs(x) for x in spins)<1e-7
            result=dict(status='PASS' if assignment['accepted'] else 'ASSIGNMENT_REVIEW_REQUIRED',method='research MC-PDFT',excitation_energies_ev=dict(zip(['Lb','La'],[float(excitation[j]) for j in order])),root_excitation_ev=excitation.tolist(),total_energies_hartree=values,reference_CASSCF_energies_hartree=energies.tolist(),assignment=assignment,common_coefficient=coefficients[0],active_reference_overlap_singular_values=np.linalg.svd(cross,compute_uv=False).tolist(),spin_square=spins,wavefunction_sha256=sha(dest),request_sha256=sha(identity))
        else:
            td=mf.TDA() if kind=='TDA' else mf.TDDFT();td.nstates=8;td.conv_tol=1e-8;td.max_cycle=200;td.chkfile=str(folder/'td.chk')
            dest=folder/'response.npz'
            if dest.exists():
                w=np.load(dest);td.e=w['energies'];td.xy=list(zip(w['x'],w['y']));td.converged=w['converged']
            else:
                seed=reference/'td_vacuum/response.npz'
                initial_response=None
                if not embedded and seed.exists():
                    previous=np.load(seed,allow_pickle=False)
                    initial_response=np.array([x.ravel() if kind=='TDA' else np.r_[x.ravel(),y.ravel()] for x,y in zip(previous['x'],previous['y'],strict=True)])
                    save(folder/'response_restart.json',dict(source=str(seed),source_sha256=sha(seed),policy='Saved amplitudes are initial guesses only; response model is explicitly selected in the request',pyscf_version=pyscf.__version__))
                td.kernel(x0=initial_response)
                td.xy=[(np.asarray(x),np.zeros_like(x) if np.ndim(y)==0 else np.asarray(y)) for x,y in td.xy]
                np.savez(dest,energies=td.e,x=np.array([x for x,y in td.xy]),y=np.array([y for x,y in td.xy]),converged=np.asarray(td.converged))
            if not np.all(td.converged):raise RuntimeError(f'{point} TD roots unconverged; amplitudes and checkpoint retained')
            occupied=mf.mo_coeff[:,mf.mo_occ>0];virtual=mf.mo_coeff[:,mf.mo_occ==0]
            a=project@virtual;b=project@occupied
            projected=[a@(x+y).T@b.T for x,y in td.xy]
            norms=[float(np.sum((x+y)**2)) for x,y in td.xy]
            order,assignment=assign(oldt,projected,norms)
            vind,_=td.gen_vind(mf);residuals=[];metric=[]
            for energy,(x,y) in zip(td.e,td.xy,strict=True):
                v=x.ravel() if kind=='TDA' else np.r_[x.ravel(),y.ravel()];residuals.append(float(np.linalg.norm(vind(v[None])[0]-energy*v)))
                metric.append(float(2*(np.vdot(x,x)-np.vdot(y,y)).real))
            np.testing.assert_allclose(metric,1.,rtol=0,atol=1e-7);assert max(residuals)<1e-6
            result=dict(status='PASS' if assignment['accepted'] else 'ASSIGNMENT_REVIEW_REQUIRED',method='TDA-PBE0' if kind=='TDA' else 'full TD-PBE0',excitation_energies_ev=dict(zip(['Lb','La'],[float(td.e[j]*EV) for j in order])),all_excitation_ev=(td.e*EV).tolist(),oscillator_strength=td.oscillator_strength().tolist(),assignment=assignment,response_residual_norms=residuals,metric_norms=metric,request_sha256=sha(identity))
        save(folder/'result.json',result);results[kind]=result
        print('METHOD_COMPLETE',point,kind,result['status'],result['excitation_energies_ev'],flush=True)
        if result['status']!='PASS':raise RuntimeError('State assignment needs review; point excluded from averaging')
    save(output/('result.json' if args.method=='both' else f'result_{args.method}.json'),dict(status='PASS',point=point,methods=results,completed_at_epoch=time.time(),request_sha256=sha(identity)))


if __name__=='__main__':main()
