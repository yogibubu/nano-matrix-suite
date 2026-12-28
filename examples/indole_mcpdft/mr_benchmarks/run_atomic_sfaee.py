"""Held-out six light-atom SFAEE11 gaps, fixed indole 20/30 prescription.

Jun-cc-pVTZ per user basis policy; original paper used aug-cc-pVTZ.
Minimal 2s/2p and expanded 2s/2p+3s/3p CAS, state-specific references.
No optimization of functional coefficients or fitting to the test set.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pyscf
from pyscf import ao2mo,dft,fci,gto,lib,mcscf,mcpdft,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import _dms,otfnal
from pyscf.mcpdft.otpd import get_ontop_pair_density

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spin_channels_and_published_pbe import spin_cumulants,sha

EV=27.211386245981
# element, charge, active electrons, 2S_ground, 2S_excited, irreps, reference eV.
CASES=[('Be',0,2,0,2,'Ag','B1u',2.73),
       ('C',0,4,2,0,'B1g','Ag',1.26),
       ('N',1,4,2,0,'B1g','Ag',1.89),
       ('N',0,5,3,1,'Au','B1u',2.38),
       ('O',1,5,3,1,'Au','B1u',3.32),
       ('O',0,6,2,0,'B1g','Ag',1.96)]


def evaluate(mf,reference,folder):
    ncas=reference.ncas
    nelec=reference.nelecas
    models={}
    for name,a in [('tPBE',0.),('tPBE0',.25),('average20',.2)]:
        fnal='tPBE' if a==0 else 't'+otfnal.make_scaled_fnal('PBE',hyb_x=a,hyb_c=a,fnal_x=1-a,fnal_c=1-a)
        model=mcpdft.CASSCF(mf,fnal,ncas,nelec,grids_level=4)
        model.mo_coeff=reference.mo_coeff.copy()
        model.ci=reference.ci.copy()
        model.e_mcscf=reference.e_tot
        model.e_cas=reference.e_cas
        model.converged=True
        model.compute_pdft_energy_(dump_chk=False)
        models[name]=float(model.e_tot)
        np.testing.assert_array_equal(model.mo_coeff,reference.mo_coeff)
        np.testing.assert_array_equal(model.ci,reference.ci)
    np.testing.assert_allclose(models['tPBE0'],.25*reference.e_tot+.75*models['tPBE'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(models['average20'],.2*reference.e_tot+.8*models['tPBE'],rtol=0,atol=1e-8)
    same,opposite,total=spin_cumulants(reference.ci,ncas,nelec)
    eri=ao2mo.restore(1,reference.get_h2eff(),ncas)
    kss=.5*float(np.einsum('pqrs,pqrs->',eri,same.sum(axis=0)))
    kos=float(np.einsum('pqrs,pqrs->',eri,opposite))
    ktot=.5*float(np.einsum('pqrs,pqrs->',eri,total))
    np.testing.assert_allclose(kss+kos,ktot,rtol=0,atol=1e-9)
    model=mcpdft.CASSCF(mf,'tPBE',ncas,nelec,grids_level=4)
    model.mo_coeff=reference.mo_coeff.copy();model.ci=reference.ci.copy()
    ot=model.otfnal;ot.grids.build(with_non0tab=True)
    dm1s=model.make_one_casdm1s(model.ci,state=0)
    dm2=model.make_one_casdm2(model.ci,state=0)
    cumulant=_dms.dm2_cumulant(dm2,dm1s)
    full=_dms.casdm1s_to_dm1s(ot,dm1s,mo_coeff=model.mo_coeff,ncore=model.ncore,ncas=ncas)
    ni=ot._numint
    evaluators=[ni._gen_rho_evaluator(mf.mol,dm,hermi=1,with_lapl=False) for dm in full]
    css=ctot=0.
    active=model.mo_coeff[:,model.ncore:model.ncore+ncas]
    for ao,mask,weights,coords in ni.block_loop(mf.mol,ot.grids,mf.mol.nao_nr(),1,2000):
        rho=np.asarray([m[0](0,ao,mask,'GGA') for m in evaluators])
        pi=get_ontop_pair_density(ot,rho,ao,cumulant,active,0,mask)
        trans=ot.get_rho_translated(pi,rho)
        empty=np.zeros_like(trans[0])
        exc=dft.libxc.eval_xc('GGA_C_PBE',trans,spin=1,deriv=0)[0]
        ss=trans[0,0]*dft.libxc.eval_xc('GGA_C_PBE',(trans[0],empty),spin=1,deriv=0)[0]
        ss+=trans[1,0]*dft.libxc.eval_xc('GGA_C_PBE',(empty,trans[1]),spin=1,deriv=0)[0]
        ctot+=float(weights@(trans[:,0].sum(axis=0)*exc));css+=float(weights@ss)
    cos=ctot-css
    # Independently isolate the native on-top correlation energy.
    fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=0,hyb_c=0,fnal_x=1,fnal_c=0)
    onlyx=mcpdft.CASSCF(mf,fnal,ncas,nelec,grids_level=4)
    onlyx.mo_coeff=reference.mo_coeff.copy();onlyx.ci=reference.ci.copy()
    onlyx.e_mcscf=reference.e_tot;onlyx.e_cas=reference.e_cas;onlyx.converged=True
    onlyx.compute_pdft_energy_(dump_chk=False)
    np.testing.assert_allclose(models['tPBE']-onlyx.e_tot,ctot,rtol=0,atol=1e-8)
    models['ours20_30']=models['average20']+.1*(kos-cos)
    models['CASSCF']=float(reference.e_tot)
    return dict(energies_hartree=models,Kss=kss,Kos=kos,Css=css,Cos=cos,
                native_correlation_recombination_error_hartree=float(abs(models['tPBE']-onlyx.e_tot-ctot)))


def main():
    p=argparse.ArgumentParser();p.add_argument('basis',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),spin_helper_sha256=sha(Path(__file__).resolve().parents[1]/'spin_channels_and_published_pbe.py'),
                 source_DOI='10.1021/acs.jpclett.0c02956',source_tables='SI S1,S2,S3; reference excitation energies rounded to 0.01 eV',
                 cases=CASES,basis='jun-cc-pVTZ',basis_sha256=sha(args.basis),original_paper_basis='aug-cc-pVTZ',
                 active_spaces=[4,8],core='1s frozen doubly occupied; active 2s2p, then 2s2p plus one correlating s/p shell',
                 symmetry='D2h',state_average=False,grid_level=4,scf_tolerance=1e-10,casscf_tolerance=1e-8,
                 max_casscf_macro_cycles=60,pyscf_version=pyscf.__version__,threads=8,
                 fixed_model=dict(exchange=.2,CAS_parallel=.2,CAS_antiparallel=.3),parameter_fitting=False,
                 spin_convention='Highest M_S=S for each term; CAS cumulants and Stoll split of translated densities as in the verified indole pilot')
    req=args.output/'request.json'
    if req.exists():assert json.loads(req.read_text())==json.loads(json.dumps(request))
    else:req.write_text(json.dumps(request,indent=2))
    rows=[]
    for element,charge,ne,sg,se,ig,ie,target in CASES:
        name=element+('plus' if charge else '')
        for norb in [4,8]:
            points=[]
            for label,spin,irrep in [('ground',sg,ig),('excited',se,ie)]:
                folder=args.output/name/str(norb)/label;folder.mkdir(parents=True,exist_ok=True)
                done=folder/'result.json'
                if (folder/'unconverged.json').exists():
                    break
                if done.exists():
                    point=json.loads(done.read_text());assert point['converged'];points.append(point);continue
                mol=gto.M(atom=f'{element} 0 0 0',basis={element:parse_gaussian.load(str(args.basis),element)},charge=charge,spin=spin,
                          symmetry='D2h',max_memory=16000,verbose=4,output=str(folder/'native.log'))
                mf=scf.RHF(mol) if spin==0 else scf.ROHF(mol)
                mf.conv_tol=1e-10;mf.chkfile=str(folder/'scf.chk')
                # State-specific determinants with the proper spatial symmetry.
                if ne==2:
                    occ={'Ag':(2,2)} if spin==0 else {'Ag':(2,1),'B1u':(1,0)}
                elif ne==4:
                    occ={'Ag':(2,2),'B2u':(1,0),'B3u':(1,0)} if spin==2 else {'Ag':(2,2),'B2u':(1,1)}
                elif ne==5:
                    occ={'Ag':(2,2),'B1u':(1,0),'B2u':(1,0),'B3u':(1,0)} if spin==3 else {'Ag':(2,2),'B1u':(1,0),'B2u':(1,1)}
                else:
                    occ={'Ag':(2,2),'B1u':(1,1),'B2u':(1,0),'B3u':(1,0)} if spin==2 else {'Ag':(2,2),'B1u':(1,1),'B2u':(1,1)}
                mf.irrep_nelec={k:sum(v) for k,v in occ.items()} if spin==0 else occ
                if Path(mf.chkfile).exists():mf.init_guess='chkfile'
                mf.kernel();assert mf.converged
                mc=mcscf.CASSCF(mf,norb,ne)
                mc.conv_tol=1e-8;mc.max_cycle_macro=60;mc.chkfile=str(folder/'casscf.chk')
                mc.fcisolver=fci.solver(mol,singlet=(spin==0),symm=True)
                mc.fcisolver.spin=spin;mc.fcisolver.wfnsym=irrep
                mc.fcisolver.conv_tol=1e-10
                mc.fix_spin_(ss=spin*(spin+2)/4,shift=.2)
                counts={x:norb//4 for x in ['Ag','B1u','B2u','B3u']}
                mo=mcscf.sort_mo_by_irrep(mc,mf.mo_coeff,counts,cas_irrep_ncore={'Ag':1})
                if (folder/'wavefunction.npz').exists():
                    data=np.load(folder/'wavefunction.npz');mo=data['mo_coeff'];ci=data['ci']
                elif Path(mc.chkfile).exists():
                    data=lib.chkfile.load(mc.chkfile,'mcscf');mo=data['mo_coeff'];ci=data.get('ci')
                else:ci=None
                mc.kernel(mo,ci0=ci)
                if not mc.converged:
                    np.savez(folder/'unconverged_wavefunction.npz',mo_coeff=mc.mo_coeff,ci=mc.ci)
                    (folder/'unconverged.json').write_text(json.dumps(dict(converged=False,energy_hartree=float(mc.e_tot),checkpoint_sha256=sha(Path(mc.chkfile)),policy='Excluded; unchanged 60-cycle/tolerance protocol. Checkpoint retained.'),indent=2))
                    print('STATE UNQUALIFIED',name,norb,label,flush=True)
                    break
                ss=float(fci.spin_op.spin_square(mc.ci,norb,mc.nelecas)[0])
                np.testing.assert_allclose(ss,spin*(spin+2)/4,rtol=0,atol=1e-7)
                np.savez(folder/'wavefunction.npz',mo_coeff=mc.mo_coeff,ci=mc.ci)
                point=evaluate(mf,mc,folder)
                point.update(converged=True,spin_square=ss,spin_2Ms=spin,wfnsym=irrep,ncas=norb,nelecas=mc.nelecas,
                             natural_occupations=np.linalg.eigvalsh(mc.fcisolver.make_rdm1(mc.ci,norb,mc.nelecas))[::-1].tolist(),
                             wavefunction_sha256=sha(folder/'wavefunction.npz'),scf_checkpoint_sha256=sha(Path(mf.chkfile)))
                done.write_text(json.dumps(point,indent=2));points.append(point)
                print('STATE COMPLETE',name,norb,label,point['energies_hartree'],flush=True)
            if len(points)!=2:
                continue
            gaps={m:(points[1]['energies_hartree'][m]-points[0]['energies_hartree'][m])*EV for m in points[0]['energies_hartree']}
            rows.append(dict(atom=name,ncas=norb,nelecas=ne,reference_ev=target,gaps_ev=gaps,errors_ev={m:e-target for m,e in gaps.items()}))
            print('GAP COMPLETE',name,norb,json.dumps(rows[-1]),flush=True)
            (args.output/'partial_rows.json').write_text(json.dumps(rows,indent=2))
    common=set(r['atom'] for r in rows if r['ncas']==4)&set(r['atom'] for r in rows if r['ncas']==8)
    stats={str(n):{m:float(np.mean([abs(r['errors_ev'][m]) for r in rows if r['ncas']==n and r['atom'] in common])) for m in rows[0]['gaps_ev']} for n in [4,8]}
    result=dict(request=request,host=platform.node(),rows=rows,MAE_ev=stats,statistics_common_atoms=sorted(common),planned_atoms=[e+('plus' if c else '') for e,c,*rest in CASES],
                scope='Six light-atom subset of SFAEE11, not its complete 11 cases; published references rounded 0.01 eV. Jun rather than original aug basis. State-specific fixed-spin-component CASSCF; no CMS/L-PDFT or parameter fitting.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print('BENCHMARK COMPLETE',json.dumps(stats),flush=True)


if __name__=='__main__':main()
