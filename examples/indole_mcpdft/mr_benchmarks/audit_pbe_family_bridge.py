"""Independent constraint, native-energy and product-limit audit of approved bridge.

No fitting or new MC wavefunction optimization. Run all numerical work only
on verified Mac Studio. Historical results remain in their original files.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from pyscf import dft,fci,gto,lib,mcpdft,scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import otfnal
from automatic_crossover import determine
from ensemble_mc_size_consistency import embed
from fit_static_occupation_law import read,sha,stats,EV
from natural_static_measure import indices
import pbe_family_bridge as bridge


def native_model(mf,data,fnal):
    model=mcpdft.CASSCF(mf,fnal,9,10,grids_level=4).state_average_([1/3]*3)
    model.mo_coeff,model.mo_energy=data['mo_coeff'].copy(),data['mo_energy'].copy()
    model.ci=list(data['ci'].copy());model.e_mcscf=data['energies'].copy();model.e_cas=data['e_cas'].copy()
    model.fcisolver.e_states=data['energies'].copy();model.converged=True
    model.compute_pdft_energy_(dump_chk=False)
    return model


def main():
    p=argparse.ArgumentParser()
    for arg in ['data','baseline','indole','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    occ_file=args.data/'occupations.json';occ=read(occ_file);old_file=args.baseline/'result.json';old=read(old_file)
    assert old['status']=='PASS';card=read(args.baseline/'calibration_card.json')
    groups={}
    for key,s in occ['states'].items():
        group,name=key.rsplit('/',1);groups.setdefault(group,[]).append((name,s))
    selected={};state_energies={};legacy_max_error=0.
    for group,states in groups.items():
        public=determine([dict(name=n,weight=1.,spin_natural_occupations=s['descriptor']['spin_natural_occupations']) for n,s in states],card)
        d=public['ensemble_mean_I_ND'];c=bridge.coefficients(d)
        np.testing.assert_allclose(c['CAS_antiparallel'],public['CAS_antiparallel'],rtol=0,atol=1e-13)
        np.testing.assert_allclose(c['CAS_antiparallel'],old['models'][0]['applications'][group]['CAS_antiparallel'],rtol=0,atol=1e-13)
        values=[]
        for name,s in states:
            r=s['energy_record'];legacy=bridge.average20(r)+(c['CAS_antiparallel']-.2)*(r['Kos']-r['Cos'])
            value=bridge.state_energy(r,d)
            independent=legacy+(1-c['chi'])*(.2*r['Css']+c['CAS_antiparallel']*r['Cos'])
            np.testing.assert_allclose(value,independent,rtol=0,atol=1e-10)
            state_energies[group+'/'+name]=value
            values.append(dict(state=name,energy_hartree=value,legacy_energy_hartree=legacy,change_hartree=value-legacy))
        selected[group]=dict(descriptor=d,coefficients=c,states=values)
    original_rows=read(args.data/'statewise_diagnostic_rejected.json')['rows'];rows=[]
    for r in original_rows:
        group=r['lower'].rsplit('/',1)[0];d=selected[group]['descriptor'];b=selected[group]['coefficients']['CAS_antiparallel']
        expected_legacy=r['baseline_bos0_ev']+b*sum(r['response_ev'])
        old_prediction=next(v for v in old['models'][0]['predictions'] if v['id']==r['id'])['predicted_ev']
        legacy_max_error=max(legacy_max_error,abs(old_prediction-expected_legacy))
        predicted=(state_energies[r['upper']]-state_energies[r['lower']])*EV
        rows.append(dict(id=r['id'],group=r['group'],weight=r['weight'],reference_ev=r['target_ev'],bridge_ev=predicted,
                         bridge_error_ev=predicted-r['target_ev'],legacy_ev=expected_legacy,tPBE0_ev=r['tPBE0_ev']))
    assert legacy_max_error<1e-10
    errors=np.array([r['bridge_error_ev'] for r in rows]);weights=np.array([r['weight'] for r in rows])
    subset_statistics={}
    for label,rs in [('all',rows),('atomic_CAS4',[r for r in rows if r['id'].endswith('_4')]),
                     ('atomic_CAS8',[r for r in rows if r['id'].endswith('_8')]),('molecules',[r for r in rows if r['group'] in ['N2','H2CO']])]:
        subset_statistics[label]=stats(np.array([r['bridge_error_ev'] for r in rs]),np.array([r['weight'] for r in rs]))
    indole_energies={r['state']:r['energy_hartree'] for r in selected['indole']['states']}
    indole_gaps=dict(Lb_ev=(indole_energies['Lb']-indole_energies['S0'])*EV,La_ev=(indole_energies['La']-indole_energies['S0'])*EV,
                     gap_ev=(indole_energies['La']-indole_energies['Lb'])*EV)
    # Exact hole contractions with physical spin cumulants, not Stoll energy labels.
    sys.path.insert(0,str(args.indole));from spin_channels_and_published_pbe import spin_cumulants
    rng=np.random.default_rng(20261223);hole_checks=[]
    wave=args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz';data=np.load(wave)
    assert sha(wave)==occ['states']['indole/S0']['wavefunction_sha256']
    cases=[('determinant',np.array([[1.,0.],[0.,0.]]),2,(1,1)),('pair singlet',np.diag(np.sqrt([.7,.3])),2,(1,1))]
    for n,ne in [(4,(2,1)),(4,(2,0))]:
        ci=rng.normal(size=(fci.cistring.num_strings(n,ne[0]),fci.cistring.num_strings(n,ne[1])));ci/=np.linalg.norm(ci)
        cases.append(('random fixed-Ms '+str(ne),ci,n,ne))
    cases.extend((name,ci,9,(5,5)) for name,ci in zip(['indole S0','indole Lb','indole La'],data['ci']))
    for name,ci,n,ne in cases:
        dm=np.asarray(fci.direct_spin1.make_rdm1s(ci,n,ne));same,opposite,_=spin_cumulants(ci,n,ne)
        ss_con=np.array([np.einsum('pqrr->pq',s) for s in same]);expected=np.array([g@g-g for g in dm])
        os_con=np.einsum('pqrr->pq',opposite);os_beta=np.einsum('pprs->rs',opposite)
        np.testing.assert_allclose(ss_con,expected,rtol=0,atol=1e-9)
        np.testing.assert_allclose(os_con,0,rtol=0,atol=1e-9);np.testing.assert_allclose(os_beta,0,rtol=0,atol=1e-9)
        moment=-.2*np.array([g@g for g in dm])+.2*ss_con-.8*dm
        np.testing.assert_allclose(moment,-dm,rtol=0,atol=1e-9)
        hole_checks.append(dict(state=name,parallel_contraction_error=float(np.max(abs(ss_con-expected))),
                                opposite_contraction_error=float(max(np.max(abs(os_con)),np.max(abs(os_beta)))),
                                normalized_linear_hole_error=float(np.max(abs(moment+dm)))))
    # Energy expression endpoints and a basis-decomposition diagnostic.
    zero=bridge.coefficients(0);assert zero['PBE_parallel']==zero['PBE_antiparallel']==1.
    cap=bridge.coefficients(.67);assert abs(cap['PBE_parallel']-.8)<1e-14 and abs(cap['PBE_antiparallel']-.7)<1e-14
    pure_determinants=[np.diag([1.,0.]),np.diag([0.,1.])]
    d_original=np.mean([indices([g,g])['I_ND'] for g in pure_determinants])
    d_rotated=indices([np.eye(2)/2,np.eye(2)/2])['I_ND']
    assert d_original==0 and abs(d_rotated-.5)<1e-14
    # Both decompositions have the same ensemble density operator; per-state
    # idempotency indices are not invariant under redefining the reference states.
    # Explicit frozen-reference weight derivative, not a physical GOK excitation.
    states=groups['indole'];nstate=len(states);w=np.full(nstate,1/nstate)
    ds=np.array([s['descriptor']['I_ND'] for _,s in states]);records=[s['energy_record'] for _,s in states]
    d=float(w@ds);chi_slope=bridge.chi_derivative(d)
    ens_chi=float(w@np.array([bridge.partial_chi(r,d) for r in records]));derivatives=[]
    for i in [1,2]:
        def weighted_energy(weights):
            value=float(weights@ds);return float(weights@np.array([bridge.state_energy(r,value) for r in records]))
        step=1e-5;wp=w.copy();wm=w.copy();wp[i]+=step;wp[0]-=step;wm[i]-=step;wm[0]+=step
        fd=(weighted_energy(wp)-weighted_energy(wm))/(2*step)
        gap=bridge.state_energy(records[i],d)-bridge.state_energy(records[0],d)
        extra=ens_chi*chi_slope*(ds[i]-ds[0]);analytic=gap+extra
        np.testing.assert_allclose(fd,analytic,rtol=0,atol=2e-7)
        derivatives.append(dict(state=states[i][0],frozen_gap_ev=gap*EV,explicit_weight_term_ev=extra*EV,
                                ensemble_derivative_ev=analytic*EV,finite_difference_error_hartree=abs(fd-analytic)))
    # Independent native evaluation on retained indole wavefunctions.
    basis={e:parse_gaussian.load(str(args.indole/'basis/jun-cc-pvtz.gbs'),e) for e in ['C','N','H']}
    mol=gto.M(atom='\n'.join((args.indole/'indole_published.xyz').read_text().splitlines()[2:]),unit='Angstrom',basis=basis,spin=0,max_memory=64000,verbose=0)
    mf=scf.RHF(mol);mf.__dict__.update(lib.chkfile.load(str(wave.parent/'rhf.chk'),'scf'));mf.converged=True
    c=selected['indole']['coefficients'];fnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=c['PBE_antiparallel'])
    model=native_model(mf,data,fnal)
    expected=np.array([state_energies['indole/'+name] for name in ['S0','Lb','La']])
    kos=np.array([occ['states']['indole/'+name]['energy_record']['Kos'] for name in ['S0','Lb','La']])
    css=np.array([occ['states']['indole/'+name]['energy_record']['Css'] for name in ['S0','Lb','La']])
    independent=np.asarray(model.e_states)+(c['CAS_antiparallel']-.2)*(kos+c['chi']*css)
    np.testing.assert_allclose(independent,expected,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff']);np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
    native_error=float(np.max(abs(independent-expected)))
    # Genuine Slater determinant in the same molecular orbitals: native bridge
    # must equal ordinary full-correlation hybrid20 at that same density.
    ks=dft.RKS(mol);ks.mo_coeff=data['mo_coeff'];ks.mo_occ=np.zeros(mol.nao_nr());ks.mo_occ[:mol.nelectron//2]=2.
    ks.xc='0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE';ks.grids.level=4;dm=ks.make_rdm1()
    ordinary=float(ks.energy_tot(dm=dm));ehf=float(ks.to_hf().energy_tot(dm=dm))
    detfnal='t'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=1.)
    det=mcpdft.CASSCF(mf,detfnal,9,10,grids_level=4);det.mo_coeff=data['mo_coeff'].copy();det.mo_energy=data['mo_energy'].copy()
    nstrings=fci.cistring.num_strings(9,5);det.ci=np.zeros((nstrings,nstrings));det.ci[0,0]=1.
    det.e_mcscf=ehf;det.e_cas=ehf-det.get_h1eff()[1];det.converged=True
    det.compute_pdft_energy_(dump_chk=False)
    determinant_error=abs(float(det.e_tot)-ordinary);assert determinant_error<1e-8
    assert sha(wave)==occ['states']['indole/S0']['wavefunction_sha256']
    # SCC must be rebuilt from all three nonlinear bridge ingredients.
    product_checks=[]
    for label,keys in [('indole + H2CO',['indole','molecular/H2CO']),('N2 + H2CO',['molecular/N2','molecular/H2CO']),('three N2',['molecular/N2']*3)]:
        dims=[len(groups[k]) for k in keys];embedded=[[],[],[]];bases=[];descriptors=[]
        for pos,key in enumerate(keys):
            parts=np.array([bridge.base_and_channels(s['energy_record']) for _,s in groups[key]])
            bases.append(embed(np.diag(parts[:,0]),pos,dims));descriptors.append(selected[key]['descriptor'])
            for dest,col in zip(embedded,[1,2,3]):dest.append(embed(np.diag(parts[:,col]),pos,dims))
        total_d=sum(descriptors);base=sum(bases);kos_ops,css_ops,cos_ops=embedded
        raw=base+bridge.nonlinear_part(total_d,sum(kos_ops),sum(css_ops),sum(cos_ops))
        correction=bridge.reference_counterterm(descriptors,kos_ops,css_ops,cos_ops);fixed=raw+correction
        target=[]
        for ss in np.ndindex(*dims):target.append(sum(selected[k]['states'][i]['energy_hartree'] for k,i in zip(keys,ss)))
        target=np.array(target);np.testing.assert_allclose(fixed.diagonal().real,target,rtol=0,atol=1e-10)
        old_correction=sum((bridge.coefficients(dd)['CAS_antiparallel']-bridge.coefficients(total_d)['CAS_antiparallel'])*(ko-co) for dd,ko,co in zip(descriptors,kos_ops,cos_ops))
        product_checks.append(dict(case=label,corrected_max_error_hartree=float(np.max(abs(fixed.diagonal().real-target))),
                                   old_SCC_max_error_hartree=float(np.max(abs((raw+old_correction).diagonal().real-target)))))
    output=dict(request=dict(driver_sha256=sha(Path(__file__)),bridge_owner_sha256=sha(Path(bridge.__file__)),occupations_sha256=sha(occ_file),
                             previous_scale_result_sha256=sha(old_file),reference_card_sha256=sha(args.baseline/'calibration_card.json'),
                             wavefunction_sha256=sha(wave),spin_helper_sha256=sha(args.indole/'spin_channels_and_published_pbe.py'),
                             parameter_fitting=False,MC_wavefunction_optimization=False,
                             approval='User explicitly authorized the chi bridge on 23 December 2026'),
                host=platform.node(),status='PASS',groups=selected,rows=rows,statistics=subset_statistics,indole=indole_gaps,
                legacy_replay_max_error_ev=legacy_max_error,hole_checks=hole_checks,native_indole_max_error_hartree=native_error,
                native_same_orbital_determinant_error_hartree=determinant_error,
                reference_decomposition_diagnostic=dict(original_mean_I_ND=d_original,rotated_mean_I_ND=d_rotated,
                                                       same_ensemble_density_operator=True,consequence='State-set model, not a decomposition-invariant GOK functional'),
                frozen_ensemble_weight_derivatives=derivatives,bridge_SCC_product_limits=product_checks,
                qualification='Verified post-CASSCF energy ansatz and conditional hole/partition identities. Not exact AC closure, self-consistent MC, full-CAS exactness, spin-scalar off-diagonal Hamiltonian or blind validation.')
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({key:output[key] for key in ['status','statistics','indole','native_indole_max_error_hartree','native_same_orbital_determinant_error_hartree','reference_decomposition_diagnostic','frozen_ensemble_weight_derivatives','bridge_SCC_product_limits']},indent=2),flush=True)


if __name__=='__main__':main()
