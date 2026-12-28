"""Verify partition-SCC on frozen-state product limits and audit minimal-CAS scales.

No electronic jobs, fitting or active-space reselection. All numerical cascades
run on verified Mac Studio. Synthetic operator tests are explicitly separated
from product limits assembled from preserved molecular state data.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import fci,lib
from automatic_crossover import determine
from ensemble_mc_size_consistency import FragmentReference,compile_reference,mixing,minimal_cas_scale
from fit_static_occupation_law import read,sha,EV
import ensemble_mc_size_consistency as owner


def energies(record):
    average=record.get('average20_energy',record.get('energies_hartree',{}).get('average20'))
    assert average is not None
    response=record['Kos']-record['Cos']
    return average-.2*response,response


def main():
    p=argparse.ArgumentParser()
    for arg in ['data','baseline','indole','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    occ_file=args.data/'occupations.json';occ=read(occ_file);old_file=args.baseline/'result.json';old=read(old_file)
    assert old['status']=='PASS'
    card=read(args.baseline/'calibration_card.json');assert card['Dstar']==.67 and card['power']==6
    groups={}
    for key,s in occ['states'].items():
        group,name=key.rsplit('/',1);groups.setdefault(group,[]).append((name,s))
    refs={};public={};monomer_error=0.
    for group,states in groups.items():
        values=[energies(s['energy_record']) for _,s in states]
        ref=FragmentReference(group,np.array([s['descriptor']['I_ND'] for _,s in states]),np.diag([v[0] for v in values]),np.diag([v[1] for v in values]))
        api=determine([dict(name=n,weight=1.,spin_natural_occupations=s['descriptor']['spin_natural_occupations']) for n,s in states],card)
        np.testing.assert_allclose(mixing(np.mean(ref.state_indices)),api['CAS_antiparallel'],rtol=0,atol=1e-13)
        np.testing.assert_allclose(api['CAS_antiparallel'],old['models'][0]['applications'][group]['CAS_antiparallel'],rtol=0,atol=1e-13)
        single=compile_reference([ref]);assert np.count_nonzero(single.counterterm)==0
        result,b=single.apply(single.base_operator,single.response_operator,single.reference_descriptor)
        expected=ref.base_operator+api['CAS_antiparallel']*ref.response_operator
        monomer_error=max(monomer_error,float(np.max(abs(result-expected))));refs[group]=ref;public[group]=api
    tests=[]
    cases=[('indole + formaldehyde',['indole','molecular/H2CO']),('N2 + formaldehyde',['molecular/N2','molecular/H2CO']),
           ('two indoles',['indole','indole']),('three N2',['molecular/N2']*3),
           ('indole + N2 + formaldehyde',['indole','molecular/N2','molecular/H2CO'])]
    for label,keys in cases:
        parts=[refs[k] for k in keys];reference=compile_reference(parts)
        corrected,b=reference.apply(reference.base_operator,reference.response_operator,reference.reference_descriptor)
        # Independently enumerate product energies using the existing public coefficient API.
        product_energies=[];indices=[]
        for state_tuple in np.ndindex(*reference.dimensions):
            product_energies.append(sum((f.base_operator[i,i]+public[k]['CAS_antiparallel']*f.response_operator[i,i]).real for f,k,i in zip(parts,keys,state_tuple)))
            indices.append(sum(f.state_indices[i] for f,i in zip(parts,state_tuple)))
        np.testing.assert_allclose(np.mean(indices),reference.reference_descriptor,rtol=0,atol=1e-13)
        expected=np.array(product_energies);actual=corrected.diagonal().real
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
        raw=(reference.base_operator+b*reference.response_operator).diagonal().real
        # Pairwise differences include every product-state transition, not only an ensemble mean.
        true_gaps=expected[:,None]-expected[None,:]
        raw_gaps=raw[:,None]-raw[None,:];fixed_gaps=actual[:,None]-actual[None,:]
        tests.append(dict(case=label,states=len(expected),common_molecular_b=b,
                          fragment_b=reference.fragment_coefficients,raw_max_energy_defect_hartree=float(max(abs(raw-expected))),
                          SCC_max_energy_defect_hartree=float(max(abs(actual-expected))),
                          raw_max_gap_defect_ev=float(np.max(abs(raw_gaps-true_gaps))*EV),
                          SCC_max_gap_defect_ev=float(np.max(abs(fixed_gaps-true_gaps))*EV)))
    # Induced marginal ensembles for a nonfactorized selection of product states.
    a,b=refs['indole'],refs['molecular/H2CO'];weights=np.array([[4,0],[1,2],[0,3]],dtype=float)
    correlated=compile_reference([a,b],weights)
    w=weights/weights.sum();expected_D=[float(w.sum(axis=1)@a.state_indices),float(w.sum(axis=0)@b.state_indices)]
    np.testing.assert_allclose(correlated.fragment_descriptors,expected_D,rtol=0,atol=1e-14)
    corrected,_=correlated.apply(correlated.base_operator,correlated.response_operator,sum(expected_D))
    np.testing.assert_allclose(corrected,correlated.target_operator,rtol=0,atol=1e-10)
    # Generic Hermitian operator and covariance tests for a fixed declared ensemble.
    rng=np.random.default_rng(20261223)
    f1=FragmentReference('synthetic A',[.1,.3],np.diag([-.9,-.6]),np.array([[1,.1j],[-.1j,2]]))
    f2=FragmentReference('synthetic B',[.4,.8],np.diag([-.8,-.4]),np.array([[-1,.05],[.05,-3]]))
    synthetic=compile_reference([f1,f2]);fixed,_=synthetic.apply(synthetic.base_operator,synthetic.response_operator,synthetic.reference_descriptor)
    np.testing.assert_allclose(fixed,synthetic.target_operator,rtol=0,atol=1e-13)
    q,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    rotated=synthetic.in_basis(q);fixed_rot,_=rotated.apply(rotated.base_operator,rotated.response_operator,rotated.reference_descriptor)
    covariance_error=float(np.max(abs(fixed_rot-q.conj().T@fixed@q)))
    assert covariance_error<1e-12
    mean_shift=float(np.trace(synthetic.counterterm).real/4)
    scalar_shift_only=synthetic.base_operator+synthetic.reference_coefficient*synthetic.response_operator+mean_shift*np.eye(4)
    scalar_shift_gap_error=float(np.ptp(np.diag(scalar_shift_only-synthetic.target_operator).real))
    assert scalar_shift_gap_error>1e-3
    # Frozen reference counterterms act at finite coupling too; this is algebraic,
    # not a calculated physical dissociation curve.
    trial=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));interaction=(trial+trial.conj().T)*.001
    for strength in [0.,1e-6,.1,1.]:
        h0=synthetic.base_operator+strength*interaction
        r=synthetic.response_operator+strength*interaction*.2
        d=synthetic.reference_descriptor+strength*.01
        completed,b=synthetic.apply(h0,r,d)
        np.testing.assert_allclose(completed-(h0+b*r),synthetic.counterterm,rtol=0,atol=1e-13)
    # Response cancellation requires no singular effective-coefficient division.
    assert abs(synthetic.response_operator[0,0])<1e-14
    assert abs(synthetic.target_operator[0,0]-synthetic.base_operator[0,0])>1e-3
    # Minimal-CAS bounds: verify attainability in closed-shell equal-pair pure CI states.
    scale_cases=[]
    for electrons,m in [(2,2),(2,3),(4,3),(4,4),(10,9)]:
        pairs=electrons//2;nstrings=fci.cistring.num_strings(m,pairs);ci=np.eye(nstrings)/np.sqrt(nstrings)
        dm=fci.direct_spin1.make_rdm1s(ci,m,(pairs,pairs))
        for matrix in dm:np.testing.assert_allclose(matrix,np.eye(m)*pairs/m,rtol=0,atol=1e-13)
        index=.5*sum(np.trace(x-x@x).real for x in dm);bound=minimal_cas_scale(pairs,pairs,m)
        np.testing.assert_allclose(index,bound,rtol=0,atol=1e-13)
        scale_cases.append(dict(CAS=[electrons,m],bound=bound,pure_singlet_reference_index=index))
    combined_bound=minimal_cas_scale(3,3,6)
    sum_bounds=minimal_cas_scale(1,1,3)+minimal_cas_scale(2,2,3)
    np.testing.assert_allclose(combined_bound-sum_bounds,1/6,rtol=0,atol=1e-14)
    # Inspect the qualified current indole transition densities, without selecting a threshold or CAS.
    wave=args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz'
    assert sha(wave)==occ['states']['indole/S0']['wavefunction_sha256'];data=np.load(wave)
    nto=[]
    for state,name in [(1,'Lb'),(2,'La')]:
        trdm=fci.direct_spin1.trans_rdm1(data['ci'][state],data['ci'][0],9,(5,5))
        singular=np.linalg.svd(trdm,compute_uv=False);fraction=singular**2/sum(singular**2)
        nto.append(dict(state=name,normalized_singular_weights=fraction.tolist(),note='No cutoff, active-space reselection or minimal-CAS claim. Transition-density channels are not determined by the number of roots alone.'))
    output=dict(request=dict(driver_sha256=sha(Path(__file__)),owner_sha256=sha(Path(owner.__file__)),occupations_sha256=sha(occ_file),
                             previous_scale_result_sha256=sha(old_file),reference_card_sha256=sha(args.baseline/'calibration_card.json'),
                             indole_wavefunction_sha256=sha(wave),
                             scale=.67,power=6,parameter_fitting=False,new_electronic_jobs=False,
                             scope='Reference-partition product-limit SCC; separate minimal-CAS scale investigation, not adopted as a replacement scale'),
                host=platform.node(),status='PASS',monomer_max_change_hartree=monomer_error,real_fragment_product_limits=tests,
                nonfactorized_ensemble_marginals=expected_D,operator_covariance_error_hartree=covariance_error,
                scalar_shift_only_gap_error_hartree=scalar_shift_gap_error,response_cancellation_test=True,
                finite_coupling_operator_identity_test=True,
                minimal_CAS_scale_cases=scale_cases,count_bound_nonadditivity=dict(combined_bound=combined_bound,sum_fixed_fragment_bounds=sum_bounds,difference=combined_bound-sum_bounds),
                indole_transition_density_diagnostics=nto,
                limitations=['Exact for a declared fragment reference partition and factorizing base/response operators in fixed charge sectors.',
                             'Molecular common scalar retained; an additional state-space operator is essential.',
                             'No fragment-free universal functional, automatic partition choice, full physical multistate Hamiltonian, dissociation curve or derivative qualification.',
                             'Minimal active counts are inputs; no universal selector can be inferred from root counts. The current scale remains .67.'])
    (args.output/'validation.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({key:output[key] for key in ['status','monomer_max_change_hartree','real_fragment_product_limits','minimal_CAS_scale_cases','count_bound_nonadditivity','indole_transition_density_diagnostics']},indent=2))


if __name__=='__main__':main()
