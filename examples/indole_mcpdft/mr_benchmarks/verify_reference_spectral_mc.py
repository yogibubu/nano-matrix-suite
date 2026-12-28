"""Saved-wavefunction indole and exact operator additivity verification.

No electronic optimization, target fitting, or new local field. Execute only
on Mac Studio. The independent native bridge replay is a required input.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from pyscf import fci,lib
from fit_static_occupation_law import read,sha,EV
from reference_spectral_mc import RootReference,product_operator
import pbe_family_bridge as bridge
import reference_spectral_mc as owner


def reference(states,energies=None):
    n=len(states)
    projectors=np.array([np.diag(np.eye(n)[i]) for i in range(n)])
    indices=np.array([s['descriptor']['I_ND'] for s in states])
    parts=np.array([bridge.base_and_channels(s['energy_record']) for s in states])
    if energies is None:
        # Already qualified physical reference CASSCF roots where available.
        energies=np.arange(n,dtype=float)
    return RootReference(np.diag(energies),projectors,indices,*(np.diag(parts[:,i]) for i in range(4)))


def main():
    p=argparse.ArgumentParser()
    for arg in ['data','indole','replay','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8);args.output.mkdir(parents=True,exist_ok=True)
    replay=read(args.replay/'result.json');assert replay['status']=='PASS'
    assert replay['request']['bridge_owner_sha256']==sha(Path(bridge.__file__))
    occfile=args.data/'occupations.json';occ=read(occfile);groups={}
    for key,s in occ['states'].items():
        group,name=key.rsplit('/',1);groups.setdefault(group,[]).append((name,s))
    wave=args.indole/'mc25_basis_active/junccpvtz/wavefunction.npz';data=np.load(wave)
    assert sha(wave)==replay['request']['wavefunction_sha256']
    names=[n for n,s in groups['indole']];assert names==['S0','Lb','La']
    rdms=[np.asarray(fci.direct_spin1.make_rdm1s(c,9,(5,5))) for c in data['ci']]
    indices=[sum(float(np.trace(g-g@g)) for g in dm)/2 for dm in rdms]
    refs={key:reference([s for n,s in ss],data['energies'] if key=='indole' else None) for key,ss in groups.items()}
    np.testing.assert_allclose(indices,refs['indole'].indices,rtol=0,atol=1e-12)
    h,d,c=refs['indole'].operator([1/3]*3);e,u=np.linalg.eigh(h)
    expected=np.array([r['energy_hartree'] for r in replay['groups']['indole']['states']])
    np.testing.assert_allclose(e,expected,rtol=0,atol=1e-10)
    np.testing.assert_allclose(h@u,u*e,rtol=0,atol=1e-10)
    rng=np.random.default_rng(20261223);q,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    rotated=refs['indole'].in_basis(q);hr,dr,cr=rotated.operator([1/3]*3)
    np.testing.assert_allclose(hr,q.conj().T@h@q,rtol=0,atol=1e-10)
    # A passive state-basis change transports physical root projectors, not
    # recomputes occupation indices on arbitrary mixtures of physical roots.
    products=[]
    for label,keys in [('indole + H2CO',['indole','molecular/H2CO']),('two indoles',['indole']*2),
                       ('N2 + H2CO',['molecular/N2','molecular/H2CO']),('three N2',['molecular/N2']*3)]:
        factors=[refs[key] for key in keys];result=product_operator(factors)
        error=float(np.max(abs(result['operator']-result['target'])))
        np.testing.assert_allclose(result['operator'],result['target'],rtol=0,atol=1e-10)
        eigen=np.linalg.eigvalsh(result['operator']);target=np.linalg.eigvalsh(result['target'])
        gap_error=float(np.max(abs((eigen-eigen[0])-(target-target[0]))))
        products.append(dict(case=label,operator_error_hartree=error,all_gaps_error_ev=gap_error*EV,
                             raw_error_hartree=float(np.max(abs(result['raw']-result['target'])))))
    # Non-product joint selection: compare the induced marginal references.
    dims=(3,len(refs['molecular/H2CO'].indices));joint=rng.random(dims)
    result=product_operator([refs['indole'],refs['molecular/H2CO']],joint)
    marginal_error=float(np.max(abs(result['operator']-result['target'])))
    assert marginal_error<1e-10
    # General Hermitian (including noncommuting) response operators test the
    # algebra independently of the diagonal molecular spectral construction.
    synthetic=[]
    for n in [2,3]:
        def random_hermitian():
            a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));return (a+a.conj().T)/2
        ps=np.array([np.diag(np.eye(n)[i]) for i in range(n)])
        synthetic.append(RootReference(np.diag(np.arange(n)),ps,np.linspace(.05,.4,n),*(random_hermitian() for _ in range(4))))
    result=product_operator(synthetic)
    general_error=float(np.max(abs(result['operator']-result['target'])))
    assert general_error<1e-10
    # One-factor identity and zero-response cases: no division by a response.
    single=product_operator([refs['indole']]);single_error=float(np.max(abs(single['counterterm'])))
    assert single_error<1e-12
    zero=reference([s for n,s in groups['indole']],data['energies']);zero.kos[:]=0;zero.cos[:]=0
    result=product_operator([zero,refs['molecular/H2CO']])
    zero_error=float(np.max(abs(result['operator']-result['target'])))
    assert zero_error<1e-10
    output=dict(status='PASS',host=platform.node(),request=dict(driver_sha256=sha(Path(__file__)),owner_sha256=sha(Path(owner.__file__)),
                bridge_owner_sha256=sha(Path(bridge.__file__)),occupations_sha256=sha(occfile),wavefunction_sha256=sha(wave),
                native_replay_sha256=sha(args.replay/'result.json'),scale=.67,power=6,weights=[1/3]*3,parameter_fitting=False,
                model='Fixed-reference spectral post-CASSCF operator with three-channel reference-partition SCC'),
                indole=dict(reference_eigenvalues_hartree=data['energies'].tolist(),physical_root_indices=indices,
                ensemble_index=d,coefficients=c,operator_hartree=h.real.tolist(),eigenvalues_hartree=e.tolist(),
                Lb_ev=float((e[1]-e[0])*EV),La_ev=float((e[2]-e[0])*EV),La_minus_Lb_ev=float((e[2]-e[1])*EV),
                physical_root_overlap_squared=(abs(u)**2).tolist(),reference_basis_covariance_error_hartree=float(np.max(abs(hr-q.conj().T@h@q))),
                native_energy_replay_error_hartree=replay['native_indole_max_error_hartree'],
                determinant_full_PBE_correlation_error_hartree=replay['native_same_orbital_determinant_error_hartree']),
                products=products,nonproduct_joint_weights_error_hartree=marginal_error,
                general_Hermitian_product_error_hartree=general_error,one_factor_counterterm_error_hartree=single_error,zero_response_error_hartree=zero_error,
                operator_definition='Reference root projectors and coefficients stay fixed in Rayleigh-Ritz diagonalization; this is not a derivative of a variable-weight ensemble energy.')
    assert sha(wave)==output['request']['wavefunction_sha256']
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
