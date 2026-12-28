"""Refine an explicit transverse calculation without rebuilding frozen fields.

Consumes the original driver's immutable shared checkpoint and its field
projections. Only angular contraction and oscillator occupation weights change.
Missing projections are rejected rather than silently rebuilt.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','shared-cache','baseline','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--active-states',type=int,required=True)
    parser.add_argument('--weights',type=int,nargs='+',required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_trinity
    matrix_trinity.__path__.insert(0,str(Path(__file__).parent/'runtime/matrix_trinity'))
    import matrix_trinity.coupled_bath_galerkin as cb
    importlib.reload(cb)
    from matrix_trinity.harmonic_occupations import weighted_harmonic_occupations
    from matrix_trinity.native_tensor_projection import evaluate_pruned_product
    from matrix_trinity.lowest_states import lowest_hermitian_states
    from scipy.linalg import eigh
    from tensor_case_basis import tensor_case_basis

    shared=args.shared_cache;out=args.output;out.mkdir(parents=True,exist_ok=True)
    common=json.loads((shared/'source_manifest.json').read_text())
    baseline=json.loads((args.baseline/'request.json').read_text())
    if any(baseline.get(k)!=v for k,v in common.items()):
        raise ValueError('Baseline and shared provenance disagree')
    for path,digest in common['owner_sha256'].items():
        if sha(path)!=digest:raise ValueError('Frozen owner changed: '+path)
    if sha(Path(__file__).with_name('run_explicit_transverse.py'))!=common['driver_sha256']:
        raise ValueError('Frozen preparation driver changed')
    for name,key in [('request.json','source_request_sha256'),('fields.npz','source_fields_sha256')]:
        if sha(args.source/name)!=common[key]:raise ValueError('Source checkpoint changed')
    degree=baseline['active_total_degree'];budget=baseline['occupation_budget'];M=args.active_states
    cache=shared/f'angular_P{degree}'/'tensor_operators'
    provenance=dict(shared_manifest_sha256=sha(shared/'source_manifest.json'),
        reference_sha256=sha(shared/'reference.npz'),fields_sha256=sha(shared/'fields.npz'),
        angular_H_sha256=sha(cache/'H.npy'),angular_R_sha256=sha(cache/'R.npy'),
        driver_sha256=sha(__file__),active_states=M,weights=args.weights,budget=budget,new_QM=0)
    manifest=out/'request.json'
    if manifest.exists() and json.loads(manifest.read_text())!=provenance:
        raise ValueError('Refinement checkpoint provenance changed')
    base.save(manifest,provenance)
    def progress(stage,**kw):
        row=dict(stage=stage,new_QM=0,**kw);base.save(out/'status.json',row)
        print(json.dumps(row),flush=True)
    request=json.loads((args.source/'request.json').read_text())
    basis=tensor_case_basis(root,{**request,'active_total_degree':degree})
    fields=np.load(shared/'fields.npz');ref=np.load(shared/'reference.npz')
    if not np.allclose(basis['points'],fields['q'],atol=32*np.finfo(float).eps*np.pi,rtol=0):
        raise ValueError('Frozen quadrature differs')
    H=np.load(cache/'H.npy');R=np.load(cache/'R.npy')
    if not 1<=M<=len(R):raise ValueError('Invalid angular contraction')
    expansion=out/'angular_expansion.npy'
    if expansion.exists():C=np.load(expansion)
    else:
        _,C=eigh(H,subset_by_index=(0,M-1));np.save(expansion,C)
    center=int(np.argmin(np.linalg.norm(fields['q'],axis=1)))
    amplitude=np.exp(.5*(fields['log_volume']-fields['log_volume'][center])+basis['log_envelope_ratio'])
    T=R@C;u=amplitude[:,None]*evaluate_pruned_product(basis['labels'],basis['values_axes'],T)
    momenta=[]
    for s in range(4):
        tables=list(basis['values_axes']);tables[s]=basis['momenta_axes'][s]
        momenta.append(amplitude[:,None]*evaluate_pruned_product(basis['labels'],tables,T)
            -1j*basis['log_envelope_gradient'][:,s,None]*u)
    occupations=weighted_harmonic_occupations(args.weights,budget)
    G0=fields['G'][center,4:21,4:21];H0=fields['H'][center]
    bath=cb.harmonic_bath_matrices(G0,H0,budget,occupations=occupations)
    base.save(out/'basis.json',dict(weights=args.weights,occupations=occupations,
        fast_frequencies_cm=bath['frequencies_cm'],numerical_convergence_claimed=False))
    operator=out/'coupled_operator.pkl'
    if operator.exists():
        with operator.open('rb') as stream:coupled=pickle.load(stream)
    else:
        count=[0]
        def project(left,field,right):
            key=hashlib.sha256(str((left,right)).encode()+np.ascontiguousarray(field).tobytes()).hexdigest()
            path=shared/f'projected_fields_P{degree}'/(key+'.npy')
            if not path.exists():raise ValueError('Frozen field projection missing: '+str(path))
            value=np.load(path);count[0]+=1
            if count[0]%100==0:progress('reuse_field_projections',completed=count[0])
            return C.conj().T@value@C
        coupled=cb.contract_active_quadratic_bath(u,np.stack(momenta,axis=1),fields['G'],fields['BO'],
            fields['H'],G0,H0,maximum_total_quanta=budget,bath_occupations=occupations,
            measure='weak',assembly='tensor',basis_overlap=np.eye(M),field_projection=project,
            maximum_bytes=64*1024**3)
        with operator.open('wb') as stream:pickle.dump(coupled,stream,protocol=5)
    progress('all_transverse_J0',dimension=coupled.hamiltonian_cm.shape[0])
    state_path=out/'states.npz'
    if state_path.exists():state=dict(np.load(state_path))
    else:
        state=lowest_hermitian_states(coupled.hamiltonian_cm,state_count=6)
        np.savez_compressed(state_path,**{k:v for k,v in state.items() if k!='refinements'})
    energy=state['energies'][0];psi=state['vectors'][:,0]
    progress('all_transverse_rotational_response')
    rotation=coupled.rotational_tensor(energy,psi)
    tensor=rotation['tensor_cm']*29979.2458+ref['full_retained_tensor_MHz']-ref['counterterm_tensor_MHz']
    ABC=np.linalg.eigvalsh(tensor)[::-1];Be=np.linalg.eigvalsh(ref['equilibrium_tensor_MHz'])[::-1]
    wave=u@psi.reshape(M,len(occupations));rho=np.sum(abs(wave)**2,axis=1)
    probability=abs(psi.reshape(M,len(occupations)))**2
    occ=np.array(occupations);bath_population=probability.sum(axis=0)
    report=dict(new_QM=0,final_DeltaVib_ready=False,ABC_MHz=ABC,DeltaVib_MHz=ABC-Be,
        hybrid_rotational_tensor_MHz=tensor,intrinsic_rotational_tensor_MHz=rotation['tensor_cm']*29979.2458,
        q_RMS_degrees=np.degrees(np.sqrt(rho@fields['q']**2)),gaps_cm=state['energies']-energy,
        J0_residual_cm=float(state['residuals'].max()),rotation_response_residual_cm=rotation['response_residual_norm_cm'],
        weighted_boundary_population=float(bath_population[occ@np.array(args.weights)==budget].sum()),
        mean_occupation=bath_population@occ,angular_last16_population=float(probability[-16:].sum()),
        active_states=M,bath_states=len(occupations),vibrational_dimension=21,
        scope='Isolated-band J-squared coefficient; finite-J and convergence not claimed',
        limitations='Metric frozen in transverse displacement; chart equivalence beyond reference unverified')
    base.save(out/'result.json',report);progress('explicit_refinement_complete',result=str(out/'result.json'))


if __name__=='__main__':main()
