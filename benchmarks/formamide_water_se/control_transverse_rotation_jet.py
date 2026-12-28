"""Control omitted transverse rotational derivatives on saved coupled states.

This does not change the potential or zero-J Hamiltonian. It adds the complete
reference-local rotational jet and replaces its VPT2 counterterm consistently.
Mixed active/transverse fields use a declared periodic sine extension.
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('case','source','shared-cache','model','partition','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_dvr,matrix_smith,matrix_trinity
    for package in (matrix_dvr,matrix_smith,matrix_trinity):
        package.__path__.insert(0,str(Path(__file__).parent/'runtime'/package.__name__))
    import matrix_dvr.full_metric as fm
    import matrix_smith.eckart_jet as ej
    import matrix_trinity.coupled_bath_galerkin as cb
    for module in (fm,ej,cb):importlib.reload(module)
    from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
    from matrix_dvr.schur_bath import conditional_quadratic_bath
    from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
    from matrix_trinity.transverse_rotation_jet import complete_transverse_rotation_jet,transverse_rotational_reference_jets
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    from matrix_trinity.native_tensor_projection import evaluate_pruned_product
    from tensor_case_basis import tensor_case_basis
    import inspect
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    request=json.loads((args.source/'request.json').read_text());mass=np.array(request['masses_amu'])
    if sha(args.model)!=request['model_sha256']:raise ValueError('Frozen potential changed')
    provenance=dict(case_request_sha256=sha(args.case/'request.json'),states_sha256=sha(args.case/'states.npz'),
        reference_sha256=sha(args.shared_cache/'reference.npz'),driver_sha256=sha(__file__),
        owner_sha256=sha(inspect.getsourcefile(complete_transverse_rotation_jet)),new_QM=0,
        model='Reference-local full rotational jet; zero-J bath metric and volume frozen',
        mixed_field_extension='sin(active_angles)',diagnostic_only=True)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=provenance:
        raise ValueError('Rotational control checkpoint changed')
    base.save(out/'request.json',provenance)
    if (out/'result.json').exists():return
    ref=np.load(args.shared_cache/'reference.npz');part=np.load(args.partition)
    model=base.PeriodicQuadraticBath.from_dict(json.loads(args.model.read_text()))
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((root/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    values=model.evaluate(np.zeros((1,4)),second=True)
    conditional=conditional_quadratic_bath(values['hessian'],values['hessian_first'],[15,16]);conditional['bath_order']=request['bath_order']
    raw=mean_tree_bath_jets(chart.path,np.zeros((1,4)),values['response'],values['response_first'],conditional,response_second=values['response_second'])
    canonical=ej.mass_eckart_cartesian_jet(raw['geometry_A'][0],part['reference_geometry_A'],mass,
        raw['first'][0].reshape(len(mass),3,21),raw['second'][0].reshape(len(mass),3,21,21))
    M=np.eye(17);M[2:,:2]=conditional['conditional_response'][0];Mi=np.linalg.inv(M)
    J=np.eye(21);J[4:,4:]=Mi;S=np.zeros((21,21,21))
    for s in range(4):
        mp=np.zeros((17,17));mp[2:,:2]=conditional['conditional_response_first'][0,:,:,s]
        S[4:,s,4:]=S[4:,4:,s]=-Mi@mp@Mi
    D=np.einsum('ias,st->iat',canonical['tangents'],J)
    DD=np.einsum('iabc,bs,ct->iast',canonical['second_derivatives'],J,J)+np.einsum('iab,bst->iast',canonical['tangents'],S)
    metric=fm.cartesian_internal_rotation_metric(canonical['coordinates_angstrom'],mass,D,DD)
    R2=eckart_rotational_metric_second(canonical['coordinates_angstrom'],mass,D,DD)['rotational_second_cm']
    error=float(abs(metric['kinetic_cm']-ref['G']).max())
    active_error=float(abs(metric['kinetic_first_cm'][:,:,:4]-ref['G1'][:,:,:4]).max())
    if max(error,active_error)>1e-7:raise ValueError('Rotational jet and frozen model references differ')
    first,second=transverse_rotational_reference_jets(ref['G1'],metric['kinetic_first_cm'],R2,4)
    counter_result=alpha_from_coordinate_metric(ref['H'],ref['C'],ref['G'],first,second)
    counter=retained_alpha_tensor(counter_result,tuple(np.flatnonzero(counter_result['frequencies_cm']<0)))
    with (args.case/'coupled_operator.pkl').open('rb') as stream:coupled=pickle.load(stream)
    case_request=json.loads((args.case/'request.json').read_text());degree=case_request.get('active_total_degree',6)
    basis=tensor_case_basis(root,{**request,'active_total_degree':degree})
    fields=np.load(args.shared_cache/'fields.npz');center=int(np.argmin(np.linalg.norm(fields['q'],axis=1)))
    C=np.load(args.case/'angular_expansion.npy');R=np.load(args.shared_cache/f'angular_P{degree}/tensor_operators/R.npy')
    amplitude=np.exp(.5*(fields['log_volume']-fields['log_volume'][center])+basis['log_envelope_ratio'])
    u=amplitude[:,None]*evaluate_pruned_product(basis['labels'],basis['values_axes'],R@C)
    p=[];q=[]
    for s in range(4):
        tables=list(basis['values_axes']);tables[s]=basis['momenta_axes'][s]
        pu=amplitude[:,None]*evaluate_pruned_product(basis['labels'],tables,R@C)-1j*basis['log_envelope_gradient'][:,s,None]*u
        value=u.conj().T@pu;p.append((value+value.conj().T)/2)
        q.append(u.conj().T@(np.sin(fields['q'][:,s,None])*u))
    bath=cb.harmonic_bath_matrices(fields['G'][center,4:21,4:21],fields['H'][center],
        max(map(sum,coupled.occupations)),occupations=coupled.occupations)
    completed=complete_transverse_rotation_jet(coupled,p,q,bath,metric['kinetic_first_cm'],R2)
    if completed.hamiltonian_cm is not coupled.hamiltonian_cm:raise ValueError('Zero-J model changed')
    state=np.load(args.case/'states.npz');energy=state['energies'][0];psi=state['vectors'][:,0]
    print(json.dumps(dict(stage='reference_local_rotational_response',new_QM=0)),flush=True)
    rotation=completed.rotational_tensor(energy,psi)
    tensor=rotation['tensor_cm']*29979.2458+ref['full_retained_tensor_MHz']-counter
    abc=np.linalg.eigvalsh(tensor)[::-1];be=np.linalg.eigvalsh(ref['equilibrium_tensor_MHz'])[::-1]
    baseline=json.loads((args.case/'result.json').read_text())
    result=dict(ABC_MHz=abc,DeltaVib_MHz=abc-be,change_from_frozen_MHz=abc-np.array(baseline['ABC_MHz']),
        counterterm_tensor_MHz=counter,hybrid_rotational_tensor_MHz=tensor,
        reference_G_error_cm=error,reference_G1_active_error_cm=active_error,
        rotation_response_residual_cm=rotation['response_residual_norm_cm'],
        active_states=coupled.active_dimension,bath_states=coupled.bath_dimension,
        final_DeltaVib_ready=False,diagnostic_only=True,new_QM=0,
        limitations='Reference-local periodic rotational extension; full field variation and numerical convergence unverified')
    base.save(out/'result.json',result);print(json.dumps(result,default=lambda x:x.tolist()),flush=True)


if __name__=='__main__':main()
