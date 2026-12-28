"""Controlled four-LAM / seventeen-oscillator nuclear Hamiltonian replay.

All transverse coordinates are explicit in a downward-closed weighted Fock
space. Natural transverse coordinates avoid an additional conditional shear.
The full kinetic matrix, rotation blocks and full measure are retained at the
bath origin. Bath-displacement metric derivatives are omitted by this defined
model, and the harmonic counterterm makes exactly the same omission.
No electronic calculation or fitted spectroscopic offset is introduced.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','model','surface','partition','output','shared-cache'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--active-total-degree',type=int,default=6)
    parser.add_argument('--active-states',type=int,default=128)
    parser.add_argument('--occupation-budget',type=int,default=12)
    parser.add_argument('--even-weight',type=int,default=6)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_dvr,matrix_smith,matrix_trinity
    overlay=Path(__file__).parent/'runtime'
    for package,name in [(matrix_dvr,'matrix_dvr'),(matrix_smith,'matrix_smith'),(matrix_trinity,'matrix_trinity')]:
        package.__path__.insert(0,str(overlay/name))
    import matrix_smith.eckart_jet as ej
    import matrix_dvr.full_metric as fm
    import matrix_trinity.coupled_bath_galerkin as cb
    for module in (ej,fm,cb):importlib.reload(module)
    from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
    from matrix_dvr.schur_bath import conditional_quadratic_bath
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_trinity.frozen_bath_reference import frozen_bath_reference_jets,potential_reference_jets
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    from matrix_trinity.harmonic_occupations import weighted_harmonic_occupations
    from matrix_trinity.native_tensor_projection import evaluate_pruned_product
    from matrix_trinity.tensor_active_metric import active_tensor_field_projection
    from matrix_trinity.lowest_states import lowest_hermitian_states
    from tensor_case_basis import contract_tensor_case
    from scipy.linalg import eigh

    source,out,shared=args.source,args.output,args.shared_cache
    out.mkdir(parents=True,exist_ok=True);shared.mkdir(parents=True,exist_ok=True)
    req=json.loads((source/'request.json').read_text());mass=np.array(req['masses_amu'])
    if sha(args.model)!=req['model_sha256'] or sha(args.surface)!=req['minimum_surface_sha256']:
        raise ValueError('Frozen electronic model changed')
    model=base.PeriodicQuadraticBath.from_dict(json.loads(args.model.read_text()))
    surface=periodic_surface_from_dict(json.loads(args.surface.read_text()))
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((root/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    part=np.load(args.partition);reference=part['reference_geometry_A'];seed=np.load(source/'fields.npz')
    order=np.r_[15,16,np.arange(15)];eye=np.eye(4,dtype=int)
    owners=(frozen_bath_reference_jets,weighted_harmonic_occupations,cb.contract_active_quadratic_bath,
            fm.cartesian_internal_rotation_metric_grid,ej.mass_eckart_first_grid,active_tensor_field_projection,
            mean_tree_bath_jets,contract_tensor_case)
    common=dict(source_request_sha256=sha(source/'request.json'),source_fields_sha256=sha(source/'fields.npz'),
        model_sha256=sha(args.model),surface_sha256=sha(args.surface),partition_sha256=sha(args.partition),
        driver_sha256=sha(__file__),owner_sha256={str(Path(inspect.getsourcefile(f))):sha(inspect.getsourcefile(f)) for f in owners},
        transverse_chart='fixed natural displacements in selected-then-fast order',
        metric_model='complete G(a,b=0), all 21 vibrational coordinates explicit',new_QM=0)
    manifest={**common,'active_total_degree':args.active_total_degree,'active_states':args.active_states,
              'occupation_budget':args.occupation_budget,'even_weight':args.even_weight}
    def freeze(path,item):
        if path.exists() and json.loads(path.read_text())!=item:raise ValueError('Changed checkpoint provenance: '+str(path))
        base.save(path,item)
    freeze(out/'request.json',manifest);freeze(shared/'source_manifest.json',common)
    def progress(stage,**kw):
        row=dict(stage=stage,new_QM=0,**kw);base.save(out/'status.json',row);print(json.dumps(row),flush=True)

    def field_values(points,geometry=None):
        v=model.evaluate(points);p=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16])
        p['bath_order']=np.array(req['bath_order'])
        if geometry is None:
            raw=mean_tree_bath_jets(chart.path,points,v['response'],v['response_first'],p,second=False)
            x=raw['geometry_A'];D=raw['first'].reshape(-1,len(mass),3,21)
        else:
            x=geometry['geometry_A'];D=np.concatenate([geometry['active_first'],
                geometry['fast_first'].reshape(-1,len(mass),3,15)],axis=-1)
            if not np.allclose(p['fast_hessian'],geometry['fast_hessian'],atol=1e-6,rtol=1e-10):
                raise ValueError('Cached geometry belongs to another transverse field')
        D=D.copy();D[...,4:6]-=np.einsum('piab,pbs->pias',D[...,6:],p['conditional_response'])
        aligned=ej.mass_eckart_first_grid(x,reference,mass,D)
        metric=fm.cartesian_internal_rotation_metric_grid(aligned['coordinates_angstrom'],mass,aligned['tangents'])
        sign,log=np.linalg.slogdet(metric['kinetic_cm'])
        if np.any(sign<=0):raise ValueError('Nonpositive complete field metric')
        return dict(q=np.asarray(points),G=metric['kinetic_cm'],log_volume=-.5*log,
                    H=v['hessian'][:,order[:,None],order[None,:]])

    reference_path=shared/'reference.npz'
    if not reference_path.exists():
        v=model.evaluate(np.zeros((1,4)),second=True)
        p=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);p['bath_order']=np.array(req['bath_order'])
        raw=mean_tree_bath_jets(chart.path,np.zeros((1,4)),v['response'],v['response_first'],p,response_second=v['response_second'])
        canonical=ej.mass_eckart_cartesian_jet(raw['geometry_A'][0],reference,mass,
            raw['first'][0].reshape(len(mass),3,21),raw['second'][0].reshape(len(mass),3,21,21))
        D=canonical['tangents'];DD=canonical['second_derivatives']
        M=np.eye(17);M[2:,:2]=p['conditional_response'][0];Mi=np.linalg.inv(M)
        J=np.eye(21);J[4:,4:]=Mi;S=np.zeros((21,21,21))
        for s in range(4):
            mp=np.zeros((17,17));mp[2:,:2]=p['conditional_response_first'][0,:,:,s]
            S[4:,s,4:]=S[4:,4:,s]=-Mi@mp@Mi
        Dn=np.einsum('ias,st->iat',D,J)
        DDn=np.einsum('iabc,bs,ct->iast',DD,J,J)+np.einsum('iab,bst->iast',D,S)
        Ha,Ca,potential_audit=potential_reference_jets(
            lambda points,derivative:surface.evaluate(points,derivative,allow_extrapolation=True),np.zeros(4))
        Hb=v['hessian'][0][order[:,None],order[None,:]]
        Hb1=v['hessian_first'][0][order[:,None],order[None,:],:]
        jets=frozen_bath_reference_jets(canonical['coordinates_angstrom'],mass,Dn,DDn,Ha,Ca,Hb,Hb1)
        audit=dict(new_QM=0,derivatives=[],potential_jet=potential_audit)
        for h in (.002,.001):
            points=np.vstack([h*a for a in eye]+[-h*a for a in eye]);g=field_values(points)['G'];g0=jets['G']
            dg=(g[:4]-g[4:])/(2*h);d2=(g[:4,-3:,-3:]+g[4:,-3:,-3:]-2*g0[-3:,-3:])/h**2
            audit['derivatives'].append(dict(step=h,G1_error=float(abs(dg-jets['G1'][:,:,:4].transpose(2,0,1)).max()),
                R2_diagonal_error=float(abs(d2-np.stack([jets['R2'][:,:,i,i] for i in range(4)])).max())))
        # Reference jets, rather than finite differences, define the model.
        # Finite differences are an independent check at two diminishing steps.
        if audit['derivatives'][-1]['G1_error']>max(1e-4,1e-5*abs(jets['G1']).max()):
            raise ValueError('Field and reference kinetic first jets disagree')
        if audit['derivatives'][-1]['R2_diagonal_error']>1e-3:
            raise ValueError('Field and reference rotational curvature disagree')
        reduced=alpha_from_coordinate_metric(jets['H'],jets['C'],jets['G'],jets['G1'],jets['R2'])
        omitted=tuple(np.flatnonzero(reduced['frequencies_cm']<0));counter=retained_alpha_tensor(reduced,omitted)
        error=float(abs(reduced['frequencies_cm']-part['full_frequencies_cm']).max())
        audit.update(full_harmonic_frequency_error_cm=error,omitted_observable_rows=list(map(int,omitted)),
                     counterterm_tensor_MHz=counter.tolist(),active_hessian=Ha.tolist())
        base.save(shared/'reference_audit.json',audit)
        if error>.01:raise ValueError('Explicit Hamiltonian does not preserve the reference harmonic field')
        np.savez_compressed(reference_path,**{k:v for k,v in jets.items() if isinstance(v,np.ndarray)},
            counterterm_tensor_MHz=counter,full_retained_tensor_MHz=part['full_retained_tensor_MHz'],
            equilibrium_tensor_MHz=part['equilibrium_tensor_MHz'],reference_fast_tangents=Dn[...,4:])
    ref=np.load(reference_path)
    path=shared/'fields.npz'
    if not path.exists():
        chunks=shared/'chunks';chunks.mkdir(exist_ok=True);collected={k:[] for k in ('q','G','H','log_volume')};offset=0
        for p in sorted((source/'geometry_chunks').glob('*.npz')):
            dest=chunks/p.name
            if not dest.exists():
                z=dict(np.load(p));values=field_values(z['q'],z)
                np.savez_compressed(dest,**values)
            z=np.load(dest);n=len(z['q'])
            if not np.array_equal(z['q'],seed['q'][offset:offset+n]):raise ValueError('Field quadrature order changed')
            offset+=n
            for key in collected:collected[key].append(z[key])
            if len(collected['q'])%20==0:progress('full_transverse_fields',completed=offset,total=len(seed['q']))
        if offset!=len(seed['q']):raise ValueError('Incomplete saved geometry source')
        np.savez_compressed(path,**{k:np.concatenate(v) for k,v in collected.items()},BO=seed['BO'])
    fields=np.load(path);center=int(np.argmin(np.linalg.norm(fields['q'],axis=1)))
    G0=fields['G'][center,4:21,4:21];H0=fields['H'][center]
    normal=cb.harmonic_bath_matrices(G0,H0,0)
    modes=np.einsum('iab,bc->iac',ref['reference_fast_tangents'],normal['coordinate_map'])
    _,_,axes=np.linalg.svd(reference-reference.mean(axis=0));normal_axis=axes[-1]
    outplane=np.einsum('iab,a->ib',modes,normal_axis)
    fraction=np.einsum('i,ib,ib->b',mass,outplane,outplane)/np.einsum('i,iab,iab->b',mass,modes,modes)
    if np.max(np.minimum(fraction,1-fraction))>1e-7:raise ValueError('Reference fast modes do not have definite reflection parity')
    odd=fraction>.5
    if odd.sum()!=2:raise ValueError('Expected exactly two transverse odd modes')
    weights=np.where(odd,1,args.even_weight)
    occupations=weighted_harmonic_occupations(weights,args.occupation_budget)
    base.save(out/'basis.json',dict(weights=weights.tolist(),occupations=occupations,
        odd_normal_modes=np.flatnonzero(odd).tolist(),fast_frequencies_cm=normal['frequencies_cm'].tolist(),
        numerical_convergence_claimed=False))
    if args.prepare_only:progress('reference_and_fields_ready',bath_states=len(occupations));return
    bath=cb.harmonic_bath_matrices(G0,H0,args.occupation_budget,occupations=occupations)
    qmap,pmap=bath['coordinate_map'],bath['momentum_map']
    qq=qmap@qmap.T/2;pp=pmap@pmap.T/2
    scalar=.5*np.einsum('gij,ij->g',fields['G'][:,4:21,4:21],pp)
    scalar+=.5*np.einsum('gij,ij->g',fields['H'],qq)
    areq={**req,'active_total_degree':args.active_total_degree};keep=[0,1,2,3,21,22,23]
    af=dict(q=fields['q'],G=fields['G'][:,keep][:,:,keep],log_volume=fields['log_volume'],ZPE_cm=np.zeros(len(scalar)))
    progress('angular_reference_projection')
    angular,R,basis,amplitude=contract_tensor_case(root,areq,af,fields['BO']+scalar,
        shared/f'angular_P{args.active_total_degree}',lambda row:print(json.dumps(row),flush=True))
    M=args.active_states
    if not 1<=M<=len(R):raise ValueError('Angular contraction exceeds the full trial basis')
    expansion=out/'angular_expansion.npy'
    if expansion.exists():C=np.load(expansion)
    elif M==len(R):C=np.eye(M);np.save(expansion,C)
    else:_,C=eigh(angular.hamiltonian_cm,subset_by_index=(0,M-1));np.save(expansion,C)
    T=R@C;u=amplitude[:,None]*evaluate_pruned_product(basis['labels'],basis['values_axes'],T);p=[]
    for s in range(4):
        tables=list(basis['values_axes']);tables[s]=basis['momenta_axes'][s]
        p.append(amplitude[:,None]*evaluate_pruned_product(basis['labels'],tables,T)
                 -1j*basis['log_envelope_gradient'][:,s,None]*u)
    p=np.stack(p,axis=1)
    operator_path=out/'coupled_operator.pkl'
    if operator_path.exists():
        with operator_path.open('rb') as stream:coupled=pickle.load(stream)
    else:
        raw_projection=active_tensor_field_projection(basis['core'],basis['values_axes'],basis['momenta_axes'],
            amplitude,basis['log_envelope_gradient'],R)
        cache=shared/f'projected_fields_P{args.active_total_degree}';cache.mkdir(exist_ok=True);count=[0]
        def project(left,field,right):
            key=hashlib.sha256(str((left,right)).encode()+np.ascontiguousarray(field).tobytes()).hexdigest();path=cache/(key+'.npy')
            if path.exists():value=np.load(path)
            else:
                value=raw_projection(left,field,right);np.save(path,value)
            count[0]+=1
            if count[0]%25==0:progress('all_transverse_projection',completed=count[0])
            return C.conj().T@value@C
        coupled=cb.contract_active_quadratic_bath(u,p,fields['G'],fields['BO'],fields['H'],G0,H0,
            maximum_total_quanta=args.occupation_budget,bath_occupations=occupations,measure='weak',assembly='tensor',
            basis_overlap=np.eye(M),field_projection=project,maximum_bytes=64*1024**3)
        with operator_path.open('wb') as stream:pickle.dump(coupled,stream,protocol=5)
    state_path=out/'states.npz';progress('all_transverse_J0',dimension=coupled.hamiltonian_cm.shape[0])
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
    report=dict(new_QM=0,final_DeltaVib_ready=False,ABC_MHz=ABC,DeltaVib_MHz=ABC-Be,
        hybrid_rotational_tensor_MHz=tensor,intrinsic_rotational_tensor_MHz=rotation['tensor_cm']*29979.2458,
        q_RMS_degrees=np.degrees(np.sqrt(rho@fields['q']**2)),gaps_cm=state['energies']-energy,
        J0_residual_cm=float(state['residuals'].max()),rotation_response_residual_cm=rotation['response_residual_norm_cm'],
        active_states=M,bath_states=len(occupations),vibrational_dimension=21,
        scope='Isolated-band J-squared coefficient with the full coupled resolvent; finite-J extraction and numerical convergence not claimed',
        limitations='Metric frozen in transverse displacement. Natural versus conditional chart equivalence has not been demonstrated beyond the matched reference.')
    base.save(out/'result.json',report);progress('explicit_transverse_control_complete',result=str(out/'result.json'))


if __name__=='__main__':main()
