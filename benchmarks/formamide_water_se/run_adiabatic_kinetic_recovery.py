"""Replay a saved coupled DVR with the canonical fast kinetic partition.

Only the fast harmonic ZPE is replaced. The frozen BO potential, six-coordinate
metric, rotational vertices, physical measure and two explicit oscillators are
preserved. This is a controlled leading adiabatic model, not a final SE fit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--partition',type=Path,required=True)
    parser.add_argument('--active-total-degree',type=int,default=6)
    parser.add_argument('--active-states',type=int,default=512)
    parser.add_argument('--total-quanta',type=int,default=12)
    parser.add_argument('--prepared-fields',type=Path)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_dvr,matrix_trinity
    overlay=Path(__file__).parent/'runtime'
    matrix_dvr.__path__.insert(0,str(overlay/'matrix_dvr'))
    matrix_trinity.__path__.insert(0,str(overlay/'matrix_trinity'))
    import importlib
    import matrix_dvr.full_metric as full_metric_owner
    importlib.reload(full_metric_owner)
    import matrix_trinity.coupled_bath_galerkin as cb
    importlib.reload(cb)
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
    from matrix_dvr.adiabatic_kinetic import adiabatic_fast_spectrum
    from matrix_trinity.coupled_bath_galerkin import harmonic_bath_matrices,contract_active_quadratic_bath
    from matrix_trinity.native_tensor_projection import evaluate_pruned_product
    from matrix_trinity.tensor_active_metric import active_tensor_field_projection
    from matrix_trinity.lowest_states import lowest_hermitian_states
    from tensor_case_basis import contract_tensor_case
    from scipy.linalg import eigh
    source,out=args.source,args.output;out.mkdir(parents=True,exist_ok=True)
    request=json.loads((source/'request.json').read_text())
    mass=np.array(request['masses_amu']);f=dict(np.load(source/'fields.npz'))
    manifest=dict(source_request_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),
        source_fields_sha256=hashlib.sha256((source/'fields.npz').read_bytes()).hexdigest(),
        partition_sha256=hashlib.sha256(args.partition.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        active_total_degree=args.active_total_degree,active_states=args.active_states,total_quanta=args.total_quanta,
        fast_kinetic_policy='canonical G_ff with matched retained Schur metric',new_QM=0)
    import inspect
    manifest['owner_sha256']={str(Path(inspect.getsourcefile(fn))):
        hashlib.sha256(Path(inspect.getsourcefile(fn)).read_bytes()).hexdigest() for fn in
        (adiabatic_fast_spectrum,cartesian_internal_rotation_metric_grid,
         active_tensor_field_projection,contract_active_quadratic_bath,contract_tensor_case)}
    path=out/'request.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError('Changed nuclear checkpoint request')
    base.save(path,manifest)
    def progress(stage,**kw):
        row=dict(stage=stage,new_QM=0,**kw);base.save(out/'status.json',row);print(json.dumps(row),flush=True)
    cache=out/'fields.npz'
    if args.prepared_fields and not cache.exists():
        previous=json.loads((args.prepared_fields.parent/'request.json').read_text())
        for key in ('source_request_sha256','source_fields_sha256'):
            if previous[key]!=manifest[key]:raise ValueError('Prepared fields have another source')
        for fn in (adiabatic_fast_spectrum,cartesian_internal_rotation_metric_grid):
            name=str(Path(inspect.getsourcefile(fn)))
            if previous['owner_sha256'][name]!=manifest['owner_sha256'][name]:
                raise ValueError('Prepared fast kinetic owner differs')
        prepared=dict(np.load(args.prepared_fields))
        for key in f:
            if key!='ZPE15' and not np.array_equal(f[key],prepared[key]):
                raise ValueError('Prepared replay changed a field other than fast ZPE')
        import shutil
        shutil.copy2(args.prepared_fields,cache)
    if not cache.exists():
        parts=[];offset=0;chunks=out/'fast_chunks';chunks.mkdir(exist_ok=True)
        for path in sorted((source/'geometry_chunks').glob('*.npz')):
            target=chunks/path.name
            if not target.exists():
                z=np.load(path);D=np.concatenate([z['active_first'],z['fast_first'].reshape(-1,len(mass),3,15)],axis=-1)
                G=cartesian_internal_rotation_metric_grid(z['geometry_A'],mass,D)['kinetic_cm']
                spectrum=adiabatic_fast_spectrum(G,z['fast_hessian'],list(range(6,21)))
                np.savez_compressed(target,q=z['q'],zero_point_cm=spectrum['zero_point_cm'])
            z=np.load(target);n=len(z['q'])
            if not np.array_equal(z['q'],f['q'][offset:offset+n]):
                raise ValueError('Geometry source order differs')
            offset+=n;parts.append(z['zero_point_cm'])
            if len(parts)%20==0:progress('canonical_fast_ZPE',completed=offset,total=len(f['q']))
        if offset!=len(f['q']):raise ValueError('Incomplete immutable geometry source')
        f['ZPE15']=np.concatenate(parts);np.savez_compressed(cache,**f)
    else:f=dict(np.load(cache))
    center=int(np.argmin(np.linalg.norm(f['q'],axis=1)))
    G0=f['G'][center,4:6,4:6];H0=f['H2'][center]
    bath=harmonic_bath_matrices(G0,H0,args.total_quanta)
    cq=np.array([[bath['coordinate_second'][i,j][0,0] for j in range(2)] for i in range(2)])
    cp=np.array([[bath['momentum_second'][i,j][0,0] for j in range(2)] for i in range(2)])
    reference_bath=.5*np.einsum('gij,ij->g',f['G'][:,4:6,4:6],cp).real
    reference_bath+=.5*np.einsum('gij,ij->g',f['H2'],cq).real
    angular_request={**request,'active_total_degree':args.active_total_degree}
    keep=[0,1,2,3,6,7,8]
    angular_fields=dict(q=f['q'],G=f['G'][:,keep][:,:,keep],log_volume=f['volume'],ZPE_cm=f['ZPE15'])
    progress('angular_reference_projection')
    angular,R,basis,amplitude=contract_tensor_case(root,angular_request,angular_fields,
        f['BO']+reference_bath,out/'angular',lambda row:print(json.dumps(row),flush=True))
    M=min(args.active_states,len(R))
    if (out/'angular_expansion.npy').exists():C=np.load(out/'angular_expansion.npy')
    elif M==len(R):C=np.eye(M);np.save(out/'angular_expansion.npy',C)
    else:
        _,C=eigh(angular.hamiltonian_cm,subset_by_index=(0,M-1));np.save(out/'angular_expansion.npy',C)
    T=R@C
    u=amplitude[:,None]*evaluate_pruned_product(basis['labels'],basis['values_axes'],T)
    p=[]
    for axis in range(4):
        tables=list(basis['values_axes']);tables[axis]=basis['momenta_axes'][axis]
        value=amplitude[:,None]*evaluate_pruned_product(basis['labels'],tables,T)
        value-=1j*basis['log_envelope_gradient'][:,axis,None]*u;p.append(value)
    p=np.stack(p,axis=1)
    checkpoint=out/'coupled_operator.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as stream:coupled=pickle.load(stream)
    else:
        projection=active_tensor_field_projection(basis['core'],basis['values_axes'],basis['momenta_axes'],
            amplitude,basis['log_envelope_gradient'],T)
        count=[0]
        def project(left,field,right):
            count[0]+=1
            if count[0]%10==0:progress('coupled_field_projection',completed=count[0])
            return projection(left,field,right)
        coupled=contract_active_quadratic_bath(u,p,f['G'],f['BO']+f['ZPE15']-f['ZPE15'][center],
            f['H2'],G0,H0,maximum_total_quanta=args.total_quanta,measure='weak',assembly='tensor',
            maximum_bytes=64*1024**3,basis_overlap=np.eye(M),field_projection=project,
            active_rotation_bath_gradient_cm=f['ar'],bath_rotation_bath_gradient_cm=f['br'],
            rotation_bath_gradient_cm=f['rr'],complete_rotational_metric=True)
        with checkpoint.open('wb') as stream:pickle.dump(coupled,stream,protocol=5)
    progress('six_coordinate_J0',dimension=coupled.hamiltonian_cm.shape[0])
    path=out/'states.npz'
    if path.exists():states=dict(np.load(path))
    else:
        states=lowest_hermitian_states(coupled.hamiltonian_cm,state_count=6)
        np.savez_compressed(path,**{k:v for k,v in states.items() if k!='refinements'})
    e=states['energies'];psi=states['vectors'][:,0]
    part=np.load(args.partition);fixed=part['full_retained_tensor_MHz']-part['reduced_retained_tensor_MHz']
    from matrix_trinity.rotational_product import product_rotation_operator
    from matrix_rovib.native_rotor import angular_momentum_operators
    from scipy.sparse.linalg import LinearOperator,lobpcg
    full=product_rotation_operator(coupled,angular_momentum_operators(1),fixed_quadratic=fixed/29979.2458)
    checkpoint=out/'J1_checkpoint.npz'
    X=(np.load(checkpoint)['vectors'] if checkpoint.exists() else
       np.einsum('v,rk->vrk',psi,np.eye(3)).reshape(-1,3))
    diagonal=np.maximum(np.real(full.diagonal_values)-e[0],1.)
    pre=LinearOperator(full.shape,matvec=lambda x:x/diagonal,matmat=lambda x:x/diagonal[:,None],dtype=complex)
    for batch in range(30):
        levels,X=lobpcg(full,X,M=pre,largest=False,tol=1e-9,maxiter=100)
        order=np.argsort(levels);levels,X=levels[order],X[:,order]
        residual=np.linalg.norm(full@X-X*levels,axis=0)
        np.savez_compressed(checkpoint,vectors=X,energies_cm=levels,residuals_cm=residual)
        progress('six_coordinate_J1',batch=batch,dimension=full.shape[0],maximum_residual_cm=float(residual.max()))
        if residual.max()<1e-8:break
    if residual.max()>=1e-8:raise RuntimeError('Resume native J1 checkpoint')
    lo,mid,hi=(levels-e[0])*29979.2458
    ABC=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2
    Be=np.linalg.eigvalsh(part['equilibrium_tensor_MHz'])[::-1]
    wave=u@psi.reshape(M,coupled.bath_dimension);rho=np.sum(abs(wave)**2,axis=1)
    base.save(out/'result.json',dict(new_QM=0,final_DeltaVib_ready=False,ABC_MHz=ABC,
        DeltaVib_MHz=ABC-Be,J0_residual_cm=float(states['residuals'].max()),
        J1_residual_cm=float(residual.max()),q_RMS_degrees=np.degrees(np.sqrt(rho@f['q']**2)),
        gaps_cm=e-e[0],model='six explicit odd coordinates, canonical fifteen-mode fast ZPE, matched full VPT2 minus six-coordinate reference',
        limitations='Leading adiabatic fast elimination and frozen-in-oscillator metric. Numerical convergence and extra paired-fast DVR replacement are not claimed.'))
    progress('parent_control_complete',result=str(out/'result.json'))


if __name__=='__main__':main()
