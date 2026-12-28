"""Integrate a frozen local fast-bath model on the actual nuclear quadrature.

All quadrature nodes are evaluated analytically. Checkpoints retain values,
weights and source provenance; no spectrum is an input to this contraction.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,hashlib,time,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.rotational_curvature_vectorized import eckart_rotational_metric_second_vectorized as eckart_rotational_metric_second
from matrix_smith.eckart_jet_vectorized import mass_eckart_cartesian_jet_vectorized
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from frozen_angular_basis import replay_case_basis
from matrix_trinity.stable_ground_rotation import stable_ground_rotation
from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor


def initialize():
    global root,mass,ref,chart,model,metadata,C
    root=ROOT/'eckart_physical_mean_bath';source=np.load(ROOT/'analytic_4D/native_source.npz');label=os.environ.get('IA_ODD_ISOTOPE','parent');mass=np.array(json.loads((ROOT/'isotopologues.json').read_text())['mass_sets'][label]);ref=source['reference_A']
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));model=base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/os.environ.get('IA_ODD_MODEL','eckart_physical_mean_bath/d4_l0.4_r1e-06.json')).read_text()));metadata=json.loads((root/'coordinates.json').read_text());reference=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz');C=reference['reference_C_full'][4:19,4:19,4:19]


def evaluate(points,audit=False,with_inertia=False):
    v=model.evaluate(points);part=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);part['bath_order']=metadata['bath_order'];jets=mean_tree_bath_jets(chart.path,points,v['response'],v['response_first'],part)
    tensors=[];minimum=[];error=0.;inertial=[]
    for k,point in enumerate(points):
        x=jets['geometry_A'][k];D=jets['first'][k].reshape(9,3,21);DD=jets['second'][k].reshape(9,3,21,21)
        local=mass_eckart_cartesian_jet_vectorized(x,x,mass,D[:,:,6:],DD[:,:,6:,6:]);metric=base.cartesian_internal_rotation_metric(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives']);R2=eckart_rotational_metric_second(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives'])['rotational_second_cm'];args=(part['fast_hessian'][k],C,metric['kinetic_cm'],metric['kinetic_first_cm'],R2)
        result=stable_ground_rotation(*args);tensor=result['tensor_MHz']
        if audit:error=max(error,float(abs(tensor-retained_alpha_tensor(alpha_from_coordinate_metric(*args),())).max()))
        if with_inertia:
            from matrix_dvr.inertial_rotation_curvature import inverse_inertia_second
            global_jet=mass_eckart_cartesian_jet_vectorized(x,ref,mass,D[:,:,:6],DD[:,:,:6,:6]);rotation=global_jet['rotation'];inertial.append(inverse_inertia_second(global_jet['coordinates_angstrom'],mass,global_jet['tangents'][:,:,4:6],global_jet['second_derivatives'][:,:,4:6,4:6]))
        else:rotation=mass_eckart_cartesian_jet_vectorized(x,ref,mass,D[:,:,:6])['rotation']
        tensors.append(rotation.T@tensor@rotation);minimum.append(result['frequencies_cm'].min())
    answer=(np.array(tensors),np.array(minimum),error)
    return (*answer,np.array(inertial)) if with_inertia else answer


def calculate(job):
    index,points,path=job;path=Path(path)
    if path.exists():
        cached=np.load(path)
        if not np.allclose(cached['q'],points,rtol=0,atol=1e-13):raise ValueError('Cached quadrature nodes changed')
        return index,'cached'
    start=time.monotonic();tensor,freq,_=evaluate(points);temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,q=points,tensor_MHz=tensor,minimum_frequency_cm=freq);temp.replace(path)
    return index,round(time.monotonic()-start,3)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical contraction only')
    initialize();name=os.environ.get('IA_FAST_CASE','P4_q11_k3_w33_M245');label=os.environ.get('IA_ODD_ISOTOPE','parent');folder=root/('parent' if label=='parent' else 'isotopes/'+label)/name;request=json.loads((folder/'request.json').read_text());nq,_,_,nw=request['quadrature'];M=request['active_contracted_states'];cutoff=max(request['total_quanta_cutoffs']);f=np.load(folder/'fields.npz');states=np.load(folder/f'Q{cutoff}_states.npz')
    basis=replay_case_basis(ROOT,request);q=basis['points'];center=np.argmin(np.linalg.norm(q,axis=1));weighted=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));nb=states['vectors'].shape[0]//M;wave=weighted['values']@(states['active_expansion']@states['vectors'][:,0].reshape(M,nb));rho=np.sum(abs(wave)**2,axis=1)
    reference,_,error=evaluate(np.vstack([np.zeros(4),q[np.argmax(rho)]]),True)
    if error>1e-6:raise ValueError(f'Ground contraction disagrees with complete modal alpha: {error}')
    out=folder/'variable_fast';out.mkdir(exist_ok=True);order=np.argsort(rho)[::-1]
    import inspect
    sources=[ROOT/os.environ.get('IA_ODD_MODEL','eckart_physical_mean_bath/d4_l0.4_r1e-06.json'),ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz',ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json',folder/'fields.npz',folder/f'Q{cutoff}_states.npz']
    sources.extend(Path(inspect.getsourcefile(fn)) for fn in (stable_ground_rotation,mean_tree_bath_jets,base.mass_eckart_cartesian_jet,base.cartesian_internal_rotation_metric,eckart_rotational_metric_second))
    provenance=dict(case=name,isotope=label,masses_amu=mass.tolist(),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},cubic_policy='Complete pure-fast native cubic frozen at parent reference',new_QM=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=provenance:raise ValueError('Changed immutable local-bath integration request')
    base.save(out/'request.json',provenance);base.save(out/'modal_contraction_audit.json',dict(maximum_error_MHz=error))
    np.savez_compressed(out/'quadrature.npz',q=q,weights=rho,order=order,reference_tensor_MHz=reference[0])
    size=32;jobs=[(i,q[order[i:i+size]],str(out/f'{i:06d}.npz')) for i in range(0,len(q),size)]
    with ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:
        for index,seconds in pool.map(calculate,jobs):
            if index%320==0:print(json.dumps(dict(completed=index+size,total=len(q),seconds=seconds)),flush=True)
    tensors=np.empty((len(q),3,3));minfreq=[]
    for i,_,path in jobs:
        z=np.load(path);tensors[order[i:i+size]]=z['tensor_MHz'];minfreq.extend(z['minimum_frequency_cm'])
    mean=np.einsum('g,gab->ab',rho,tensors)-reference[0];report=dict(case=name,isotope=label,variable_fast_correction_MHz=mean.tolist(),normalization=float(rho.sum()),minimum_frequency_cm=float(min(minfreq)),all_quadrature_nodes_evaluated=len(q),new_QM=0,final_DeltaVib_ready=False)
    np.savez_compressed(out/'integral.npz',tensor_MHz=tensors,weights=rho,correction_MHz=mean,reference_tensor_MHz=reference[0]);base.save(out/'integral.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
