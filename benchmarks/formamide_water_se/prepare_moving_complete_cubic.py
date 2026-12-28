"""Pull back the complete parent F2/F3 and check observable invariance."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chart','path','frame','field','rotation-reference','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.periodic_normal_frame import orthogonal_logarithm
    from matrix_dvr.moving_reference_field import normal_frame_first_jet,stationary_cubic_pullback
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    cfg=json.loads(a.chart.read_text());field=np.load(a.field);archive=np.load(a.frame);z=np.load(a.path)
    tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    path=TerminalAnglePath.from_samples(tree,np.array(cfg['reference_values']),np.array(cfg['active_indices']),z['phi_rad'],z['coordinates_A'],preserve_terminal_profile=True)
    raw=path.evaluate(np.zeros((1,4)),second=True);x=raw['geometry_A'][0];d=raw['tangents'][0];dd=raw['second_derivatives'][0]
    mass=field['masses_amu'];root=np.sqrt(np.repeat(mass,3));q=archive['mass_weighted_frames'][0];nb=q.shape[1];nv=nb+4
    flat='closing_schedule' in archive and str(archive['closing_schedule'])=='flat_endpoint'
    generator=None if flat else orthogonal_logarithm(archive['endpoint_transport_matrix']@archive['bath_exchange'])
    qfirst=normal_frame_first_jet(x,mass,d,dd,q,closing_generator=generator,periodic_axis=3)
    first=np.concatenate([d,(q/root[:,None]).reshape(len(mass),3,nb)],axis=-1)
    second=np.zeros((len(mass),3,nv,nv));second[:,:,:4,:4]=dd
    derivative=(qfirst/root[:,None,None]).reshape(len(mass),3,nb,4)
    second[:,:,:4,4:]=derivative.swapaxes(-1,-2);second[:,:,4:,:4]=derivative
    e=mass_eckart_cartesian_jet(x,x,mass,first,second)
    old=field['coordinates_angstrom']-np.average(field['coordinates_angstrom'],axis=0,weights=mass)
    target=x-np.average(x,axis=0,weights=mass)
    u,_,vt=np.linalg.svd((old*mass[:,None]).T@target);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    de=np.einsum('ias,ab->ibs',e['tangents'],rotation.T).reshape(3*len(mass),nv)
    dde=np.einsum('iast,ab->ibst',e['second_derivatives'],rotation.T).reshape(3*len(mass),nv,nv)
    h=field['F2']*219474.6313705/.529177210903**2;c=field['F3']*219474.6313705/.529177210903**3
    full=stationary_cubic_pullback(h,c,de,dde)
    metric=cartesian_internal_rotation_metric(e['coordinates_angstrom'],mass,e['tangents'],e['second_derivatives'])
    r=eckart_rotational_metric_second(e['coordinates_angstrom'],mass,e['tangents'],e['second_derivatives'])
    model=alpha_from_coordinate_metric(full['force_hessian'],full['cubic'],metric['kinetic_cm'],metric['kinetic_first_cm'],r['rotational_second_cm'])
    delta=retained_alpha_tensor(model,())
    inertia=np.eye(3)*np.einsum('i,ia,ia->',mass,target,target)-np.einsum('i,ia,ib->ab',mass,target,target)
    _,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    principal=axes.T@delta@axes
    reference=json.loads(a.rotation_reference.read_text());background=np.array(reference['source_full_delta_tensor_MHz'])
    error=float(abs(principal-background).max());harmonic=float(abs(full['force_hessian']-archive['parent_force_cm']).max())
    hf=full['force_hessian'][4:,4:];full['force_hessian'][:4,:4]
    response=-np.linalg.solve(hf,full['force_hessian'][4:,:4]);t=np.vstack([np.eye(4),response])
    mean_second=-np.linalg.solve(hf,np.einsum('ijk,ja,kb->iab',full['cubic'][4:],t,t,optimize=True).reshape(nb,-1)).reshape(nb,4,4)
    result=dict(new_QM=0,complete_modes=nv,field_modes_removed=False,
        full_hessian_closure_cm=harmonic,complete_alpha_tensor_invariance_error_MHz=error,
        full_parent_delta_tensor_MHz=principal.tolist(),
        maximum_transverse_water_water_cubic=float(abs(full['cubic'][4:,3,3]).max()),
        maximum_water_induced_transverse_mean_curvature=float(abs(mean_second[:,3,3]).max()),
        convention=full['convention'],
        source_sha256={key:hashlib.sha256(getattr(a,key).read_bytes()).hexdigest() for key in ('chart','path','frame','field','rotation_reference')},
        final_DeltaVib_ready=False,SE_ready=False)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'result.json').exists():raise FileExistsError('Complete transformed field is preserved')
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(a.output/'complete_cubic.npz',H_cm=full['force_hessian'],C_cm=full['cubic'],
        geometry_A=e['coordinates_angstrom'],first=e['tangents'],second=e['second_derivatives'],
        mean_response=response,mean_response_second=mean_second,rotational_delta_tensor_MHz=principal)
    print(json.dumps(result),flush=True)
    if error>1e-5:raise ValueError('Complete field/metric pullback failed rotational-observable invariance')


if __name__=='__main__':main()
