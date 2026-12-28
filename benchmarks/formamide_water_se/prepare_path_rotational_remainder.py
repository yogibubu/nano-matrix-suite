"""Match a prescribed multi-angle path to its full-field rotational remainder.

The electronic field is retained in full. Only the rotational observable of
the explicit path's local model is subtracted. This partition leaves frozen
transverse geometry and missing variable fast-bath rotation as approximations.
"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chart','path','source','field','surface','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified remote compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
    from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    cfg=json.loads(a.chart.read_text())
    tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices'])
    src=np.load(a.source);field=np.load(a.field);order=src['coordinate_order']
    x=tree.geometry(q0);mass=field['masses_amu'];jet=tree.cartesian_jet(x)
    H=src['hessian_hartree'][0]*219474.6313705
    C=field['native_cubic_hartree']*219474.6313705
    D=jet['tangent'][:,order].reshape(len(mass),3,len(order))
    DD=jet['second'][:,order[:,None],order[None,:]].reshape(len(mass),3,len(order),len(order))
    def alpha(first,second,hessian,cubic):
        e=mass_eckart_cartesian_jet(x,x,mass,first,second)
        m=cartesian_internal_rotation_metric(e['coordinates_angstrom'],mass,e['tangents'],e['second_derivatives'])
        r=eckart_rotational_metric_second(e['coordinates_angstrom'],mass,e['tangents'],e['second_derivatives'])
        result=alpha_from_coordinate_metric(hessian,cubic,m['kinetic_cm'],m['kinetic_first_cm'],r['rotational_second_cm'])
        if np.any(result['frequencies_cm']<=0):
            raise ValueError('Stable reference required; no automatic observable row deletion')
        return result,retained_alpha_tensor(result,())
    full,full_delta=alpha(D,DD,H,C)
    z=np.load(a.path);path=TerminalAnglePath.from_samples(tree,q0,active,z['phi_rad'],z['coordinates_A'])
    reference_jet=path.evaluate(np.zeros((1,4)),second=True)
    xp=reference_jet['geometry_A'][0]
    path_error=float(abs(xp-x).max())
    if path_error>1e-6:raise ValueError(f'Path and full-field origin differ by {path_error} Angstrom')
    first=reference_jet['tangents'][0];second=reference_jet['second_derivatives'][0]
    # The variational scalar is relaxed and exchange-projected. Its local
    # force jet must be subtracted, not the frozen full-field restriction.
    model=periodic_surface_from_dict(json.loads(a.surface.read_text()))
    ha=np.zeros((4,4));ca=np.zeros((4,4,4));ga=np.zeros(4)
    for theta in (0.,np.pi):
        current=path.evaluate(np.array([[0.,0.,0.,theta]]),second=True)
        xx=current['geometry_A'][0];fd=current['tangents'][0];sd=current['second_derivatives'][0]
        cj=tree.coordinate_jet(xx);bd=cj['first'][active]@fd.reshape(-1,4)
        bdd=np.einsum('ri,ist->rst',cj['first'][active],sd.reshape(-1,4,4))
        bdd+=np.einsum('rij,is,jt->rst',cj['second'][active],fd.reshape(-1,4),fd.reshape(-1,4))
        q=np.angle(np.exp(1j*(tree.values(xx)[active]-q0[active])))
        g=np.array([model.evaluate(q[None],np.eye(4,dtype=int)[i],allow_extrapolation=True)[0] for i in range(4)])
        h=np.empty((4,4));c=np.empty((4,4,4))
        for i in range(4):
            for j in range(4):
                power=np.eye(4,dtype=int)[i]+np.eye(4,dtype=int)[j]
                h[i,j]=model.evaluate(q[None],power,allow_extrapolation=True)[0]
                for ell in range(4):c[i,j,ell]=model.evaluate(q[None],power+np.eye(4,dtype=int)[ell],allow_extrapolation=True)[0]
        print(json.dumps(dict(reference_angle=theta,native_q=q.tolist(),gradient_cm=g.tolist())),flush=True)
        ga+=.5*bd.T@g;ha+=.5*(bd.T@h@bd+np.einsum('i,iab->ab',g,bdd))
        cross=np.einsum('ij,iab,jc->abc',h,bdd,bd,optimize=True)
        ca+=.5*(np.einsum('ijk,ia,jb,kc->abc',c,bd,bd,bd,optimize=True)+cross+cross.transpose(0,2,1)+cross.transpose(2,1,0))
    reduced,reduced_delta=alpha(first,second,ha,ca)
    reference_step=-np.linalg.solve(ha,ga)
    if abs(reference_step).max()>1e-3:
        raise ValueError('Projected electronic reference needs a finite displacement before a local counterterm is meaningful')
    centered=x-np.average(x,axis=0,weights=mass)
    inertia=np.eye(3)*np.einsum('i,ia,ia->',mass,centered,centered)-np.einsum('i,ia,ib->ab',mass,centered,centered)
    _,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    remainder=axes.T@(full_delta-reduced_delta)@axes
    equilibrium=full['equilibrium_B_MHz']
    a.output.mkdir(parents=True,exist_ok=True)
    data=dict(schema='matrix.benchmark.path_rotational_remainder.v1',new_QM=0,
        full_field_modes=len(H),field_modes_removed=False,path_origin_error_A=path_error,
        full_frequencies_cm=full['frequencies_cm'].tolist(),path_frequencies_cm=reduced['frequencies_cm'].tolist(),
        full_delta_tensor_MHz=full_delta.tolist(),path_delta_tensor_MHz=reduced_delta.tolist(),
        remainder_in_spectral_frame_MHz=remainder.tolist(),equilibrium_B_MHz=equilibrium.tolist(),
        reference_gradient_max_hartree=float(abs(src['gradient_hartree'][0]).max()),
        path_counterterm_potential='Same exchange-projected analytic electronic scalar as the spectral Hamiltonian; transverse ZPE excluded from the BO perturbative counterterm',
        path_reference_gradient_cm=ga.tolist(),
        embedding_owner='matrix_dvr.terminal_angle_path.TerminalAnglePath',
        path_quadratic_stationarity_step_radian=reference_step.tolist(),
        source_sha256={key:hashlib.sha256(getattr(a,key).read_bytes()).hexdigest() for key in ('chart','path','source','field','surface')},
        scope='Constant full-minus-explicit-path rotational remainder; variable fast-bath rotation and transverse geometric relaxation not included',
        final_DeltaVib_ready=False)
    (a.output/'result.json').write_text(json.dumps(data,indent=2)+'\n')
    np.savez_compressed(a.output/'reference_partition.npz',full_H_cm=H,full_C_cm=C,path_H_cm=ha,path_C_cm=ca,
        full_delta_tensor_MHz=full_delta,path_delta_tensor_MHz=reduced_delta,remainder_in_spectral_frame_MHz=remainder)
    print(json.dumps(data),flush=True)


if __name__=='__main__':main()
