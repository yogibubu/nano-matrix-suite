"""One frozen six-coordinate field kernel shared by solver and cache replay."""
from pathlib import Path
import numpy as np
from matrix_dvr.schur_bath import conditional_quadratic_bath,conditional_cartesian_frame
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.adiabatic_kinetic import adiabatic_fast_spectrum
import run_normal_parent_active as base


def build_geometry_fields(chart,model,surface,points,*,embedding='linear_cartesian',bath_order=None,minimum_surface=None):
    v=model.evaluate(points,second=(embedding=='physical_tree'));partition=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16])
    if embedding=='physical_tree':
        partition['bath_order']=np.asarray(bath_order,int)
        physical=mean_tree_bath_jets(chart.path,points,v['response'],v['response_first'],partition,response_second=v['response_second'])
        geometry=physical['geometry_A'];tangents=physical['first'].reshape(-1,9,3,21);seconds=physical['second'].reshape(-1,9,3,21,21)
        D=tangents[:,:,:,:6];DD=seconds[:,:,:,:6,:6];fast=tangents[:,:,:,6:].reshape(-1,27,15)
    elif embedding=='linear_cartesian':
        jets=base.retained_tree_cartesian_jets(chart,points);Q=[];Q1=[]
        for i in range(len(points)):
            jt=jets['tangent'][i].reshape(9,3,21);js=jets['second'][i].reshape(9,3,21,21)
            frame=base.cartesian_normal_frame(jets['geometry_A'][i],jt[:,:,4:],path_tangents=jt[:,:,:4],transverse_first=js[:,:,4:,:4]);Q.append(frame['frame']);Q1.append(frame['frame_first'])
        Q=np.array(Q);Q1=np.array(Q1)
        mean=base.cartesian_mean_response_path(jets['geometry_A'],jets['tangent'][:,:,:4].reshape(-1,9,3,4),Q,Q1,v['response'],v['response_first'])
        frame=conditional_cartesian_frame(Q,Q1,partition);geometry=mean['geometry']
        D=np.concatenate([mean['active_first'],frame['explicit_frame']],axis=-1)
        DD=np.zeros((len(points),9,3,6,6));DD[:,:,:,:4,4:]=frame['explicit_frame_first'].swapaxes(-1,-2);DD[:,:,:,4:,:4]=frame['explicit_frame_first']
        fast=frame['fast_frame'].reshape(-1,27,15)
    else:raise ValueError('Known nuclear embedding required')
    return dict(geometry_A=geometry,active_first=D,active_second=DD,fast_first=fast,
        fast_hessian=partition['fast_hessian'],H2=partition['explicit_hessian'],
        BO=(surface.evaluate(points,allow_extrapolation=True)+v['energy_lowering'] if minimum_surface is None else minimum_surface.evaluate(points,allow_extrapolation=True)))


def build_mass_fields(geometry_fields,mass,reference,*,fast_kinetic_policy='constrained_transverse'):
    source=geometry_fields;geometry=source['geometry_A'];D=source['active_first'];DD=source['active_second'];fast=source['fast_first']
    if fast_kinetic_policy=='canonical_adiabatic':
        complete=[]
        for x,d,b in zip(geometry,D,fast):
            tangents=np.concatenate([d,b.reshape(len(mass),3,-1)],axis=-1)
            complete.append(base.cartesian_internal_rotation_metric(x,mass,tangents)['kinetic_cm'])
        spectrum=adiabatic_fast_spectrum(np.array(complete),source['fast_hessian'],
            list(range(D.shape[-1],D.shape[-1]+fast.shape[-1])))
        zero_point=spectrum['zero_point_cm']
    elif fast_kinetic_policy=='constrained_transverse':
        zero_point=base.transverse_zero_point_energy_grid(geometry,mass,fast,
            source['fast_hessian']/219474.6313632).zero_point_cm
    else:raise ValueError('Known fast kinetic partition required')
    g=[];volume=[];ar=[];br=[];rr=[]
    for i in range(len(geometry)):
        canonical=base.mass_eckart_cartesian_jet(geometry[i],reference,mass,D[i],DD[i])
        metric=base.cartesian_internal_rotation_metric(canonical['coordinates_angstrom'],mass,canonical['tangents'],canonical['second_derivatives'])
        g.append(metric['kinetic_cm']);sign,log=np.linalg.slogdet(metric['covariant_metric'])
        if sign<=0:raise ValueError('Nonpositive complete six-coordinate metric')
        volume.append(.5*log);first=metric['kinetic_first_cm'][:,:,4:6]
        ar.append(first[:4,6:,:].transpose(0,2,1));br.append(first[4:6,6:,:].transpose(0,2,1));rr.append(first[6:,6:,:].transpose(2,0,1))
    return dict(G=np.array(g),volume=np.array(volume),H2=source['H2'],ZPE15=zero_point,
        BO=source['BO'],ar=np.array(ar),br=np.array(br),rr=np.array(rr))


def build_fields(chart,model,surface,mass,reference,points,*,embedding='linear_cartesian',bath_order=None,minimum_surface=None,geometry_cache=None):
    if geometry_cache is not None and Path(geometry_cache).exists():
        z=np.load(geometry_cache);geometry={k:z[k] for k in z.files}
        if geometry.get('q',np.empty((0,4))).shape!=np.shape(points) or not np.allclose(geometry['q'],points,atol=1e-13,rtol=0):
            raise ValueError('Geometry cache belongs to a different quadrature')
    else:
        geometry=build_geometry_fields(chart,model,surface,points,embedding=embedding,bath_order=bath_order,minimum_surface=minimum_surface)
        if geometry_cache is not None:
            geometry['q']=np.array(points)
            import os
            path=Path(geometry_cache);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp.npz')
            np.savez_compressed(temporary,**geometry);temporary.replace(path)
    return build_mass_fields(geometry,mass,reference)
