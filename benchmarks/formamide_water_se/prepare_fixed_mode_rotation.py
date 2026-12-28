"""Full isotope fields and matched rotational counterterms for fixed-mode H2.

Field transformation retains all twelve modes. The reduced BO and paired
harmonic subtractions belong only to the final rotational observable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','reference','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Verified Mac Studio required')
    from matrix_trinity.harmonic_reference import replace_fixed_mode_harmonics
    from matrix_trinity.isotope_field import transform_isotope_field
    from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants
    from matrix_trinity.sonic_rovibrational import rovibrational_constants_from_modal_derivatives
    from matrix_trinity.adiabatic_coriolis import harmonic_mixed_rotation_counterterm
    from matrix_dvr.harmonic_reference import fixed_modal_hessian_increment,QuadraticShiftedBath
    from matrix_dvr.analytic_bath import AnalyticHarmonicBath
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
    from matrix_smith.response_path import AdiabaticResponseChart
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    a.output.mkdir(parents=True,exist_ok=True)
    def save(name,value):
        (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    request=dict(driver_sha256=sha(Path(__file__)),reference_sha256=sha(a.reference),
        field_sha256=sha(a.root/'isotope_fields/parent_cartesian_field.npz'),
        parent_modes_sha256=sha(a.root/'isotope_fields/transformed/parent.npz'),
        full_field_modes=12,mode_exclusions=[],new_QM_jobs=0,
        approximation='Fixed parent modes and physical normal F3/F4; new Cartesian rigid-motion completion before isotope transport')
    if (a.output/'request.json').exists() and json.loads((a.output/'request.json').read_text())!=request:
        raise ValueError('Immutable rotational reference request changed')
    save('request.json',request)
    if (a.output/'results.json').exists():print('Completed rotational preparation preserved',flush=True);return
    parent=np.load(a.root/'isotope_fields/transformed/parent.npz')
    rows=json.loads(a.reference.read_text())['rows'];target=np.array([r['harmonic_cm'] for r in rows])
    old=parent['frequencies_cm1']
    if max(abs(old-np.array([r['revDSD_harmonic_cm'] for r in rows])))>.001:raise ValueError('Parent-mode order differs')
    derivatives=replace_fixed_mode_harmonics(parent['coordinates_angstrom'],parent['masses_amu'],parent['modes_mw'],target,
        {rank:parent[f'F{rank}'] for rank in (3,4)})
    np.savez_compressed(a.output/'parent_cartesian_field.npz',symbols=parent['symbols'],
        coordinates_angstrom=parent['coordinates_angstrom'],**{f'F{k}':v for k,v in derivatives.items()})
    cfg=np.load(a.root/'DVR_NH2/chart.npz');ref=cfg['reference_A'];ad=a.root/'DVR_three_H/adiabatic_3D'
    data=json.loads((ad/'bath_model.json').read_text());active=np.array(data['active_modes']);fast=np.array(data['bath_modes'])
    delta=fixed_modal_hessian_increment(cfg['frequencies_cm'],target)
    bath=QuadraticShiftedBath(AnalyticHarmonicBath.from_dict(data['model']),delta[np.ix_(fast,fast)])
    definition=read_gic_definition_from_xyzin(a.root/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,ref,cfg['masses_amu'],tolerance=2e-14,max_iterations=100)
    path=AdiabaticResponseChart(chart,definition,cfg['sonic_displacement_per_q'],active,fast,bath)
    Ha=np.array(json.loads((a.root/'DVR_three_H/analytic_fit_lowenergy/selected_potential.json').read_text())['reference_hessian_cm'])+delta[np.ix_(active,active)]
    Hb=bath.evaluate(np.zeros(3))['hessian'];raw=path.cartesian_jet(np.zeros(3),include_transverse=True,second=True)
    scale=2*505379.0090099937/29979.2458
    report={}
    isotopes=json.loads((a.root/'isotope_fields/request.json').read_text())['isotopologues']
    for label,sub in isotopes.items():
        field=transform_isotope_field(tuple(str(s) for s in parent['symbols']),parent['coordinates_angstrom'],derivatives,
            substitutions={int(k):int(v) for k,v in sub.items()},coverage='explicit_zero_model')
        m=field.masses_amu
        alpha=rectilinear_alpha_constants(parent['coordinates_angstrom'],m,field.modes_mw,field.frequencies_cm1,field.derivatives[3])
        full=np.real_if_close(-.5*alpha.alpha_mhz.sum(axis=0))
        oldalpha=np.load(a.root/f'isotope_fields/transformed/{label}_alpha.npz')['alpha_MHz']
        np.savez_compressed(a.output/f'{label}_field.npz',masses_amu=m,modes_mw=field.modes_mw,
            frequencies_cm1=field.frequencies_cm1,alpha_MHz=alpha.alpha_mhz,
            **{f'F{k}':v for k,v in field.derivatives.items()})
        def metric(q):
            r=path.cartesian_jet(q)
            j=mass_eckart_cartesian_jet(r['coordinates_angstrom'],ref,m,r['tangents'])
            D=j['tangents'].transpose(2,0,1);x=j['coordinates_angstrom']
            vectors=np.concatenate([D,np.cross(np.eye(3)[:,None,:],x[None,:,:])])
            return scale*np.linalg.inv(np.einsum('aic,i,bic->ab',vectors,m,vectors))
        G=metric(np.zeros(3))[:3,:3];v,U=np.linalg.eigh(G);half=(U*np.sqrt(v))@U.T
        v,V=np.linalg.eigh(half@Ha@half);w=np.sqrt(v);T=half@V/np.sqrt(w)[None,:]
        change=np.eye(6);change[:3,:3]=np.linalg.inv(T)
        def modal_metric(q):return change@metric(T@q)@change.T
        g0=modal_metric(np.zeros(3));tensors=[];rich=[]
        for step in (.02,.01,.005):
            pairs=[(modal_metric(step*e),modal_metric(-step*e)) for e in np.eye(3)]
            g1=np.stack([(up-down)/(2*step) for up,down in pairs],axis=-1)
            g2=np.stack([(up-2*g0+down)/step**2 for up,down in pairs],axis=-1)
            tensors.append((g1,g2))
        for i in range(2):
            g1=(4*tensors[i+1][0]-tensors[i][0])/3;g2=(4*tensors[i+1][1]-tensors[i][1])/3
            result=rovibrational_constants_from_modal_derivatives(w,np.zeros((3,)*3),g1[:3,:3],g0,g1,g2)
            rich.append(result.delta_b_mhz)
        # Exact origin jets for the same changed path and quadratic bath.
        j=mass_eckart_cartesian_jet(raw['coordinates_angstrom'],ref,m,raw['tangents'],raw['second_derivatives'])
        x,D,DD=j['coordinates_angstrom'],j['tangents'],j['second_derivatives']
        R=np.cross(np.eye(3)[:,None,:],x[None,:,:]).transpose(1,2,0)
        VV=np.concatenate([D,R],axis=2);mass=np.einsum('iap,i,iaq->pq',VV,m,VV);inv=np.linalg.inv(mass)
        I=mass[12:,12:]
        Ga=scale*np.linalg.inv(mass[:3,:3]-mass[:3,12:]@np.linalg.solve(I,mass[12:,:3]))
        Gb=scale*np.linalg.inv(mass[3:12,3:12]-mass[3:12,12:]@np.linalg.solve(I,mass[12:,3:12]))
        dg=[]
        for k in range(12):
            dR=np.cross(np.eye(3)[:,None,:],D[:,:,k][None,:,:]).transpose(1,2,0)
            dV=np.concatenate([DD[:,:,:,k],dR],axis=2)
            dm=np.einsum('iap,i,iaq->pq',dV,m,VV);dm+=dm.T
            dg.append(-scale*inv@dm@inv)
        dg=np.array(dg);aa=dg[3:12,:3,12:].transpose(1,0,2);dc=dg[:3,3:12,12:]
        mixed=harmonic_mixed_rotation_counterterm(Ga,Ha,Gb,Hb,aa,dc)
        np.savez_compressed(a.output/f'{label}_rotation.npz',Ga=Ga,Gb=Gb,Ha=Ha,Hb=Hb,a=aa,dc=dc,
            harmonic_paired_tensor_cm=mixed['paired_tensor_cm'],masses_amu=m,
            full_VPT2_MHz=np.asarray(full,float),reduced_VPT2_MHz=rich[-1])
        row=dict(full_VPT2_MHz=np.asarray(full,float).tolist(),
            old_full_VPT2_MHz=np.real_if_close(-.5*oldalpha.sum(axis=0)).tolist(),
            reduced_VPT2_MHz=rich[-1].tolist(),Richardson_change_MHz=float(max(abs(rich[-1]-rich[-2]))),
            harmonic_paired_tensor_MHz=(mixed['paired_tensor_cm']*29979.2458).tolist(),
            frequencies_cm=field.frequencies_cm1.tolist(),all_modes_retained=True)
        report[label]=row;print(label,json.dumps(row),flush=True)
    save('results.json',report)


if __name__=='__main__':main()
