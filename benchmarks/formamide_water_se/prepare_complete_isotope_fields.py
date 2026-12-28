"""Preserve and algebraically modalize every archived F2/F3/F4 component.

Finite differences below differentiate analytic geometry/metric jets, never
electronic energies, gradients or Hessians. No observable row is removed.
"""
from pathlib import Path
from itertools import permutations
import os,sys,json,hashlib,inspect,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.adiabatic_reference import stationary_coordinate_field
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote full-field contractions only')
    out=ROOT/'eckart_physical_mean_bath/complete_isotope_fields';out.mkdir(exist_ok=True)
    path=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text())).path;order=np.array(json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())['bath_order']);source=np.load(ROOT/'analytic_4D/native_source.npz');source_mass=source['masses_amu'];mass_sets=json.loads((ROOT/'isotopologues.json').read_text())['mass_sets'];d=4;n=21
    partition=dict(bath_order=order,explicit_indices=np.empty(0,int),fast_indices=np.arange(17),conditional_response=np.zeros((1,17,0)),conditional_response_first=np.zeros((1,17,0,d)))
    def raw(z):
        jet=mean_tree_bath_jets(path,z[None,:d],z[None,d:],np.zeros((1,17,d)),partition,response_second=np.zeros((1,17,d,d)))
        return jet['geometry_A'][0],jet['first'][0].reshape(9,3,n),jet['second'][0].reshape(9,3,n,n)
    raw0=raw(np.zeros(n));reference=raw0[0]
    # Cache the physical tree jets once, independently of isotope masses.
    raw_cache={tuple(np.zeros(n)):raw0}
    def transport(z,mass):
        key=tuple(z)
        if key not in raw_cache:raw_cache[key]=raw(z)
        x,D,DD=raw_cache[key];return base.mass_eckart_cartesian_jet(x,reference,mass,D,DD)
    parent=np.load(ROOT/'parent_cartesian_field.npz');old=parent['coordinates_angstrom'];u,_,vt=np.linalg.svd((old-old.mean(0)).T@(reference-reference.mean(0)));sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);R=u@sign@vt;T=np.kron(np.eye(9),R);cm=219474.6313632;bohr=.529177210903
    F2=T.T@parent['F2']@T*cm/bohr**2;F3=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],T,T,T,optimize=True)*cm/bohr**3;F4=np.einsum('ijkl,ia,jb,kc,ld->abcd',parent['F4'],T,T,T,T,optimize=True)*cm/bohr**4
    origin=transport(np.zeros(n),source_mass);D=origin['tangents'].reshape(27,n);DD=origin['second_derivatives'].reshape(27,n,n);fields=[]
    for h in (4e-5,2e-5):
        D3=np.stack([(transport(h*np.eye(n)[i],source_mass)['second_derivatives']-transport(-h*np.eye(n)[i],source_mass)['second_derivatives'])/(2*h) for i in range(n)],axis=-1).reshape(27,n,n,n);D3=sum(D3.transpose(0,*[j+1 for j in p]) for p in permutations(range(3)))/6
        fields.append(stationary_coordinate_field(F2,F3,F4,D,DD,D3));print(json.dumps(dict(stage='complete_native_quartic',geometry_step=h,new_QM=0)),flush=True)
    H,C,Q=fields[-1];existing=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz');audit=dict(H_error_cm=float(abs(H-existing['reference_H_full']).max()),C_error_cm=float(abs(C-existing['reference_C_full']).max()),native_quartic_step_change=float(abs(fields[0][2]-Q).max()),field_modes_removed=False,new_QM=0)
    if audit['H_error_cm']>1e-7 or audit['C_error_cm']>1e-6:raise ValueError('Complete native field changed the reference H/C')
    request=dict(parent_field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),chart_sha256=hashlib.sha256((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_bytes()).hexdigest(),owner_sha256={Path(inspect.getsourcefile(f)).name:hashlib.sha256(Path(inspect.getsourcefile(f)).read_bytes()).hexdigest() for f in (stationary_coordinate_field,mean_tree_bath_jets,base.mass_eckart_cartesian_jet)},mass_sets=mass_sets,source_mass_gauge=source_mass.tolist(),geometry_difference_steps=[4e-5,2e-5],source_field_convention='Complete archived Cartesian quartic model at stationary reference',field_modes_removed=False,new_QM=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:raise ValueError('Changed immutable complete-field request')
    base.save(out/'request.json',request)
    np.savez_compressed(out/'common_native_field.npz',F2_cm=H,F3_cm=C,F4_cm=Q,first_A=D,second_A=DD,third_A=D3)
    for label,mass in mass_sets.items():
        mass=np.array(mass);zero=transport(np.zeros(n),mass);metric=base.cartesian_internal_rotation_metric(zero['coordinates_angstrom'],mass,zero['tangents'],zero['second_derivatives']);G=metric['kinetic_cm'];G1=metric['kinetic_first_cm'];h=2e-5;derivatives=[]
        for i in range(n):
            pair=[]
            for s in (-1,1):
                j=transport(s*h*np.eye(n)[i],mass);pair.append(base.cartesian_internal_rotation_metric(j['coordinates_angstrom'],mass,j['tangents'],j['second_derivatives'])['kinetic_first_cm'])
            derivatives.append((pair[1]-pair[0])/(2*h))
        G2=np.stack(derivatives,axis=-1);G2=.5*(G2+G2.swapaxes(-1,-2));L=np.linalg.cholesky(G[:n,:n]);e,U=np.linalg.eigh(L.T@H@L);w=np.sign(e)*np.sqrt(abs(e));A=L@U/np.sqrt(abs(w))[None,:];P=np.eye(n+3);P[:n,:n]=np.linalg.inv(A)
        modal2=A.T@H@A;modal3=np.einsum('ijk,ia,jb,kc->abc',C,A,A,A,optimize=True);modal4=np.einsum('ijkl,ia,jb,kc,ld->abcd',Q,A,A,A,A,optimize=True)
        modalG=P@G@P.T;modalG1=np.einsum('ai,ijk,bj,kc->abc',P,G1,P,A,optimize=True);modalG2=np.einsum('ai,ijkl,bj,kc,ld->abcd',P,G2,P,A,A,optimize=True)
        R2=eckart_rotational_metric_second(zero['coordinates_angstrom'],mass,zero['tangents'],zero['second_derivatives'])['rotational_second_cm'];metric_error=float(abs(G2[n:,n:]-R2).max());alpha=alpha_from_coordinate_metric(H,C,G,G1,R2)
        step_modal=np.einsum('ijkl,ia,jb,kc,ld->abcd',fields[0][2]-Q,A,A,A,A,optimize=True)
        np.savez_compressed(out/f'{label}.npz',frequencies_signed_cm=w,coordinate_to_modal=A,F2_cm=modal2,F3_cm=modal3,F4_cm=modal4,kinetic_cm=modalG,kinetic_first_cm=modalG1,kinetic_second_cm=modalG2,alpha_tensor_MHz=alpha['alpha_tensor_MHz'],principal_axes=alpha['principal_axes'])
        record=dict(isotopologue=label,modes=n,quartic_shape=list(modal4.shape),quartic_geometry_step_change_cm=float(abs(step_modal).max()),rotational_metric_second_audit_cm=metric_error,maximum_harmonic_offdiagonal_cm=float(abs(modal2-np.diag(w)).max()),negative_modes=np.flatnonzero(w<0).tolist(),observable_rows_removed=[],field_modes_removed=False,new_QM=0);base.save(out/f'{label}.json',record);print(json.dumps(record),flush=True)
    base.save(out/'native_audit.json',audit)


if __name__=='__main__':main()
