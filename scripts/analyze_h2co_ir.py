"""Full-candidate molecular lines, retained-state controls and bare H31 test.

The H31 diagnostic removes only the quadratic mixed-metric Taylor block in
one declared curvilinear-normal chart. It is not a coordinate-invariant
H31-only intensity or an additional contact correction to the full metric.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host,lobatto,cut_modals
from benchmark_full_metric_h2co import setup,MolecularField
from validate_full_metric_h2co_ir import DipoleField,qualified_chart,contracted
from h2co_published_dipole import PublishedH2CODipole
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from matrix_rovib import coupled_contracted_rovibrational_lines
from matrix_trinity.herman_wallis import fundamental_dipole_orders


def mixed_hessian(field,step):
    f=lambda q:field.normal(q).metric_cm[:,:6,6:]
    zero=f(np.zeros((1,6)))[0];eye=np.eye(6)
    result=np.zeros((6,3,6,6))
    for k in range(6):
        values=f(np.array([step*eye[k],-step*eye[k]]))
        result[:,:,k,k]=(values[0]+values[1]-2*zero)/step**2
        for l in range(k):
            v=f(step*np.array([eye[k]+eye[l],eye[k]-eye[l],-eye[k]+eye[l],-eye[k]-eye[l]]))
            result[:,:,k,l]=result[:,:,l,k]=(v[0]-v[1]-v[2]+v[3])/(4*step**2)
    return result


def h31_operator(blocks,rows,hessian):
    """Exact finite modal quadrature of (1/4)G_ia,kl {p_i,q_k q_l}."""
    count=len(rows);n=len(blocks);result=np.zeros((3,count,count),complex)
    integrals=[]
    for block in blocks:
        x=block.coordinates[:,0];b=block.values;d=block.derivatives[:,0]
        integrals.append(tuple((b.T@(x[:,None]**power*b),d.T@(x[:,None]**power*b),
            b.T@(x[:,None]**power*d)) for power in range(3)))
    equal=[rows[:,None,m]==rows[None,:,m] for m in range(n)]
    for i in range(n):
        for k in range(n):
            for l in range(k+1):
                coefficient=hessian[i,:,k,l]*(1 if k==l else 2)
                if np.max(abs(coefficient))<1e-12:continue
                involved={i,k,l};bra=np.ones((count,count));ket=bra.copy()
                for m in range(n):
                    if m not in involved:
                        bra*=equal[m];ket*=equal[m];continue
                    power=int(m==k)+int(m==l);bb,db,bd=integrals[m][power]
                    index=np.ix_(rows[:,m],rows[:,m])
                    bra*=(db if m==i else bb)[index]
                    ket*=(bd if m==i else bb)[index]
                term=.25j*(bra-ket)
                result+=coefficient[:,None,None]*term
    if np.max(abs(result-result.conj().swapaxes(-1,-2)))>1e-10:
        raise ValueError('bare H31 contraction is not Hermitian')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','source','geometry','dipole','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--h31',action='store_true')
    p.add_argument('--hw',action='store_true',help='full-candidate CO-stretch HW amplitude response')
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    saved=np.load(a.raw);raw={key:saved[key] for key in ('hamiltonian_cm','coriolis_cm','rotational_cm','dipole_debye')}
    meta=json.loads(a.raw.with_suffix('.json').read_text())
    rows=saved['configurations'];n=len(rows);name=a.raw.stem.removesuffix('_raw')
    e,u=eigh(raw['hamiltonian_cm'],subset_by_index=(0,(n if a.hw else min(128,n))-1))
    phi=body_fixed_direction_cosines(0,1)[:,0,:];rotor=phi.conj().T
    rotor/=np.linalg.norm(rotor,axis=0)[None,:]
    angular=np.array([rotor.conj().T@j@rotor for j in angular_momentum_operators(1)])
    h1=np.kron(raw['hamiltonian_cm'],np.eye(3)).astype(complex)
    h1+=np.einsum('aij,akl->ikjl',raw['coriolis_cm'],angular).reshape(3*n,3*n)
    h1+=np.einsum('abij,akm,bml->ikjl',raw['rotational_cm'],angular,angular).reshape(3*n,3*n)
    d01=np.einsum('aij,ak->ijk',raw['dipole_debye'],phi@rotor).reshape(n,3*n)
    eu,uu=eigh(np.real_if_close(h1),subset_by_index=(0,59))
    number=16;model=np.zeros((3*n,number*3),complex)
    for v in range(number):
        rv=np.einsum('i,abij,j->ab',u[:,v].conj(),raw['rotational_cm'],u[:,v])
        _,rotation=eigh(np.einsum('ab,akm,bml->kl',rv,angular,angular))
        model[:,3*v:3*v+3]=np.einsum('i,kl->ikl',u[:,v],rotation).reshape(3*n,3)
    ii,jj=linear_sum_assignment(-abs(model.conj().T@uu)**2);order=jj[np.argsort(ii)]
    eu=eu[order];uu=uu[:,order]
    phase=np.diag(model.conj().T@uu);uu=uu*np.exp(-1j*np.angle(phase))[None,:]
    moments=u[:,0].conj()@d01@uu;strength=abs(moments)**2
    zero_moments=u[:,0].conj()@d01@model
    reference=[]
    for v in range(1,number):
        for k in range(3):
            index=3*v+k
            if strength[index]<1e-12:continue
            reference.append(dict(upper_vibration=v,upper_level=k,frequency_cm=float(eu[index]-e[0]),
                strength_D2=float(strength[index]),reference_strength_D2=float(abs(zero_moments[index])**2),
                HW_factor=float(strength[index]/abs(zero_moments[index])**2) if abs(zero_moments[index])>1e-12 else None,
                parent_overlap=float(abs(np.vdot(model[:,index],uu[:,index]))**2)))
    report=dict(host=host,source_hash=str(saved['source_hash']),vibrational_candidates=n,
        direct_J1_dimension=3*n,origins_cm=(e-e[0]).tolist(),lines=reference,retained_controls=[],
        scope='exact full-candidate J=0,1 reference; no retained-vibration truncation in direct lines')
    lookup={(line['upper_vibration'],line['upper_level']):line for line in reference if line['strength_D2']>1e-8}
    for count in (24,40,80,128):
        if count>len(e):continue
        field=contracted(raw,e[:count],u[:,:count],'H2CO:published-surface:common-chart')
        result=coupled_contracted_rovibrational_lines(field,0,1,upper_vibrations=range(1,number))
        errors=[]
        for line in result.lines:
            key=(line['upper_vibration'],line['upper_level'])
            if key not in lookup:continue
            target=lookup[key]
            errors.append(dict(upper_vibration=key[0],upper_level=key[1],reference_strength_D2=target['strength_D2'],
                frequency_error_cm=line['frequency_cm']-target['frequency_cm'],
                relative_strength_error=line['strength_D2']/target['strength_D2']-1))
        report['retained_controls'].append(dict(roots=count,
            maximum_frequency_error_cm=max(abs(row['frequency_error_cm']) for row in errors),
            maximum_relative_strength_error=max(abs(row['relative_strength_error']) for row in errors),lines=errors))
    if a.hw:
        exact=contracted(raw,e,u,'H2CO:published-surface:common-chart')
        ii,jj=linear_sum_assignment(-abs(u.T)**2)
        parents=tuple(tuple(map(int,rows[j])) for j in jj[np.argsort(ii)])
        parent=(0,0,0,1,0,0)
        target=parents.index(parent)
        if target>=number:raise ValueError('CO-stretch parent outside the reported molecular window')
        response=fundamental_dipole_orders(exact.fundamental_field(parents),3,
            np.array(angular_momentum_operators(0)),np.array(angular_momentum_operators(1)),
            body_fixed_direction_cosines(0,1),maximum_bytes=4*1024**3)
        el,vl=eigh(response.lower_hamiltonian_cm);ef,vf=eigh(response.upper_hamiltonian_cm)
        orders=[vl.conj().T@value@vf for value in (response.zeroth,response.first,response.second)]
        response_rows=[]
        for k in range(3):
            zero,first,second=[value[0,k] for value in orders]
            if abs(zero)**2<1e-12:continue
            full=next(row for row in reference if row['upper_vibration']==target and row['upper_level']==k)
            response_rows.append(dict(upper_vibration=target,upper_level=k,
                frequency_cm=float(ef[k]-el[0]),reference_strength_D2=float(abs(zero)**2),
                first_amplitude_ratio_real=float((first/zero).real),
                second_amplitude_ratio_real=float((second/zero).real),
                perturbative_HW_factor=float(abs((zero+first+second)/zero)**2),
                direct_HW_factor=float(full['strength_D2']/abs(zero)**2),
                relative_strength_error=float(abs(zero+first+second)**2/full['strength_D2']-1)))
        report['CO_stretch_HW']=dict(parent=parent,vibrational_root=target,
            virtual_vibrational_states=n,maximum_first_order_mixing=response.maximum_first_order_mixing,
            lines=response_rows,interpretation='resolved asymmetric-top amplitude orders in the supplied rotational interaction; no invented scalar linear-rotor A1/A2 fit')
    if a.h31:
        surface,record=setup(a.source,a.geometry)
        base=MolecularField(surface,np.array(record['reference_internal_bohr_radian']))
        chart=qualified_chart(json.loads((a.geometry/'normal_chart.json').read_text()))
        field=DipoleField(base,chart,PublishedH2CODipole(a.dipole))
        hessian=mixed_hessian(field,.002);coarse=mixed_hessian(field,.004)
        mode=np.array(meta['symmetry']['mode_characters']);axial=np.array(meta['symmetry']['axial_characters'])
        mask=np.all(mode[:,:,None,None,None]*axial[:,None,:,None,None]
            *mode[:,None,None,:,None]*mode[:,None,None,None,:]==1,axis=0)
        removed=float(np.max(abs(hessian[~mask]),initial=0));hessian*=mask;coarse*=mask
        axes=[lobatto(22,(-width,width)) for width in meta.get('coordinate_half_widths',[3.5]*6)]
        blocks,_,_=cut_modals(axes,np.zeros(6),field,10,pair_reference=False)
        bare=h31_operator(blocks,rows,hessian)
        error=h31_operator(blocks,rows,hessian-coarse)
        projected=np.einsum('iv,aij,jw->avw',u[:,:number].conj(),bare,u[:,:number])
        correction=np.einsum('aij,akl->ikjl',bare,angular).reshape(3*n,3*n)
        off_e,off_u=eigh(np.real_if_close(h1-correction),subset_by_index=(0,59))
        ii,jj=linear_sum_assignment(-abs(uu.conj().T@off_u)**2);order=jj[np.argsort(ii)]
        off_e=off_e[order];off_u=off_u[:,order]
        off_m=u[:,0].conj()@d01@off_u
        sensitivities=[]
        for line in reference:
            if line['strength_D2']<1e-10:continue
            v,k=line['upper_vibration'],line['upper_level'];index=3*v+k
            sensitivities.append(dict(**line,
                bare_H31_removed_frequency_change_cm=float(off_e[index]-eu[index]),
                bare_H31_removed_relative_strength_change=float(abs(off_m[index])**2/strength[index]-1)))
        couplings=[]
        for v in range(1,number):
            for w in range(1,v):
                if abs(e[v]-e[w])>200:continue
                amax=int(np.argmax(abs(projected[:,v,w])))
                if abs(projected[amax,v,w])<1e-6:continue
                couplings.append(dict(roots=[w,v],gap_cm=float(e[v]-e[w]),axis=amax,
                    coefficient_cm=float(abs(projected[amax,v,w]))))
        report['bare_H31']=dict(chart='qualified curvilinear normal coordinates',
            definition='B_a=(1/4) G_ia,kl {p_i,q_k q_l}; bare quadratic mixed-metric block, no induced contact term',
            step=.002,comparison_step=.004,symmetry_removed_hessian_cm=removed,
            maximum_candidate_matrix_step_change_cm=float(np.max(abs(error))),
            near_resonant_couplings=couplings,line_sensitivities=sensitivities,
            interpretation='fixed-chart bare-block removal diagnostic; not an invariant H31-only intensity decomposition')
    np.savez_compressed(a.output/(name+'_direct.npz'),vibrational_energies=e,coefficients=u,
        upper_energies=eu,amplitudes=moments)
    (a.output/(name+'_direct.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('DIRECT',name,'lines',len(reference),'controls',[(r['roots'],r['maximum_frequency_error_cm'],r['maximum_relative_strength_error']) for r in report['retained_controls']],flush=True)
    if a.h31:print('H31',report['bare_H31']['near_resonant_couplings'],flush=True)


if __name__=='__main__':main()
