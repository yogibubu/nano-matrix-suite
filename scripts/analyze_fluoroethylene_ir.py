"""Direct finite-candidate J=0,1 lines and fixed-chart HW/H31 diagnostics.

No fitted scalar linear-rotor HW parameter is invented for an asymmetric top.
Bare H31 removal is a chart-dependent sensitivity, not an observable partition.
"""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import inspect
import json
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host,lobatto,cut_modals
from fluoroethylene_field import ResidentFluoroethyleneField
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from matrix_trinity import ContractedRovibStates
from matrix_trinity.herman_wallis import fundamental_dipole_orders


def mixed_hessian(field,step):
    n=len(field.record['frequencies_cm']);eye=np.eye(n)
    points=[np.zeros(n)];terms=[]
    for k in range(n):
        terms.append((k,k,len(points)));points.extend((step*eye[k],-step*eye[k]))
        for l in range(k):
            terms.append((k,l,len(points)))
            points.extend(step*np.array([eye[k]+eye[l],eye[k]-eye[l],-eye[k]+eye[l],-eye[k]-eye[l]]))
    metric=field(np.array(points)).metric_cm[:,:n,n:]
    result=np.zeros((n,3,n,n))
    for k,l,start in terms:
        if k==l:value=(metric[start]+metric[start+1]-2*metric[0])/step**2
        else:value=(metric[start]-metric[start+1]-metric[start+2]+metric[start+3])/(4*step**2)
        result[:,:,k,l]=result[:,:,l,k]=value
    return result


def h31_operator(blocks,rows,hessian):
    """Finite quadrature of B_a=(1/4)G_ia,kl {p_i,q_k q_l}."""
    count,n=rows.shape;result=np.zeros((3,count,count),complex);integrals=[]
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
                    bra*=(db if m==i else bb)[index];ket*=(bd if m==i else bb)[index]
                result+=coefficient[:,None,None]*(.25j*(bra-ket))
    if np.max(abs(result-result.conj().swapaxes(-1,-2)))>1e-10:
        raise ValueError('bare H31 contraction is not Hermitian')
    return result


def contract(raw,e,u,coordinate_id,provenance):
    return ContractedRovibStates(e-e[0],u,
        np.einsum('iv,aij,jw->avw',u.conj(),raw['coriolis_cm'],u,optimize=True),
        np.einsum('iv,abij,jw->abvw',u.conj(),raw['rotational_cm'],u,optimize=True),
        np.einsum('iv,aij,jw->avw',u.conj(),raw['dipole_debye'],u,optimize=True),
        coordinate_id,provenance,{})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('campaign','raw','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--reported-vibrations',type=int,default=16)
    p.add_argument('--hw-modes',nargs='*',type=int,default=[0,1,2,3,4])
    p.add_argument('--h31',action='store_true')
    a=p.parse_args();host=require_compute_host();t0=time.monotonic();a.output.mkdir(parents=True,exist_ok=True)
    driver_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    saved=np.load(a.raw);provenance=json.loads(a.raw.with_suffix('.json').read_text())
    precontracted=provenance.get('basis_kind')=='correlated-block-reference-eigenstates'
    meta=provenance['source_candidate_metadata'] if precontracted else provenance
    raw={key:saved[key] for key in ('hamiltonian_cm','coriolis_cm','rotational_cm','dipole_debye')}
    rows=saved['product_configurations'] if precontracted else saved['configurations']
    n=len(raw['hamiltonian_cm'])
    field=ResidentFluoroethyleneField(a.campaign,meta['field_label'],meta['chart'])
    nmodes=len(field.record['frequencies_cm'])
    parent_rows=saved['product_normal_parents'] if precontracted else saved['normal_parents'] if 'normal_parents' in saved else rows
    if parent_rows.shape!=(len(rows),nmodes):raise ValueError('normal-parent dimension mismatch')
    field_bytes=(a.campaign/f"field_{meta['field_label']}.npz").read_bytes()
    basis_digest=hashlib.sha256(field_bytes+(a.campaign/'reference.json').read_bytes()).hexdigest()
    if provenance.get('dipole_field_label'):field_bytes+=(a.campaign/f"field_{provenance['dipole_field_label']}.npz").read_bytes()
    if provenance.get('dipole_calibration_file'):field_bytes+=(a.campaign/provenance['dipole_calibration_file']).read_bytes()
    digest=hashlib.sha256(field_bytes+(a.campaign/'reference.json').read_bytes()).hexdigest()
    if digest!=str(saved['field_sha256']):raise ValueError('raw checkpoint differs from resident field')
    e,u=eigh(raw['hamiltonian_cm']);number=min(a.reported_vibrations,n)
    phi=body_fixed_direction_cosines(0,1)[:,0,:];rotor=phi.conj().T
    rotor/=np.linalg.norm(rotor,axis=0)[None,:]
    angular=np.array([rotor.conj().T@j@rotor for j in angular_momentum_operators(1)])
    h1=np.kron(raw['hamiltonian_cm'],np.eye(3)).astype(complex)
    h1+=np.einsum('aij,akl->ikjl',raw['coriolis_cm'],angular).reshape(3*n,3*n)
    h1+=np.einsum('abij,akm,bml->ikjl',raw['rotational_cm'],angular,angular).reshape(3*n,3*n)
    d01=np.einsum('aij,ak->ijk',raw['dipole_debye'],phi@rotor).reshape(n,3*n)
    upper_count=min(3*n,3*number+24)
    eu,uu=eigh(np.real_if_close(h1),subset_by_index=(0,upper_count-1))
    model=np.zeros((3*n,number*3),complex)
    for v in range(number):
        rv=np.einsum('i,abij,j->ab',u[:,v].conj(),raw['rotational_cm'],u[:,v])
        _,rotation=eigh(np.einsum('ab,akm,bml->kl',rv,angular,angular))
        model[:,3*v:3*v+3]=np.einsum('i,kl->ikl',u[:,v],rotation).reshape(3*n,3)
    ii,jj=linear_sum_assignment(-abs(model.conj().T@uu)**2);order=jj[np.argsort(ii)]
    eu=eu[order];uu=uu[:,order]
    phase=np.diag(model.conj().T@uu);uu=uu*np.exp(-1j*np.angle(phase))[None,:]
    moments=u[:,0].conj()@d01@uu;strength=abs(moments)**2
    zero_moments=u[:,0].conj()@d01@model
    references=[]
    for v in range(1,number):
        for k in range(3):
            index=3*v+k
            if strength[index]<1e-12:continue
            baseline=float(abs(zero_moments[index])**2)
            references.append(dict(upper_vibration=v,upper_level=k,frequency_cm=float(eu[index]-e[0]),
                strength_D2=float(strength[index]),reference_strength_D2=baseline,
                HW_factor=float(strength[index]/baseline) if baseline>1e-12 else None,
                parent_overlap=float(abs(np.vdot(model[:,index],uu[:,index]))**2)))
    product_vectors=saved['precontraction_coefficients']@u if precontracted else u
    ii,jj=linear_sum_assignment(-abs(product_vectors.T)**2)
    parents=tuple(tuple(map(int,parent_rows[j])) for j in jj[np.argsort(ii)])
    report=dict(host=host,source_hash=digest,raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
        driver_sha256=driver_hash,
        provenance=provenance,vibrational_candidates=n,direct_J1_dimension=3*n,
        origins_cm=(e-e[0]).tolist(),assigned_parents=parents,
        dominant_weights=np.max(abs(product_vectors)**2,axis=0).tolist(),lines=references,HW_responses=[],
        scope='exact finite-candidate solve; quadrature, coordinate-domain and candidate convergence remain independent requirements')
    exact=contract(raw,e,u,field.coordinate_id,field.provenance)
    channels=[]
    for v,w in combinations(range(1,number),2):
        if abs(e[w]-e[v])>200:continue
        value=exact.coriolis_cm[:,v,w];axis=int(np.argmax(abs(value)))
        if abs(value[axis])<1e-6:continue
        channels.append(dict(roots=[v,w],parents=[parents[v],parents[w]],gap_cm=float(e[w]-e[v]),
            axis=axis,coefficient_magnitude_cm=float(abs(value[axis])),
            coefficients_real_cm=value.real.tolist(),coefficients_imaginary_cm=value.imag.tolist()))
    report['full_mixed_metric_channels']=dict(couplings=channels,
        interpretation='complete contracted Coriolis/mixed-metric operator; includes anharmonic state mixing and all retained metric orders, not an isolated polynomial H31 term')
    if any(parents[0]):raise ValueError('ground-state parent assignment failed')
    fundamental=exact.fundamental_field(parents)
    for mode in a.hw_modes:
        parent=tuple(int(j==mode) for j in range(nmodes))
        if parent not in parents:
            report['HW_responses'].append(dict(mode=mode,status='fundamental absent from candidates'));continue
        target=parents.index(parent)
        try:
            response=fundamental_dipole_orders(fundamental,mode,
                np.array(angular_momentum_operators(0)),np.array(angular_momentum_operators(1)),
                body_fixed_direction_cosines(0,1),maximum_bytes=4*1024**3)
        except ValueError as error:
            report['HW_responses'].append(dict(mode=mode,target=target,status='perturbation rejected',reason=str(error)));continue
        el,vl=eigh(response.lower_hamiltonian_cm);ef,vf=eigh(response.upper_hamiltonian_cm)
        orders=[vl.conj().T@value@vf for value in (response.zeroth,response.first,response.second)]
        entries=[]
        for k in range(3):
            zero,first,second=[value[0,k] for value in orders]
            if abs(zero)**2<1e-12:continue
            direct=next((line for line in references if line['upper_vibration']==target and line['upper_level']==k),None)
            common_reference=direct['reference_strength_D2'] if direct and direct['reference_strength_D2']>1e-12 else None
            perturbative_strength=float(abs(zero+first+second)**2)
            entries.append(dict(upper_level=k,frequency_cm=float(ef[k]-el[0]),
                reference_strength_D2=common_reference,effective_rotor_reference_strength_D2=float(abs(zero)**2),
                first_amplitude_ratio_real=float((first/zero).real),
                second_amplitude_ratio_real=float((second/zero).real),
                perturbative_HW_factor=perturbative_strength/common_reference if common_reference else None,
                effective_rotor_normalized_factor=float(abs((zero+first+second)/zero)**2),
                normalization='HW factors use the same uncoupled diagonal-rotor reference as direct lines; insertion ratios use the effective-rotor zeroth amplitude',
                direct_HW_factor=direct['HW_factor'] if direct else None,
                relative_strength_error=float(abs(zero+first+second)**2/direct['strength_D2']-1) if direct else None))
        report['HW_responses'].append(dict(mode=mode,target=target,status='bounded perturbation evaluated',
            maximum_first_order_mixing=response.maximum_first_order_mixing,lines=entries))
    if a.h31:
        small=mixed_hessian(field,.002);large=mixed_hessian(field,.004)
        chars=np.array(field.record['mode_reflection_characters']);axial=np.array([-1,-1,1])
        allowed=chars[:,None,None,None]*axial[None,:,None,None]*chars[None,None,:,None]*chars[None,None,None,:]==1
        removed=float(np.max(abs(small[~allowed]),initial=0));small*=allowed;large*=allowed
        axes=[lobatto(meta['grid'],(-meta['width'],meta['width'])) for _ in range(nmodes)]
        if 'block_reflection_characters' in meta:
            from rovib_multimode_blocks import PermutedCoordinateField,contracted_blocks
            from rovib_block_polynomial_control import block_h31_operator
            from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid
            order=np.array(meta['mode_order'],int)
            implementations=meta['implementation_sha256']
            for owner in (contracted_blocks,type(field.geometry),cartesian_internal_rotation_metric_grid):
                source=Path(inspect.getfile(owner))
                if implementations[source.name]!=hashlib.sha256(source.read_bytes()).hexdigest():
                    raise ValueError('contracted block owner changed since raw checkpoint')
            identity=basis_digest+json.dumps(dict(chart=meta['chart'],order=order.tolist(),
                geometry_source=implementations[Path(inspect.getfile(type(field.geometry))).name],
                metric_source=implementations[Path(inspect.getfile(cartesian_internal_rotation_metric_grid)).name]),sort_keys=True)
            permuted=PermutedCoordinateField(field,order)
            blocks,_,_,_,_=contracted_blocks(axes,tuple(map(len,meta['groups'])),permuted,meta['levels'],chars[order],
                cache_directory=a.campaign/'correlated_block_cache'/meta['chart'],source_signature=identity)
            small=small[order][:,:,order][:,:,:,order]
            large=large[order][:,:,order][:,:,:,order]
            if precontracted:
                from project_block_h31 import project_block_h31
                projection=saved['precontraction_coefficients']
                bare=project_block_h31(blocks,rows,small,projection)
                step_error=project_block_h31(blocks,rows,small-large,projection)
                report['H31_projection_owner_sha256']=hashlib.sha256(Path(inspect.getfile(project_block_h31)).read_bytes()).hexdigest()
            else:
                bare=block_h31_operator(blocks,rows,small)
                step_error=block_h31_operator(blocks,rows,small-large)
        else:
            blocks,_,_=cut_modals(axes,np.zeros(nmodes),field,12,pair_reference=False)
            bare=h31_operator(blocks,rows,small);step_error=h31_operator(blocks,rows,small-large)
        correction=np.einsum('aij,akl->ikjl',bare,angular).reshape(3*n,3*n)
        off_e,off_u=eigh(np.real_if_close(h1-correction),subset_by_index=(0,upper_count-1))
        ii,jj=linear_sum_assignment(-abs(uu.conj().T@off_u)**2);off_order=jj[np.argsort(ii)]
        off_e=off_e[off_order];off_u=off_u[:,off_order]
        off_m=u[:,0].conj()@d01@off_u
        sensitivities=[]
        for line in references:
            if line['strength_D2']<1e-10:continue
            index=3*line['upper_vibration']+line['upper_level']
            sensitivities.append(dict(**line,bare_H31_removed_frequency_change_cm=float(off_e[index]-eu[index]),
                bare_H31_removed_relative_strength_change=float(abs(off_m[index])**2/strength[index]-1),
                removal_state_overlap=float(abs(np.vdot(uu[:,index],off_u[:,index]))**2)))
        projected=np.einsum('iv,aij,jw->avw',u[:,:number].conj(),bare,u[:,:number],optimize=True)
        couplings=[]
        for v,w in combinations(range(1,number),2):
            if abs(e[w]-e[v])>200:continue
            axis=int(np.argmax(abs(projected[:,v,w])));value=float(abs(projected[axis,v,w]))
            if value>1e-6:couplings.append(dict(roots=[v,w],gap_cm=float(e[w]-e[v]),axis=axis,coefficient_cm=value))
        report['bare_H31']=dict(chart=field.coordinate_id,
            definition='B_a=(1/4)G_ia,kl {p_i,q_k q_l}; no induced contact term added to full metric',
            step=.002,comparison_step=.004,symmetry_removed_hessian_cm=removed,
            maximum_candidate_matrix_step_change_cm=float(np.max(abs(step_error))),
            near_resonant_couplings=couplings,line_sensitivities=sensitivities,
            interpretation='fixed-chart removal diagnostic; not a coordinate-invariant H31-only intensity')
    name=a.raw.stem.removesuffix('_raw')+'_direct'
    checkpoint=dict(vibrational_energies=e,coefficients=u,upper_energies=eu,amplitudes=moments,
        coriolis_cm=exact.coriolis_cm,rotational_cm=exact.rotational_cm,dipole_debye=exact.dipole_debye,
        occupations=np.array(parents,int),field_sha256=digest)
    if a.h31:checkpoint['bare_H31_reference_cm']=bare
    np.savez_compressed(a.output/(name+'.npz'),**checkpoint)
    report['seconds']=time.monotonic()-t0
    (a.output/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('DIRECT',name,'origins',(e-e[0])[:number].tolist(),'lines',len(references),'seconds',report['seconds'],flush=True)


if __name__=='__main__':main()
