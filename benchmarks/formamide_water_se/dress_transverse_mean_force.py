"""Paired DVR/harmonic potential-plus-kinetic force contribution to geometry.

The source normal transverse block is constant and diagonal. For modes
decoupled from the explicit coordinates at quadratic order, force balance
gives their leading mean displacement without an adiabatic-frequency
assumption. The reference check reports the error in the rotational observable
from using that transverse block in place of the complete parent force solve.
This is a linear-inertia response; higher transverse rotational vertices and
full intrinsic-H anharmonicity remain outside this qualification calculation.
"""
import argparse,json,hashlib,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cubic','frame','field','pilot','rotation','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_trinity.mean_force_dressing import periodic_reference_force_coefficients,harmonic_reference_mean_force
    from matrix_trinity.periodic_coupled_bath import DisplacedOscillatorPolynomials,fourier_tensor_operator
    from matrix_trinity.twisted_rotor_basis import restrict_exchange_sector
    z=np.load(a.cubic);frame=np.load(a.frame);nuclear=json.loads((a.pilot/'result.json').read_text())
    rotation=json.loads(a.rotation.read_text());request=nuclear['request'];data=np.load(a.pilot/'coefficient_fields.npz')
    h,c=z['H_cm'],z['C_cm'];n=len(h);fast=np.delete(np.arange(n),3);nb=n-4
    mass=np.load(a.field)['masses_amu']
    metric=cartesian_internal_rotation_metric(z['geometry_A'],mass,z['first'],z['second'])
    g0=metric['kinetic_cm'][:n,:n];g1=metric['kinetic_first_cm'][:n,:n,:]
    harmonic=harmonic_reference_mean_force(g0,h,c,g1);reference=harmonic['mean_force']
    if abs(h-data['parent_force']).max()>1e-6:raise ValueError('Force-dressing and periodic nuclear references differ')
    x=z['geometry_A']-np.average(z['geometry_A'],axis=0,weights=mass)
    inertia=np.einsum('i,ia,ia->',mass,x,x)*np.eye(3)-np.einsum('i,ia,ib->ab',mass,x,x)
    _,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    gradient=np.einsum('ia,ijk,jb->abk',axes,metric['kinetic_first_cm'][n:,n:,:],axes)*29979.2458/2
    hb=h[4:,4:];reference_fast=-np.linalg.solve(hb,reference[4:])
    full_reference_mean=-np.linalg.solve(h,reference)
    retained_mean=np.r_[np.zeros(4),reference_fast]
    mean_check=np.einsum('abi,i->ab',gradient,retained_mean-full_reference_mean)
    parent_observable_error=float(abs(mean_check).max())
    sb=np.diag(frame['bath_exchange']).astype(int);signs=np.r_[np.ones(4,int),sb]
    sf=signs[fast];bath_sign=np.diag(np.linalg.solve(data['frame_Q'],np.diag(sf)@data['frame_Q']))[3:]
    bath_sign=np.where(bath_sign<0,-1,1)
    qmap,pmap=data['frame_Q'],data['frame_P']
    states=np.load(a.pilot/'sector_1_states.npz');astates=states['active_occupations'];bstates=states['bath_occupations'];modes=states['modes']
    na,nh=len(astates),len(bstates)
    polynomials=DisplacedOscillatorPolynomials(3,nb,request['degree'],request['bath_total'],np.zeros(n-1))
    operators=[]
    for beta in range(4,n):
        if signs[beta]<0:
            operators.append(None);continue
        coeff=periodic_reference_force_coefficients(c,g1,3,signs,beta)
        common,average,product={},{},{}
        for k,v in coeff.items():
            common[k]=polynomials.terms(constant=v['scalar'],linear=qmap.T@v['linear'],
                second=qmap.T@v['second']@qmap,momentum_second=pmap.T@v['momentum_second']@pmap)
            average[k]=polynomials.terms(momentum_linear=pmap.T@v['mixed'])
            product[k]=polynomials.terms(constant=v['rotor'])
        operators.append(fourier_tensor_operator(modes,na,nh,common,average_blocks=average,product_blocks=product))
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'result.json').exists():raise FileExistsError('Completed mean-force dressing is preserved')
    rows=[]
    for sign in (1,-1):
        saved=np.load(a.pilot/f'sector_{sign}_states.npz');v=saved['vectors'][:,0];indices=saved['indices']
        force=np.zeros(nb)
        for i,op in enumerate(operators):
            if op is None:continue
            sector=restrict_exchange_sector(op,modes,astates,bstates,bath_sign,sign)
            if not np.array_equal(sector['indices'],indices):raise ValueError('Force observable and nuclear exchange sectors differ')
            force[i]=np.vdot(v,sector['operator']@v).real
        displacement=-np.linalg.solve(hb,force-reference[4:])
        change=np.einsum('abi,i->ab',gradient[:,:,4:],displacement)
        original=next(r for r in rotation['sectors'] if r['exchange_eigenvalue']==sign)
        tensor=np.array(original['hybrid_tensor_MHz'])+change;principal=np.linalg.eigvalsh(tensor)[::-1]
        row=dict(exchange_eigenvalue=sign,DVR_potential_plus_kinetic_force=force.tolist(),
            harmonic_reference_force=reference[4:].tolist(),mean_displacement_replacement=displacement.tolist(),
            rotational_mean_force_replacement_tensor_MHz=change.tolist(),
            dressed_tensor_MHz=tensor.tolist(),dressed_principal_ABC_MHz=principal.tolist(),dressed_BplusC_MHz=float(sum(principal[1:])))
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(new_QM=0,complete_field_modes=n,field_modes_removed=False,sectors=rows,
        parent_mean_force_rotation_closure_error_MHz=parent_observable_error,
        parent_mean_force_channel_qualified=parent_observable_error<=.01,
        dressed_centroid_BplusC_MHz=float(np.mean([r['dressed_BplusC_MHz'] for r in rows])),
        scope='Potential and kinetic transverse mean force, paired DVR-minus-harmonic contraction and reference linear inertia gradient',
        exchange_odd_coordinate_expectations='Zero by the complete physical exchange symmetry; source fields retained unchanged',
        limitations=['Reference linear inertia response; no global nonlinear transverse rotational vertices', 'Harmonic intrinsic-H displacement potential'],
        source_sha256={key:hashlib.sha256(getattr(a,key).read_bytes()).hexdigest() for key in ('cubic','frame','field','rotation')},
        final_DeltaVib_ready=False,SE_ready=False)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
