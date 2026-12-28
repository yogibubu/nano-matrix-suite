"""Transport a common-tangent cascade field through archived internal jets.

Potential, nonzero kinetic metric, M+E and the linear-surface M derivatives
are transformed together. Returning to the common gauge is checked explicitly.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.curvilinear_rechart import rechart_rectilinear_field,rechart_property_derivatives,_symmetric_inputs
from matrix_trinity.coordinate_gauge import QuadraticChartConnection,transport_sonic_field_second_order
from prepare_cascade_case import load_field


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','jets','source-field','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.case/'field.npz') as z:
        w,c,q,g2=(z[k] for k in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm','metric_second_cm'))
        if np.max(abs(z['metric_first_cm']))>1e-12:raise ValueError('Common tangent must have G prime zero')
    gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM;n=len(w)
    with np.load(a.source_field) as z:old_gamma=np.sqrt(z['frequencies_cm']*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    with np.load(a.case.parent/'reference.npz') as z:A=z['source_to_common_small']/old_gamma[:,None]*gamma[None,:]
    inverse=np.linalg.inv(A)
    with np.load(a.jets) as z:
        b=np.einsum('ia,abc,bj,ck->ijk',inverse,z['second'],A,A,optimize=True)
        t=np.einsum('ia,abcd,bj,ck,dl->ijkl',inverse,z['third'],A,A,A,optimize=True)
    b=(b+b.swapaxes(1,2))/2;t=_symmetric_inputs(t)
    def scale(x):
        value=x.copy()
        for axis in range(value.ndim):
            shape=[1]*value.ndim;shape[axis]=n;value*=gamma.reshape(shape)
        return value
    g2native=g2.copy()/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)
    g2native*=gamma[None,None,:,None]*gamma[None,None,None,:]/(gamma[:,None,None,None]*gamma[None,:,None,None])
    native=SonicVPT2Input(np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2),scale(c)/CM_PER_HARTREE,
        scale(q)/CM_PER_HARTREE,np.eye(n),np.zeros_like(c),g2native,0.,quartic_coverage='semidiagonal')
    internal,details=rechart_rectilinear_field(native,b,t);modal=_modalize_sonic_field(internal)
    with np.load(a.case/'dipole.npz') as z:props=[np.stack([scale(x) for x in z[k]]) for k in ('D1','D2','D3_repeated_model')]
    joint=[np.concatenate((x,x if rank==1 else np.zeros_like(x))) for rank,x in enumerate(props,1)]
    transported=rechart_property_derivatives(*joint,details['inverse_second'],details['inverse_third'])
    restored=rechart_property_derivatives(*transported,b,t)
    property_errors=[float(np.max(abs(x-y))) for x,y in zip(restored,joint)]
    back=[details['inverse_second'],details['inverse_third']];dimensionless=[]
    for rank,tensor in enumerate(back,2):
        value=tensor*gamma.reshape((-1,)+(1,)*rank)
        for axis in range(1,rank+1):
            shape=[1]*(rank+1);shape[axis]=n;value=value/gamma.reshape(shape)
        dimensionless.append(value)
    connection=QuadraticChartConnection(dimensionless[0],np.ones(n),np.eye(n),third=dimensionless[1])
    returned=transport_sonic_field_second_order(internal,connection)
    # The reverse density transformation removes the forward Jacobian scalar.
    # The tensor-only transport deliberately leaves this convention unchanged.
    returned=replace(returned,pseudopotential_cm=returned.pseudopotential_cm-details['pseudopotential_change_cm'])
    original=_modalize_sonic_field(load_field(a.case));common=_modalize_sonic_field(returned)
    mechanical_errors=[float(np.max(abs(x-y))) for x,y in zip(common[2:],original[2:])]
    if max(mechanical_errors)>1e-8 or max(property_errors)>1e-9:
        raise ValueError(f'Common-gauge transport failed: {mechanical_errors}, {property_errors}')
    np.savez_compressed(a.output/'internal_field.npz',**{name:np.asarray(getattr(internal,name)) for name in
        ('harmonic_sonic','cubic_sonic','quartic_sonic','metric_sonic','metric_first_sonic','metric_second_sonic','pseudopotential_cm')},
        frequencies_cm=modal[0],cubic_cm=modal[2],quartic_cm=modal[3],metric_first_cm=modal[4],metric_second_cm=modal[5])
    np.savez_compressed(a.output/'internal_property_jets.npz',first=transported[0],second=transported[1],third=transported[2])
    np.savez_compressed(a.output/'coordinate_jets.npz',second=b,third=t)
    report=dict(verified=True,modes=n,coordinate_model='Archived SMITH ESALC-I jets transported into the common mass-normal tangent',
        mechanical_roundtrip_max_errors_cm=mechanical_errors,property_roundtrip_max_errors_native=property_errors,
        potential_cubic_norm_before=float(np.linalg.norm(original[2])),potential_cubic_norm_after=float(np.linalg.norm(modal[2])),
        metric_first_norm=float(np.linalg.norm(modal[4])),metric_second_norm=float(np.linalg.norm(modal[5])),
        scalar_density_change_cm=float(internal.pseudopotential_cm),
        common_gauge_scalar_error_cm=float(abs(returned.pseudopotential_cm-native.pseudopotential_cm)),
        scalar_density_rule='The forward Jacobian density scalar is removed on return to the original flat measure; no spectral shift is fitted.',
        property_rule='Six joint M+E/M components; M retains all coordinate-curvature D2 and D3 terms. All mixed indices retained.',
        calculation_gauge='Reuse exact archived common-gauge coefficients after certified roundtrip; classify using internal tensors.',
        new_electronic_jobs=0,source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
            (a.case/'field.npz',a.case/'dipole.npz',a.case.parent/'reference.npz',a.jets,a.source_field,Path(__file__))})
    (a.output/'common_gauge_certificate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
