"""Certify nonlinear internal-chart transport back to the archived gauge."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from benzonitrile import load_internal, load_case
from matrix_trinity.coordinate_gauge import (QuadraticChartConnection,
    transport_sonic_field_second_order,transport_sonic_property_second_order)
from matrix_trinity.curvilinear_rechart import _symmetric_inputs
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.parsers import read_gaussian_log_geometry
from matrix_smith import read_gic_definition_from_xyzin
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--internal',type=Path,required=True)
    p.add_argument('--case',type=Path,required=True)
    a=p.parse_args()
    field,_,dipole,modal=load_internal(a.internal)
    source,_,original,reference=load_case(a.case)
    jets=np.load(a.internal/'coordinate_jets.npz')
    b=jets['second'];c=_symmetric_inputs(jets['third'])
    chain=np.einsum('iaj,akl->ijkl',b,b)
    inverse=[-b,_symmetric_inputs(-c+chain+chain.transpose(0,2,1,3)+chain.transpose(0,3,2,1))]
    gamma=np.sqrt(modal[0]*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    dimensionless=[]
    for rank,tensor in enumerate(inverse,2):
        result=tensor*gamma.reshape((-1,)+(1,)*rank)
        for axis in range(1,rank+1):
            shape=[1]*(rank+1);shape[axis]=len(gamma)
            result=result/gamma.reshape(shape)
        dimensionless.append(result)
    connection=QuadraticChartConnection(dimensionless[0],np.ones(len(gamma)),np.eye(len(gamma)),third=dimensionless[1])
    transported=transport_sonic_field_second_order(field,connection)
    restored=_modalize_sonic_field(transported)
    mechanical_errors=[float(np.max(abs(x-y))) for x,y in zip(restored[2:],reference[2:])]
    preparation=json.loads((a.internal/'report.json').read_text())
    mass_path=next(Path(name) for name in preparation['input_sha256'] if name.endswith('.fchk'))
    masses=read_gaussian_fchk(mass_path).masses_amu
    high=a.case.parents[1]/'sources/benzonitrile_revDSD_harmonic.out'
    x=np.asarray(read_gaussian_log_geometry(high).coordinates_angstrom)
    y=np.asarray(read_gic_definition_from_xyzin(a.internal/'internal.xyzin').reference_coordinates_angstrom)
    x-=np.average(x,axis=0,weights=masses);y-=np.average(y,axis=0,weights=masses)
    u,_,vt=np.linalg.svd(x.T@(masses[:,None]*y));rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    transformed=transport_sonic_property_second_order(dipole,connection)
    electrical_errors=[]
    for actual,expected in zip((transformed.first,transformed.second,transformed.third),(original.first,original.second,original.third)):
        actual=np.concatenate([np.einsum('ab,b...->a...',rotation,actual[k:k+3]) for k in (0,3)])
        electrical_errors.append(float(np.max(abs(actual-expected))))
    tolerance=1e-9
    print('round-trip errors',mechanical_errors,electrical_errors,flush=True)
    if max(mechanical_errors+electrical_errors)>tolerance:
        raise ValueError('internal/common-gauge round trip does not recover the archived operator')
    paths={'internal_field':a.internal/'internal_field.npz','internal_dipole':a.internal/'internal_dipole.npz',
           'original_field':a.case/'field.npz','original_dipole':a.case/'dipole.npz',
           'coordinate_jets':a.internal/'coordinate_jets.npz','implementation':Path(__file__)}
    report=dict(mechanical_max_errors_cm=mechanical_errors,electrical_max_errors_au=electrical_errors,
        equality_tolerance=tolerance,verified=True,new_electronic_jobs=0,
        reference_operator_reuse='All tensors recover the archived gauge to roundoff. Reuse the exact archived coefficients to avoid numerical residual G prime changing a cold-remainder branch.',
        scalar_density_pseudopotential_change_cm=float(field.pseudopotential_cm-source.pseudopotential_cm),
        scalar_rule='The forward coordinate-density scalar is removed on return to the original gauge; it is not a fitted spectral correction.',
        input_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()})
    (a.internal/'common_gauge_certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
