"""Molecular matched-function-space covariance, including the HW response.

This does not certify the physical field, basis or quadrature convergence.
It separates coordinate covariance from unequal native-basis truncations.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host,lobatto
from fluoroethylene_field import ResidentFluoroethyleneField
from fluoroethylene_metric_control import metric_control
from rovib_multimode_blocks import PermutedCoordinateField,contracted_blocks
from rovib_polynomial_control import native_polynomials
from rovib_block_polynomial_control import OrderedPolynomial
from rovib_block_kinetic_control import BlockKineticPolynomialControl
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from rovib_block_sampling import sample_block_marginals
from rovib_batched_transform import BatchedContractedProductRule
from rovib_coordinate_transport import TransportedProductRule,forward_map
from matrix_trinity import FullMetricWeakForm
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from matrix_trinity.herman_wallis import fundamental_dipole_orders
from analyze_fluoroethylene_ir import contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--retain',type=int,default=32);p.add_argument('--power',type=int,default=12)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve();saved=np.load(a.raw)
    provenance=json.loads(a.raw.with_suffix('.json').read_text());meta=provenance['source_candidate_metadata']
    if meta['chart']!='curvilinear':raise ValueError('curvilinear source required')
    source=ResidentFluoroethyleneField(root,meta['field_label'],'curvilinear')
    rect=ResidentFluoroethyleneField(root,meta['field_label'],'rectilinear')
    signature=hashlib.sha256((root/f"field_{meta['field_label']}.npz").read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    if signature!=str(saved['field_sha256']):raise ValueError('resident field differs')
    order=np.array(meta['mode_order'],int);field=PermutedCoordinateField(source,order)
    owners=meta['implementation_sha256']
    identity=signature+json.dumps(dict(chart='curvilinear',order=order.tolist(),
        geometry_source=owners['fluoroethylene_field.py'],metric_source=owners['full_metric.py']),sort_keys=True)
    axes=[lobatto(meta['grid'],(-meta['width'],meta['width'])) for _ in range(12)]
    blocks,_,_,_,_=contracted_blocks(axes,tuple(map(len,meta['groups'])),field,meta['levels'],
        np.array(source.record['mode_reflection_characters'])[order],cache_directory=root/'correlated_block_cache'/'curvilinear',source_signature=identity)
    rows=saved['product_configurations'];u=saved['precontraction_coefficients'][:,:a.retain]
    v,d=native_polynomials(root,source,meta['field_label']);v=OrderedPolynomial(v,order);d=OrderedPolynomial(d,order)
    g,e0,e1=metric_control(root,source)
    g=CoefficientPolynomial({tuple(p[order]):c[np.ix_(order,order)] for p,c in zip(g.powers,g.coefficients)})
    cache=Path(provenance['reference_directory']);receipt=json.loads((cache/'reference.json').read_text())
    if receipt['reference_sha256']!=provenance['reference_sha256']:raise ValueError('reference cache differs')
    control=BlockKineticPolynomialControl(field,blocks,rows,v,d,g,e0[order],e1[np.ix_(order,order)],
        exact_matrices=(np.load(cache/'H.npy',mmap_mode='r'),np.load(cache/'D.npy',mmap_mode='r')))
    ids,prob=sample_block_marginals(blocks,rows,np.sum(abs(u)**2,axis=1),a.power,761,antithetic=True)
    base=BatchedContractedProductRule(blocks,rows,control,coordinate_id=field.coordinate_id,indices=ids,probabilities=prob,
        batch_size=128,maximum_workspace_bytes=32*1024**3)
    c=FullMetricWeakForm(base,reference_hamiltonian=control.hamiltonian,reference_field=control.reference_field).project(transform=u)
    target=TransportedProductRule(base,rect,order,control.dipole)
    r=FullMetricWeakForm(target,reference_hamiltonian=control.hamiltonian,reference_field=control.reference_field).project(transform=u)
    exact_d=np.einsum('iv,aij,jw->avw',u,control.matrix,u,optimize=True)
    c['dipole_debye']+=exact_d;r['dipole_debye']+=exact_d
    errors={key:float(np.max(abs(c[key]-r[key]))) for key in c}
    # Independently differentiate the inverse-map determinant at interior
    # geometries, rather than assuming the density-gradient chain rule.
    rng=np.random.default_rng(719);q=rng.normal(scale=.5,size=(12,12))
    qr,_,inverse=forward_map(source.geometry,q,order)
    original=np.empty_like(q);original[:,order]=q
    qc,j=source.geometry.inverse_rectilinear(qr,jacobian=True)
    inverse_error=float(np.max(abs(qc-original)))
    jacobian_error=float(np.max(abs(j[:,order]-inverse)))
    ellc=source(original).log_density_gradient[:,order];ellr=rect(qr).log_density_gradient
    expected=ellr-np.einsum('sij,si->sj',inverse,ellc);h=1e-4;finite=np.zeros_like(expected)
    for k in range(12):
        delta=np.eye(12)[k]*h
        jp=source.geometry.inverse_rectilinear(qr+delta,jacobian=True)[1]
        jm=source.geometry.inverse_rectilinear(qr-delta,jacobian=True)[1]
        finite[:,k]=(np.linalg.slogdet(jp)[1]-np.linalg.slogdet(jm)[1])/(2*h)
    density_error=float(np.max(abs(expected-finite)))
    e,w=eigh(c['hamiltonian_cm']);vectors=u@w
    ii,jj=linear_sum_assignment(-abs(vectors.T)**2)
    parents=tuple(tuple(map(int,saved['product_normal_parents'][i])) for i in jj[np.argsort(ii)])
    fields=[contract(raw,e,w,name,'same physical function space').fundamental_field(parents)
        for raw,name in ((c,field.coordinate_id),(r,rect.coordinate_id))]
    hw=[]
    for mode in range(5):
        response=[fundamental_dipole_orders(f,mode,np.array(angular_momentum_operators(0)),
            np.array(angular_momentum_operators(1)),body_fixed_direction_cosines(0,1),maximum_bytes=1024**3) for f in fields]
        hw.append(dict(mode=mode,maximum_amplitude_difference_D=float(np.max(abs(response[0].amplitude-response[1].amplitude)))))
    passed=max(errors.values())<1e-7 and density_error<2e-6 and jacobian_error<1e-10 and inverse_error<1e-10 and max(x['maximum_amplitude_difference_D'] for x in hw)<1e-8
    report=dict(host=host,passed=bool(passed),field_sha256=signature,source_raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
        products=len(rows),retained=u.shape[1],samples=len(ids),operator_matrix_errors=errors,
        maximum_point_metric_covariance_error_cm=target.maximum_point_metric_covariance_error_cm,
        maximum_point_potential_difference_cm=target.maximum_point_potential_difference_cm,
        maximum_point_dipole_difference_D=target.maximum_point_dipole_difference_D,
        inverse_map_error=inverse_error,independent_inverse_jacobian_error=jacobian_error,
        independent_log_Jacobian_gradient_error=density_error,HW_response_covariance=hw,
        scope=__doc__,electronic_evaluations=0)
    (root/'chart_transport_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not passed:raise SystemExit('matched-space coordinate transport qualification failed')


if __name__=='__main__':main()
