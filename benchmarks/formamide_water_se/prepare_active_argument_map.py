"""Geometry-only angular argument map for the unchanged accepted bath."""
from pathlib import Path
import hashlib, itertools, json, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart, build_gic_b_matrix
from matrix_chem.primitive_coordinates import grad_primitive
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_dvr.periodic_fields import PeriodicVectorField, fit_periodic_vector_field
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath, SmoothEnvelopeMap
from matrix_dvr.bath_reparameterization import ReparameterizedBath


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific numerics only')
    out = ROOT/'global_angular_chart'; src = ROOT/'analytic_4D'
    z = np.load(out/'analytic_transport_samples.npz'); native = np.load(src/'native_source.npz')
    q = z['q']; target = z['native_q']; N, d = q.shape; eye = np.eye(d, dtype=int)
    descriptor = json.loads((out/'enriched_moving_path.json').read_text()); t = descriptor['tree']
    tree = InternalTreeChart(tuple(t['order']), tuple(tuple(r) for r in t['references']))
    active = descriptor['active_indices']; primitives = [tree.primitives[k] for k in active]
    cfg = np.load(ROOT/'chart.npz'); change = np.load(src/'bath_source_polynomial.npz')['coordinate_rechart']
    S = cfg['sonic_displacement_per_q']@change
    definition = read_gic_definition_from_xyzin(ROOT/'smith.xyzin')
    chart = build_eckart_constrained_gic_chart(definition, cfg['reference_A'], cfg['masses_amu'], tolerance=1e-12, max_iterations=120)
    cache = out/'active_argument_geometry.npz'
    digest = hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in (q,target,z['geometry_A'],S,chart.rigid_constraint_rows))).hexdigest()
    if cache.exists() and str(np.load(cache)['input_digest']) == digest:
        first = np.load(cache)['first']
    else:
        first = np.empty((N,d,d))
        for k,x in enumerate(z['geometry_A']):
            B = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=x).rows)
            D = np.linalg.solve(np.vstack([B,chart.rigid_constraint_rows]),np.vstack([S,np.zeros((6,21))]))
            Bt = np.array([grad_primitive(p,x).reshape(-1) for p in primitives])
            first[k] = np.linalg.inv(Bt@D[:,:d])
        np.savez_compressed(cache, first=first,input_digest=digest)
    J0 = np.linalg.inv(native['theta_first'][0])
    Q0 = -np.einsum('ai,ijk,jb,kc->abc',J0,native['theta_second'][0],J0,J0,optimize=True)
    anchors = [(0,)*d]+[tuple(e) for e in eye]; coeff = [np.zeros(d)]+list(J0.T)
    for i in range(d):
        for j in range(i,d):
            anchors.append(tuple(eye[i]+eye[j])); coeff.append(Q0[:,i,j]*(.5 if i==j else 1.))
    orders = [(0,)*d]+[tuple(e) for e in eye]; observations = np.array([target]+[first[:,:,j] for j in range(d)])
    scale = np.max(abs(q),axis=0); bath = HermiteQuadraticBath.from_dict(json.loads((src/'hermite_bath_model_positions.json').read_text()))
    reference = bath.evaluate(target)
    rows = []
    (out/'active_argument_plan.json').write_text(json.dumps(dict(schema='matrix.benchmark.active_argument_plan.v1',
        degrees=[8,10], analytic_geometries=N,new_QM=0,transverse_basis_retained=True,
        bounded_auxiliary_margin_fraction=.1,physical_domain_restriction=False),indent=2)+'\n')
    for degree in (8,10):
        powers = [p for p in itertools.product(range(degree+1),repeat=d) if 3<=sum(p)<=degree]
        model,audit = fit_periodic_vector_field(q,observations,orders=orders,powers=powers,scales=scale,
            tail_lengths_radian=scale*2.,anchor_powers=anchors,anchor_coefficients=coeff,
            component_parity=-np.ones(d,int),relative_ridge=1e-14,derivative_weights=[1.]+[.15]*d,envelope_power=2)
        dest=out/f'active_argument_degree{degree}.json';dest.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        model=PeriodicVectorField.from_dict(json.loads(dest.read_text()))
        mapped=model.evaluate(q); direct=bath.evaluate(mapped,allow_extrapolation=True)
        composite=ReparameterizedBath(SmoothEnvelopeBath(bath,SmoothEnvelopeMap(bath.scale,.1)),model)
        result=composite.evaluate(q,allow_extrapolation=True)
        # This gate concerns additional map approximation, not source error.
        response=np.max(abs(result['response']-reference['response']),axis=1)
        lowering=abs(result['energy_lowering']-reference['energy_lowering'])
        bounded_delta=np.max(abs(result['response']-direct['response']),axis=1)
        row=dict(degree=degree,fit=audit,maximum_argument_error_native=float(np.max(abs(mapped-target))),
            source_maximum_argument_error_native=float(np.max(abs(mapped[:13]-target[:13]))),
            maximum_added_response_error_native=float(response.max()),source_added_response_error_native=float(response[:13].max()),
            maximum_added_lowering_error_cm=float(lowering.max()),source_added_lowering_error_cm=float(lowering[:13].max()),
            bounded_map_response_change_native=float(bounded_delta.max()),
            reference_first_error=float(np.max(abs(np.stack([model.evaluate(np.zeros((1,d)),e)[0] for e in eye],axis=-1)-J0))),
            reference_second_error=float(np.max(abs(np.stack([np.stack([model.evaluate(np.zeros((1,d)),e+f)[0] for f in eye],axis=-1) for e in eye],axis=-2)-Q0))),
            passes_added_source_gate=bool(response[:13].max()<1e-4 and lowering[:13].max()<.05),
            physical_tail_accuracy_qualified=False,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    (out/'active_argument_comparison.json').write_text(json.dumps(dict(cases=rows,new_QM=0,automatically_adopted=False),indent=2)+'\n')


if __name__=='__main__':main()
