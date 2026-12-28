"""Closed-data full saddle pullback into the regular bending chart.

No NN1 evaluator is instantiated. All potential derivatives come from the
acquired full source field, including its nonzero reference force. Full
rotation/internal kinetic jets use the same measure as the bending DVR.
"""
from pathlib import Path
import argparse, hashlib, json, pickle, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import MASS, CM_PER_HARTREE, save, verified_host
from qualify_coupled_bend import setup
from audit_regular_bending import audit
from reduced_molecular_models import KANG
import numpy as np
import torch
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.differentiable_valence import valence_displacement_torch
from matrix_trinity.reference_consistent_composite import pullback_potential_jet, tensor_fingerprint
from matrix_trinity.transition_state import TransitionStateField
from matrix_trinity.reactive_normal_form import reaction_only_normal_form
from matrix_dvr.differentiable_metric import internal_rotation_metric_torch, flat_measure_scalar_cm


def derivatives(function, point, maximum):
    values=[];current=function
    for _ in range(maximum):
        current=torch.func.jacfwd(current);values.append(current(point).detach().numpy())
    return values


def run(output):
    verified_host();folder=output/'common_field';folder.mkdir(exist_ok=True)
    chart,model,q,E,c=setup(output,0.)
    gate=audit(chart,q,np.eye(6),model)
    if not gate['passed']:raise ValueError('complete coordinate/metric covariance audit failed')
    save(folder/'coordinate_gate.json',gate)
    sf=dict(np.load(output/'saddle_field.npz'))
    cart=dict(np.load(output/'full_coordinate_audit/cartesian_+0.000.npz'))
    data=json.loads((output/'stationary.json').read_text())
    if json.loads(str(cart['source_sha256'])) != data['source_sha256']:
        raise ValueError('Cartesian and saddle fields refer to different original PES inputs')
    definition=read_gic_definition_from_xyzin(output/'saddle.xyzin')
    Lold=sf['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/abs(sf['frequencies_cm']))
    B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=cart['xyz']).rows)
    K=B@Lold
    displacement=valence_displacement_torch(definition,cart['xyz'])
    invK=torch.tensor(np.linalg.inv(K));qt=torch.tensor(q)
    native=lambda point:invK@displacement(chart.geometry_torch(point))
    origin=native(qt).numpy()
    if max(abs(origin))>1e-9:raise ValueError('source and target reference geometries differ')
    g0=Lold.T@cart['gradient']*CM_PER_HARTREE
    source=(np.array(0.),g0,sf['hessian'],sf['cubic'],sf['quartic'])
    native_maps=derivatives(native,qt,2)
    H=native_maps[0].T@source[2]@native_maps[0]+np.einsum('i,iab->ab',g0,native_maps[1])
    G=internal_rotation_metric_torch(chart.geometry_torch,MASS,qt)[0].numpy()[:6,:6]
    e,u=np.linalg.eigh(G);root=(u*np.sqrt(e))@u.T
    e,u=np.linalg.eigh(root@H@root);w=np.sign(e)*np.sqrt(abs(e));L=root@u/np.sqrt(abs(w))
    if np.count_nonzero(w<0)!=1:raise ValueError('common source field is not an index-one saddle')
    Lt=torch.tensor(L);zero=torch.zeros(6,dtype=torch.float64)
    geometry=lambda z:chart.geometry_torch(qt+Lt@z)
    mapping=lambda z:invK@displacement(geometry(z))
    maps=derivatives(mapping,zero,4)
    transported=pullback_potential_jet(source,maps)
    # Independent scalar differentiation includes every force/map contraction.
    constants=tuple(torch.tensor(v) for v in source)
    def source_scalar(z):
        a=mapping(z);f=constants
        return (f[0]+f[1]@a+.5*torch.einsum('ij,i,j->',f[2],a,a)
            +torch.einsum('ijk,i,j,k->',f[3],a,a,a)/6
            +torch.einsum('ijkl,i,j,k,l->',f[4],a,a,a,a)/24)
    independent=derivatives(source_scalar,zero,4)
    errors=[float(np.max(abs(a-b))) for a,b in zip(transported[1:],independent)]
    print('complete potential pullback errors',errors,flush=True)
    if max(errors)>1e-7:raise ValueError('source four-jet chain rule failed')
    metric=lambda z:internal_rotation_metric_torch(geometry,MASS,z)
    value,logvolume=metric(zero)
    first,l1=torch.func.jacfwd(metric)(zero)
    second,l2=torch.func.jacfwd(torch.func.jacfwd(metric))(zero)
    G=value.detach().numpy()[:6,:6];G1=first.detach().numpy()[:6,:6];G2=second.detach().numpy()[:6,:6]
    l1=l1.detach().numpy();l2=l2.detach().numpy()
    scalar=flat_measure_scalar_cm(G,G1,l1,l2)
    # The potential Hessian in oscillator-scaled coordinates is diag(sign(w)*abs(w)).
    harmonic_error=float(max(np.max(abs(G-np.diag(abs(w)))),np.max(abs(transported[2]-np.diag(w)))))
    if harmonic_error>1e-7:raise ValueError('potential and metric do not share a canonical quadratic frame')
    barrier=(data['saddle_energy_hartree']-data['reactant_energy_hartree'])*CM_PER_HARTREE
    field=TransitionStateField(w,transported[3],transported[4],G1,G2,scalar,
        'semidiagonal_model',barrier,'NN1:regular-full-internal-rotation')
    if np.max(abs(transported[1]))>1e-3:
        raise ValueError('reference force exceeds stationary normal-form tolerance; retain the force')
    nf=reaction_only_normal_form(field,maximum_bracket_pairs=50000000)
    (folder/'reaction_only_normal_form.pickle').write_bytes(pickle.dumps(nf))
    np.savez_compressed(folder/'regular_saddle_field.npz',gradient=transported[1],hessian=transported[2],
        cubic=transported[3],quartic=transported[4],G=G,G1=G1,G2=G2,scalar=scalar,
        frequencies_cm=w,displacement=L,reference=q,**{f'map{i+1}':v for i,v in enumerate(maps)})
    owners={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
        for name in ('matrix_smith.differentiable_valence','matrix_dvr.differentiable_metric',
                     'matrix_dvr.stereographic_bend','matrix_dvr.eckart_jet',
                     'matrix_trinity.reference_consistent_composite','matrix_trinity.reactive_normal_form',
                     'matrix_trinity.transition_state')}
    input_files=('saddle_field.npz','full_coordinate_audit/cartesian_+0.000.npz','stationary.json','saddle.xyzin')
    save(folder/'assembly.json',dict(source_calls=0,compute_host=verified_host(),
        owner_sha256=owners,input_sha256={p:hashlib.sha256((output/p).read_bytes()).hexdigest() for p in input_files},
        source_PES_sha256=data['source_sha256'],
        source_four_jet_sha256=tensor_fingerprint(source),target_four_jet_sha256=tensor_fingerprint(transported),
        coordinate_gate=gate,chain_rule_errors_cm=errors,canonical_quadratic_error_cm=harmonic_error,
        source_reference_force_cm=g0,target_reference_force_cm=transported[1],
        force_times_fourth_map_retained=True,
        source_quartic_coverage='semidiagonal_model; transformed without further dropping',
        signed_frequencies_cm=w,flat_measure_scalar_cm=scalar,
        rotation_included_in_metric=True,normal_form=nf.diagnostics,
        full_stable_sector_quantized=False,molecular_rates_qualified=False))
    print('complete common field',w,'scalar',scalar,nf.diagnostics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
