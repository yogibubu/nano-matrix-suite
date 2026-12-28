"""Finite-source sensitivity ensemble; no claimed independent extrapolation test.

Grouped wild residual perturbations retain the fixed E/G/H origin, inversion
parity, analytic family and source weighting. Qualification uses the original
five reserved points, never microwave data. This is a model sensitivity study,
not a statistical confidence interval or new electronic information.
"""
from copy import deepcopy
import hashlib
import os
import numpy as np
import json
from fit_three_hydrogen_surface import BASE, CM, save, basis, reference_values, orders_up_to_two, design
from matrix_dvr.coordinate_domains import TriangularGaussianDomain


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical qualification only')
    out = BASE/'continuation_sensitivity'
    path = BASE/'analytic_fit_lowenergy/selected_potential.json'
    model = json.loads(path.read_text())
    z = np.load(BASE/'native_modal_source_3D.npz')
    q, active = z['q'], z['active_modes']
    train = ~z['validation']
    zero = np.argmin(np.linalg.norm(q, axis=1))
    E = (z['energy_hartree']-z['energy_hartree'][zero])*CM
    g = z['gradient_hartree_per_q'][:, active]*CM
    h = z['hessian_hartree_per_q2'][:, active][:, :, active]*CM
    Y = np.array([E, *g.T, *[h[:, i, j] for i in range(3) for j in range(i, 3)]])
    base = reference_values(q, np.array(model['reference_hessian_cm']))
    mats = basis(q, model['powers'], np.array(model['scale']), model['exponential_parameters'])
    factor = np.array([.2**sum(o) for o in orders_up_to_two(3)])
    weight = 1/np.sqrt(1+(E/model['energy_weight_scale_cm'])**model['energy_weight_power'])
    A = (mats*factor[:, None, None]*weight[None, :, None])[:, train].reshape(-1, len(model['powers']))
    target = ((Y-base)*factor[:, None]*weight[None, :])[:, train]
    coef = np.array(model['coefficients_cm'])
    residual = target-(A@coef).reshape(target.shape)
    signatures = [min(tuple(np.round(v, 8)), tuple(np.round(-v, 8))) for v in q[train]]
    groups = {s:i for i,s in enumerate(sorted(set(signatures)))}
    group_index = np.array([groups[s] for s in signatures])
    rng = np.random.default_rng(20261025)
    trial_count = 2000
    signs = rng.choice([-1., 1.], size=(len(groups), trial_count))[group_index]
    perturbation = (residual[:, :, None]*signs[None, :, :]).reshape(len(A), trial_count)
    candidates = coef[:, None]+np.linalg.pinv(A, rcond=1e-12)@perturbation
    prediction = base[:, :, None]+np.einsum('knc,ct->knt', mats, candidates)
    err = prediction-Y[:, :, None]
    held = np.max(abs(err[0, ~train]), axis=0)
    grad = np.sqrt(np.mean(err[1:4, ~train]**2, axis=(0, 1)))
    hess = np.sqrt(np.mean(err[4:, ~train]**2, axis=(0, 1)))
    low = train & (E < 2000)
    low_rms = np.sqrt(np.mean(err[0, low]**2, axis=0))
    original_low = float(np.sqrt(np.mean((base+np.einsum('knc,c->kn',mats,coef)-Y)[0, low]**2)))
    eligible = np.flatnonzero((held <= 2.) & (grad <= 2*model['heldout_gradient_RMS_cm_per_q'])
        & (hess <= 2*model['heldout_hessian_RMS_cm_per_q2']) & (low_rms <= 2*original_low))
    domain = TriangularGaussianDomain.from_dict(json.loads((BASE/'mapped_NH2/Sbig_k3/request_provenance.json').read_text())['domain'])
    t = np.stack(np.meshgrid(*[np.linspace(-1,1,31)]*3,indexing='ij'),axis=-1).reshape(-1,3)
    nodes,_ = domain.evaluate(t)
    alpha = np.zeros((3,3))
    for a,(i,j) in zip(model['exponential_parameters'],[(i,j) for i in range(3) for j in range(i,3)]):
        alpha[i,j]=alpha[j,i]=a if i==j else a/2
    u = nodes/np.array(model['scale'])
    B = np.exp(np.einsum('ni,ij,nj->n',u,alpha,u))[:,None]*design(nodes,model['powers'],np.array(model['scale']),(0,0,0))
    v0 = .5*np.einsum('ni,ij,nj->n',nodes,np.array(model['reference_hessian_cm']),nodes)
    selected=[]
    for index in eligible:
        v = v0+B@candidates[:,index]
        if not np.all(np.isfinite(v)) or v.min() < -1e-3:
            continue
        member=deepcopy(model)
        member.update(coefficients_cm=candidates[:,index].tolist(),heldout_energy_max_cm=float(held[index]),
            heldout_energy_errors_cm=err[0,~train,index].tolist(),
            heldout_gradient_RMS_cm_per_q=float(grad[index]),heldout_hessian_RMS_cm_per_q2=float(hess[index]),
            training_energy_RMS_cm=float(np.sqrt(np.mean(err[0,train,index]**2))),
            training_energy_max_cm=float(np.max(abs(err[0,train,index]))),
            training_gradient_RMS_cm_per_q=float(np.sqrt(np.mean(err[1:4,train,index]**2))),
            training_hessian_RMS_cm_per_q2=float(np.sqrt(np.mean(err[4:,train,index]**2))),
            sensitivity_trial_index=int(index),sensitivity_source='Grouped wild E/G/H residual signs; fixed exponential parameters',
            selection_policy='First six deterministic residual-perturbation members passing original validation energy gate, doubled derivative/low-energy training RMS gates, and mapped-domain positivity',
            selection_uses_MW_data=False,statistical_confidence_model=False,independent_continuation_validation=False)
        for key in ('internal_group_CV_RMS_cm','internal_group_CV_low_energy_RMS_cm'):
            member.pop(key, None)
        name=f'member{len(selected)+1}'
        save(out/f'{name}.json',member)
        selected.append(dict(name=name,trial_index=int(index),heldout_max_cm=float(held[index]),
            low_energy_training_RMS_cm=float(low_rms[index]),closed_domain_minimum_cm=float(v.min())))
        if len(selected)==6:
            break
    report=dict(source_model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_points=95,training_points=90,
        validation_points=5,residual_groups=len(groups),trials=trial_count,source_gate_passing_trials=len(eligible),selected=selected,
        members_ready=len(selected)==6,seed=20261025,new_QM_jobs=0,selection_uses_MW_data=False,
        independent_extrapolation_validation=False,statistical_confidence_intervals=False,
        interpretation='Conditional finite-source model sensitivity; continuation beyond source support remains an analytic modeling assumption.')
    save(out/'ensemble.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
