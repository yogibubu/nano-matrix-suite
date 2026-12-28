"""Finite-reference refinement of existing ZAFF Ln bond and bend-prior parameters.

The four parameter groups are fixed before controls are read. CM5 populations,
charge-response sites, covalent graph, functional forms and ligand parameters
remain frozen. Controls are never used by the least-squares owner.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

import numpy as np

from .lanthanide_qualification import BOHR_TO_ANGSTROM, model_fingerprint

REFINEMENT_SCHEMA='matrix.zaff.lanthanide_parameter_refinement.v1'
PARAMETER_FAMILY=('bond_depth','bond_exponent','bond_reference_distance','metal_bend_amplitude')


def _inverse_power_depths(model):
    """Read the physical depth through the same parser as the field runtime."""
    from matrix_zaff.seed_runtime import _inverse_power_bond_potential
    return np.asarray([_inverse_power_bond_potential(bond).depth for bond in model['bonds']])


def refine_lanthanide_seed_parameters(prior, training_reference, *, training_indices,
        evaluator=None, maximum_evaluations=2500):
    """Fit one frozen LnX3 artifact using declared training observations only.

    This is not a transferable elemental parameterization. Qualification is a
    separate call with untouched controls and the exact returned model bytes.
    """
    from scipy.optimize import least_squares
    if evaluator is None:
        from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
        evaluator=evaluate_zaff_seed_model
    xyz=np.asarray(training_reference['coordinates_angstrom'],float)
    energies=np.asarray(training_reference['energies_hartree'],float)
    gradients=np.asarray(training_reference['gradients_hartree_per_bohr'],float)
    direction=np.asarray(training_reference['direction_dxyz_bohr_dR_bohr'],float)
    indices=np.asarray(training_indices)
    if indices.ndim!=1 or indices.dtype.kind not in 'iu' or len(indices)<5 or len(np.unique(indices))!=len(indices) or np.any(indices<0) or np.any(indices>=len(xyz)):raise ValueError('at least five distinct predeclared training points required')
    center=int(training_reference['center_index'])
    if center not in indices or training_reference.get('selection_policy')!='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION':raise ValueError('fixed independent training design and center are required')
    if xyz.ndim!=3 or xyz.shape[1:]!=(4,3) or gradients.shape!=xyz.shape or energies.shape!=(len(xyz),) or direction.shape!=(4,3):raise ValueError('this owner refines only one declared LnX3 radial channel')
    if not all(np.all(np.isfinite(a)) for a in (xyz[indices],gradients[indices],energies[indices],direction)):raise ValueError('training observations must be finite')
    if prior.get('charge_model')!='CM5' or prior.get('zaff_gfnff_components',{}).get('enabled'):raise ValueError('this owner refines intrinsic CM5 ZAFF, not an EEQ hybrid')
    if prior.get('topology_bonds')!=[[0,1],[0,2],[0,3]] or any(b.get('functional_form')!='INVERSE_POWER_STRETCH' for b in prior['bonds']):raise ValueError('frozen LnX3 graph and inverse-power bonded form are required')
    if not all('lanthanide_reference' in b for b in prior['bonds']):raise ValueError('explicit lanthanide source priors required')
    original=model_fingerprint(prior)
    depths=_inverse_power_depths(prior)
    exponent=float(prior['bonds'][0]['exponent']);radius=float(prior['bonds'][0]['r0_angstrom'])
    angle_constants=[float(a['k_hartree_per_radian2']) for a in prior['angles']]
    if not angle_constants or any(a['atoms'][1]!=0 for a in prior['angles']):raise ValueError('only the frozen metal-centered bend priors may be refined')
    x0=np.zeros(4)
    lower=np.log([1e-4/float(np.max(depths)),.30/exponent,(radius-.45)/radius,1e-8])
    upper=np.log([.50/float(np.max(depths)),8./exponent,(radius+.45)/radius,10.])
    def candidate(parameters):
        model=deepcopy(prior);scale=np.exp(parameters)
        for bond,depth in zip(model['bonds'],depths):
            bond.update(depth_hartree=float(depth*scale[0]),d_e_hartree=float(depth*scale[0]),exponent=float(exponent*scale[1]),r0_angstrom=float(radius*scale[2]),
                source='ZAFF_LANTHANIDE_FINITE_QM_PARAMETER_FIT.v1',uncertainty_class='QM_FITTED_CANDIDATE_REQUIRES_INDEPENDENT_QUALIFICATION')
            bond['initial_curvature_hartree_per_angstrom2']=float(2*depth*scale[0]*(exponent*scale[1])**2/(radius*scale[2])**2)
        for angle,constant in zip(model['angles'],angle_constants):
            angle.update(k_hartree_per_radian2=float(constant*scale[3]),source='ZAFF_LANTHANIDE_FINITE_QM_PARAMETER_FIT.v1',uncertainty_class='QM_FITTED_RADIAL_AMPLITUDE_NOT_ANGULARLY_QUALIFIED')
        return model
    # Materialize only training targets before optimization. No validation
    # energies/forces enter objectives, starting points, bounds or selection.
    target_e=energies[indices]-energies[center]
    target_g=np.einsum('pij,ij->p',gradients[indices],direction)
    local_center=int(np.flatnonzero(indices==center)[0])
    coordinates=xyz[indices].copy()
    def residual(parameters):
        model=candidate(parameters)
        values=[evaluator(model,point) for point in coordinates]
        e=np.asarray([v.energy_hartree for v in values]);g=np.asarray([np.asarray(v.gradient_hartree_per_bohr).reshape(4,3) for v in values])
        radial=np.einsum('pij,ij->p',g,direction)
        return np.concatenate(((e-e[local_center]-target_e)/1e-4,(radial-target_g)/1e-4,1e-4*parameters))
    solution=least_squares(residual,x0,bounds=(lower,upper),x_scale='jac',max_nfev=int(maximum_evaluations),
        ftol=1e-11,xtol=1e-11,gtol=1e-9)
    model=candidate(solution.x)
    training_digest=hashlib.sha256()
    for value in (coordinates,energies[indices],gradients[indices],indices):training_digest.update(value.tobytes())
    report={'schema':REFINEMENT_SCHEMA,'prior_model_sha256':original,'parameter_family':list(PARAMETER_FAMILY),
        'training_indices':indices.tolist(),'training_sha256':training_digest.hexdigest(),'validation_observations_used':0,
        'optimized_parameter_log_scales':solution.x.tolist(),'optimizer_success':bool(solution.success),'optimizer_message':str(solution.message),
        'function_evaluations':int(solution.nfev),'maximum_evaluations':int(maximum_evaluations),'training_scaled_residual_maximum':float(np.max(np.abs(residual(solution.x)[:-4]))),
        'jacobian_singular_values':np.linalg.svd(solution.jac,compute_uv=False).tolist(),
        'CM5_topology_and_charge_response_preserved':True,'functional_forms_preserved':True,
        'scope':'One exact LnX3 CM5 artifact and its declared finite radial channel; no elemental or cross-ligand transfer'}
    model['lanthanide_parameter_refinement']={k:v for k,v in report.items() if k not in ('optimizer_message','jacobian_singular_values')}
    if model_fingerprint(prior)!=original:raise RuntimeError('refinement mutated the original prior')
    if model['charge_response']!=prior['charge_response'] or model['topology_bonds']!=prior['topology_bonds']:raise RuntimeError('refinement changed frozen CM5 response or graph')
    if [a['atomic_charge'] for a in model['nonbonded_atoms']]!=[a['atomic_charge'] for a in prior['nonbonded_atoms']]:raise RuntimeError('refinement changed CM5 populations')
    report['candidate_model_sha256']=model_fingerprint(model)
    return model,report


def refine_lanthanide_spf_parameters(parent, reference, *, training_indices,
        degrees=(4,6,8), evaluator=None, selection='smallest_passing_training_cv'):
    """Select an existing SPF form by leave-one-training-geometry validation.

    All final electronic controls remain inaccessible to this owner. The
    unchanged background is evaluated once per training geometry; the fit
    uses the exact analytic SPF energy and first-derivative columns.
    """
    from scipy.optimize import lsq_linear, minimize_scalar
    if evaluator is None:
        from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
        evaluator=evaluate_zaff_seed_model
    indices=np.asarray(training_indices,dtype=int)
    if len(indices)<5 or len(set(indices.tolist()))!=len(indices):raise ValueError('distinct fixed training geometries required')
    if parent.get('charge_model')!='CM5' or parent.get('topology_bonds')!=[[0,1],[0,2],[0,3]]:raise ValueError('intrinsic CM5 LnX3 parent required')
    center=int(reference['center_index'])
    if center not in indices or reference.get('selection_policy')!='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION':raise ValueError('fixed training design and center required')
    xyz=np.asarray(reference['coordinates_angstrom'],float)[indices]
    energy=np.asarray(reference['energies_hartree'],float)[indices]
    gradient=np.asarray(reference['gradients_hartree_per_bohr'],float)[indices]
    direction=np.asarray(reference['direction_dxyz_bohr_dR_bohr'],float)
    if not all(np.all(np.isfinite(v)) for v in (xyz,energy,gradient,direction)):raise ValueError('training observations must be finite')
    local_center=int(np.flatnonzero(indices==center)[0])
    minus=int(reference['minus_step_index']);plus=int(reference['plus_step_index'])
    if minus not in indices or plus not in indices:raise ValueError('central curvature training stencil is required')
    local_minus=int(np.flatnonzero(indices==minus)[0]);local_plus=int(np.flatnonzero(indices==plus)[0])
    background=deepcopy(parent);background['bonds']=[]
    values=[evaluator(background,x) for x in xyz]
    base_e=np.asarray([v.energy_hartree for v in values])
    base_g=np.asarray([np.asarray(v.gradient_hartree_per_bohr).reshape(4,3) for v in values])
    target_e=energy-energy[local_center]-(base_e-base_e[local_center])
    target_g=np.einsum('pij,ij->p',gradient-base_g,direction)
    reference_g=np.einsum('pij,ij->p',gradient,direction)
    step=(float(reference['offsets_angstrom'][plus])-float(reference['offsets_angstrom'][minus]))/BOHR_TO_ANGSTROM
    background_h=evaluator(background,xyz[local_center],hessian=True).hessian_hartree_per_bohr2
    target_h=float((reference_g[local_plus]-reference_g[local_minus])/step-direction.ravel()@np.asarray(background_h)@direction.ravel())
    vector=xyz[:,1:]-xyz[:,0,None,:];radii=np.linalg.norm(vector,axis=2)
    radial_direction=np.einsum('pij,ij->pi',vector/radii[:,:,None],direction[1:]-direction[0])
    weights=_inverse_power_depths(parent);weights/=np.mean(weights)
    anchor0=float(parent['bonds'][0]['r0_angstrom'])
    if tuple(degrees)!=(4,6,8):raise ValueError('predeclared SPF degrees are 4, 6 and 8')
    def matrices(anchor,degree):
        y=1-anchor/radii;powers=np.arange(2,degree+1)
        energy_columns=np.sum(weights[None,:,None]*y[:,:,None]**powers,axis=1)
        gradient_columns=np.sum(weights[None,:,None]*powers*y[:,:,None]**(powers-1)
            *(anchor/radii**2*BOHR_TO_ANGSTROM*radial_direction)[:,:,None],axis=1)
        y1=anchor/radii**2*BOHR_TO_ANGSTROM*radial_direction
        y2=BOHR_TO_ANGSTROM**2*anchor/radii**3*(np.sum((direction[1:]-direction[0])**2,axis=1)[None,:]-3*radial_direction**2)
        curvature_columns=np.sum(weights[None,:,None]*(powers*(powers-1)*y[:,:,None]**(powers-2)*y1[:,:,None]**2
            +powers*y[:,:,None]**(powers-1)*y2[:,:,None]),axis=1)
        return energy_columns-energy_columns[local_center],gradient_columns,curvature_columns
    def solve(anchor,degree,keep):
        e,g,h=matrices(anchor,degree);a=np.vstack((e[keep],g[keep]))/1e-4
        b=np.concatenate((target_e[keep],target_g[keep]))/1e-4
        if {local_center,local_minus,local_plus}.issubset(set(keep.tolist())):
            a=np.vstack((a,h[local_center]/1e-4));b=np.append(b,target_h/1e-4)
        scale=np.linalg.norm(a,axis=0)
        if np.any(scale<1e-14):return None
        normalized=a/scale
        if np.linalg.matrix_rank(normalized,tol=1e-11)!=degree-1:return None
        lower=np.full(degree-1,-np.inf);lower[0]=0.;lower[-1]=0.
        upper=np.full(degree-1,np.inf)
        # A fixed tiny ridge selects among nearly indistinguishable training
        # solutions; it is never adjusted from final-control errors.
        ridge=1e-6
        fit=lsq_linear(np.vstack((normalized,ridge*np.eye(degree-1))),np.concatenate((b,np.zeros(degree-1))),
            bounds=(lower,upper),tol=1e-11,max_iter=300)
        coefficients=fit.x/scale
        residual=a@coefficients-b
        return float(np.mean(residual**2)),coefficients
    def fit_anchor(degree,keep):
        low=max(.5,anchor0-.25);high=anchor0+.25
        probes=np.linspace(low,high,25)
        costs=[solve(a,degree,keep) for a in probes]
        scores=[v[0] if v is not None else np.inf for v in costs]
        best=int(np.argmin(scores))
        if not np.isfinite(scores[best]):raise ValueError('SPF training basis is not identified')
        result=minimize_scalar(lambda a:(solve(a,degree,keep) or (np.inf,))[0],
            bounds=(probes[max(0,best-1)],probes[min(len(probes)-1,best+1)]),method='bounded',options={'xatol':1e-9,'maxiter':100})
        return float(result.x),solve(result.x,degree,keep)[1]
    candidate_reports=[];solutions=[]
    all_points=np.arange(len(indices))
    for degree in degrees:
        validation=[]
        for held in all_points:
            if held==local_center:continue
            keep=all_points[all_points!=held];anchor,coefficients=fit_anchor(degree,keep)
            e,g,h=matrices(anchor,degree)
            fold_error=max(abs(e[held]@coefficients-target_e[held]),abs(g[held]@coefficients-target_g[held]))
            # When a gradient stencil endpoint is held out, curvature is also
            # an independent training-CV target: that row was excluded above.
            if held in (local_minus,local_plus):
                fold_error=max(fold_error,abs(h[local_center]@coefficients-target_h))
            validation.append(fold_error/1e-4)
        anchor,coefficients=fit_anchor(degree,all_points)
        e,g,h=matrices(anchor,degree)
        training=float(max(np.max(abs(e@coefficients-target_e)),np.max(abs(g@coefficients-target_g)))/1e-4)
        candidate_reports.append({'degree':degree,'maximum_leave_one_training_geometry_scaled_error':float(max(validation)),'maximum_training_scaled_error':training})
        solutions.append((anchor,coefficients))
    if selection not in ('smallest_passing_training_cv','minimum_training_cv'):raise ValueError('unknown training-only degree selector')
    acceptable=[i for i,r in enumerate(candidate_reports) if r['maximum_leave_one_training_geometry_scaled_error']<=.5] if selection=='smallest_passing_training_cv' else []
    selected=acceptable[0] if acceptable else min(range(len(degrees)),key=lambda i:candidate_reports[i]['maximum_leave_one_training_geometry_scaled_error'])
    anchor,coefficients=solutions[selected];model=deepcopy(parent)
    for bond,weight in zip(model['bonds'],weights):
        bond.update(functional_form='SPF_INVERSE_DISTANCE',r0_angstrom=anchor,coefficients_hartree=(coefficients*weight).tolist(),
            source='ZAFF_LANTHANIDE_FINITE_QM_SPF_REFINEMENT.v1',uncertainty_class='FINITE_RADIAL_QM_CANDIDATE')
        bond['initial_curvature_hartree_per_angstrom2']=float(2*coefficients[0]*weight/anchor**2)
    report={'schema':'matrix.zaff.lanthanide_spf_refinement.v3','parent_model_sha256':model_fingerprint(parent),
        'training_indices':indices.tolist(),'final_control_observations_used':0,'central_curvature_training':True,'curvature_cross_validation':True,'degrees_considered':list(degrees),
        'selection':('SMALLEST_DEGREE_WITH_TRAINING_CV_BELOW_HALF_GATE_ELSE_MINIMUM_TRAINING_CV' if selection=='smallest_passing_training_cv' else selection),
        'training_cv':candidate_reports,'selected_degree':degrees[selected],'anchor_angstrom':anchor,
        'coefficients_hartree_per_mean_bond':coefficients.tolist(),'CM5_topology_nonbonded_and_charge_response_preserved':True,
        'scope':'Only the bound LnX3 artifact and its finite symmetric radial channel; no angular or elemental transfer'}
    model['lanthanide_parameter_refinement']=deepcopy(report)
    report['candidate_model_sha256']=model_fingerprint(model)
    return model,report
