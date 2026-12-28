"""Independent, artifact-bound qualification of a finite Ln radial channel.

This owner evaluates a frozen model against preselected electronic controls.
It neither selects new geometries nor fits parameters or changes model status.
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np

BOHR_TO_ANGSTROM = 0.529177210903
QUALIFICATION_SCHEMA = 'matrix.zaff.lanthanide_radial_qualification.v2'


def model_fingerprint(model: Mapping) -> str:
    return hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def qualify_lanthanide_radial_channel(model, reference, *, evaluator=None, validation_indices=None,
        energy_tolerance_hartree=1e-4, gradient_tolerance_hartree_per_bohr=1e-4,
        curvature_tolerance_hartree_per_bohr2=1e-4):
    """Qualify relative E, radial dE/dR and d²E/dR² at immutable controls.

    R is a declared collective coordinate in bohr, not a normalized mode.
    Constant electronic/core energy is aligned at the shared center only.
    Full Cartesian Hessians, other geometries and electronic states are out
    of scope. A failed gate never authorizes guided acquisition or capture.
    """
    if evaluator is None:
        from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
        evaluator=evaluate_zaff_seed_model
    tolerances=np.asarray([energy_tolerance_hartree,gradient_tolerance_hartree_per_bohr,curvature_tolerance_hartree_per_bohr2],dtype=float)
    if not np.all(np.isfinite(tolerances)) or np.any(tolerances<=0):raise ValueError('qualification tolerances must be finite and positive')
    xyz=np.asarray(reference['coordinates_angstrom'],dtype=float)
    energies=np.asarray(reference['energies_hartree'],dtype=float)
    gradients=np.asarray(reference['gradients_hartree_per_bohr'],dtype=float)
    offsets=np.asarray(reference['offsets_angstrom'],dtype=float)
    direction=np.asarray(reference['direction_dxyz_bohr_dR_bohr'],dtype=float)
    if xyz.ndim!=3 or xyz.shape[2]!=3 or len(xyz)<5 or energies.shape!=(len(xyz),) or gradients.shape!=xyz.shape or offsets.shape!=(len(xyz),) or direction.shape!=xyz.shape[1:]:raise ValueError('incomplete radial electronic panel dimensions')
    if not all(np.all(np.isfinite(a)) for a in (xyz,energies,gradients,offsets,direction)) or not np.any(direction):raise ValueError('radial panel must be finite with a nonzero coordinate direction')
    center=int(reference['center_index']);minus=int(reference['minus_step_index']);plus=int(reference['plus_step_index'])
    if len({center,minus,plus})!=3 or min(center,minus,plus)<0 or max(center,minus,plus)>=len(xyz):raise ValueError('invalid radial stencil indices')
    step=offsets[plus]-offsets[center]
    if step<=0 or not np.isclose(offsets[center]-offsets[minus],step,atol=1e-14,rtol=0):raise ValueError('one symmetric radial displacement magnitude is required')
    if not np.any(offsets<offsets[minus]) or not np.any(offsets>offsets[plus]):raise ValueError('independent controls must span both sides beyond the derivative stencil')
    expected=xyz[center]+(offsets-offsets[center])[:,None,None]*direction
    if not np.allclose(xyz,expected,rtol=0,atol=2e-12):raise ValueError('reference geometries do not follow the declared fixed radial coordinate')
    if reference.get('selection_policy')!='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION' or reference.get('fit_points')!=0:raise ValueError('independent fixed controls with no fitting are required')
    if reference.get('electronic_converged') is not True or reference.get('spin_state_accepted') is not True:raise ValueError('converged, spin-qualified electronic reference is required')
    if len(reference.get('source_fingerprints',[]))!=len(xyz) or any(not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in reference['source_fingerprints']):raise ValueError('each reference point needs an electronic-source fingerprint')
    held=np.arange(len(xyz)) if validation_indices is None else np.asarray(validation_indices)
    if held.ndim!=1 or held.dtype.kind not in 'iu' or not len(held) or len(np.unique(held))!=len(held) or np.any(held<0) or np.any(held>=len(xyz)):raise ValueError('distinct in-range independent validation indices required')
    fit_indices=model.get('lanthanide_parameter_refinement',{}).get('training_indices',[])
    if set(held.tolist()) & set(fit_indices):raise ValueError('training observations cannot qualify the fitted model')
    stencils=reference.get('curvature_validation_stencils',[(center,minus,plus)])
    if fit_indices and not reference.get('curvature_validation_stencils'):raise ValueError('refined parameters require independent curvature controls')
    hessian_points={center}
    for c,m,p in stencils:
        if len({c,m,p})!=3 or min(c,m,p)<0 or max(c,m,p)>=len(xyz):raise ValueError('invalid independent curvature stencil')
        if fit_indices and not {c,m,p}.issubset(set(held.tolist())):raise ValueError('curvature controls must be disjoint from training data')
        if not np.isclose(offsets[p]-offsets[c],step,atol=1e-14,rtol=0) or not np.isclose(offsets[c]-offsets[m],step,atol=1e-14,rtol=0):raise ValueError('all curvature controls require the same symmetric displacement magnitude')
        hessian_points.add(c)
    bound=model_fingerprint(model)
    values=[evaluator(model,point,hessian=(i in hessian_points)) for i,point in enumerate(xyz)]
    if model_fingerprint(model)!=bound:raise RuntimeError('qualification must not mutate the frozen model')
    calculated_e=np.asarray([v.energy_hartree for v in values])
    calculated_g=np.asarray([np.asarray(v.gradient_hartree_per_bohr).reshape(direction.shape) for v in values])
    radial_g=np.einsum('pij,ij->p',gradients,direction)
    model_g=np.einsum('pij,ij->p',calculated_g,direction)
    h=step/BOHR_TO_ANGSTROM
    centered_curvature=(radial_g[plus]-radial_g[minus])/(2*h)
    reference_curvature=2*(energies[plus]-2*energies[center]+energies[minus])/h**2-centered_curvature
    model_curvature=float(direction.ravel()@np.asarray(values[center].hessian_hartree_per_bohr2)@direction.ravel())
    reference_fd=(energies[plus]-energies[minus])/(2*step/BOHR_TO_ANGSTROM)
    consistency=abs(reference_fd-radial_g[center])
    e_error=(calculated_e-calculated_e[center])-(energies-energies[center])
    g_error=model_g-radial_g
    curvature_controls=[]
    for c,m,p in stencils:
        centered=float((radial_g[p]-radial_g[m])/(2*h))
        # Second derivative of the symmetric three-node quintic Hermite
        # interpolant. Exact through degree five; one displacement only.
        target=float(2*(energies[p]-2*energies[c]+energies[m])/h**2-centered)
        actual=float(direction.ravel()@np.asarray(values[c].hessian_hartree_per_bohr2)@direction.ravel())
        fd=float((energies[p]-energies[m])/(2*step/BOHR_TO_ANGSTROM))
        consistency=max(consistency,abs(fd-radial_g[c]))
        curvature_controls.append({'offset_angstrom':float(offsets[c]),'reference_hartree_per_bohr2':target,'model_hartree_per_bohr2':actual,'absolute_error_hartree_per_bohr2':abs(actual-target),'centered_gradient_reference_hartree_per_bohr2':centered})
    full_gradient_error=float(np.max(np.abs(calculated_g[held]-gradients[held])))
    errors=np.asarray([np.max(np.abs(e_error[held])),np.max(np.abs(g_error[held])),max(c['absolute_error_hartree_per_bohr2'] for c in curvature_controls)])
    if not np.all(np.isfinite(errors)):raise ValueError('model returned nonfinite qualification observables')
    checks=dict(zip(('relative_energy','projected_gradient','radial_curvature'),map(bool,errors<=tolerances)))
    checks['cartesian_gradient']=bool(full_gradient_error<=gradient_tolerance_hartree_per_bohr)
    checks['electronic_energy_gradient_consistency']=bool(consistency<=gradient_tolerance_hartree_per_bohr)
    passed=all(checks.values())
    eeq='eeq' in model.get('zaff_gfnff_components',{}).get('enabled',[])
    profile='ZAFF_WITH_EXPLICIT_GFNFF_EEQ' if eeq else 'ZAFF_CM5'
    reference_sha=hashlib.sha256(json.dumps(reference,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return {'schema':QUALIFICATION_SCHEMA,'model_sha256':bound,'reference_sha256':reference_sha,
        'curvature_reference_estimator':'THREE_NODE_E_G_QUINTIC_HERMITE_SINGLE_STEP','finite_difference_step_angstrom':float(step),'validation_indices':held.tolist(),'independent_curvature_controls':curvature_controls,'maximum_cartesian_gradient_error_hartree_per_bohr':full_gradient_error,
        'coordinate':'FROZEN_COLLECTIVE_RADIAL_R_BOHR','profile':profile,'checks':checks,'passed':passed,
        'status':'QUALIFIED_FOR_DECLARED_RADIAL_CHANNEL' if passed else 'FAILED_INDEPENDENT_ELECTRONIC_CONTROLS',
        'permits_guided_acquisition_or_capture':False,'global_lanthanide_qualification':False,
        'limits':'Only the bound artifact, state, scalar-relativistic reference level and sampled radial channel; no full-Hessian or other-channel qualification',
        'maximum_relative_energy_error_hartree':float(errors[0]),'maximum_projected_gradient_error_hartree_per_bohr':float(errors[1]),
        'radial_curvature_error_hartree_per_bohr2':float(errors[2]),'reference_radial_curvature_hartree_per_bohr2':float(reference_curvature),
        'model_radial_curvature_hartree_per_bohr2':model_curvature,'reference_energy_gradient_consistency_hartree_per_bohr':float(consistency),
        'tolerances':dict(zip(('energy_hartree','gradient_hartree_per_bohr','curvature_hartree_per_bohr2'),map(float,tolerances))),
        'points':[{'offset_angstrom':float(r),'relative_energy_error_hartree':float(e),'projected_gradient_error_hartree_per_bohr':float(g)} for r,e,g in zip(offsets,e_error,g_error)]}
