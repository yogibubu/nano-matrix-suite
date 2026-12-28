"""Converge an interaction correction about a qualified independent spectrum.

rho = rho0_exact + (rho_coupled,B - rho_independent,B).
Both finite terms use the same coefficient basis. This is a fixed reference
completion, not a fit, an intensity rescaling, or a new Hamiltonian. Its basis
limit is the original coupled spectrum. Molecular convergence remains explicit.
"""
from copy import deepcopy
import numpy as np


def validate_matched_response_requests(coupled, independent):
    """Keep every field, including auxiliary states and optical data, identical."""
    c=deepcopy(coupled);u=deepcopy(independent)
    if c.get('dvr') is not None or u.get('dvr') is not None:
        raise ValueError('this reference completion requires no DVR block')
    if u.get('couplings') != []:
        raise ValueError('the control must remove only the explicit electronic interaction')
    c.pop('couplings');u.pop('couplings')
    for packet in (c,u):
        packet['controls'].pop('budgets',None)
    if c != u:
        raise ValueError('independent and coupled fields, state manifold or numerical controls differ')
    return dict(same_nuclear_and_optical_inputs=True,same_auxiliary_states=True,
        same_energy_references=True,interaction_removed_only_in_control=True)


def complete_reference_response(grid_cm, independent_exact, paired_profiles, *,
        source_strength_au2, relative_l1_tolerance, independent_reference_qualified,
        matched_requests_qualified):
    """Return every unscaled correction and its independent convergence record."""
    grid=np.asarray(grid_cm,float);reference=np.asarray(independent_exact,float)
    if (grid.ndim!=1 or len(grid)<2 or np.any(np.diff(grid)<=0)
            or reference.shape!=grid.shape or not np.isfinite(reference).all()
            or source_strength_au2<=0 or relative_l1_tolerance<=0
            or independent_reference_qualified is not True or matched_requests_qualified is not True):
        raise ValueError('qualified common-grid independent reference and positive controls required')
    previous=None;records=[];profiles=[];corrections=[];budgets=[]
    for pair in paired_profiles:
        budget=pair['budget']
        if budgets and budget<=budgets[-1]:raise ValueError('increasing paired basis budgets required')
        if pair.get('same_coefficient_basis') is not True or pair.get('quadratures_qualified') is not True:
            raise ValueError('both spectra require the same basis and qualified quadratures')
        c=np.asarray(pair['coupled_density'],float);u=np.asarray(pair['independent_density'],float)
        if c.shape!=grid.shape or u.shape!=grid.shape or not np.isfinite(c).all() or not np.isfinite(u).all():
            raise ValueError('finite matched profiles on the exact-reference grid required')
        correction=c-u;profile=reference+correction
        change=None if previous is None else float(np.trapezoid(abs(correction-previous),grid)/source_strength_au2)
        negative=float(-np.trapezoid(np.minimum(profile,0.),grid)/source_strength_au2)
        records.append(dict(budget=budget,relative_l1_correction_change=change,
            relative_negative_area=negative,
            integrated_strength_au2=float(np.trapezoid(profile,grid)),
            relative_interaction_correction=float(np.trapezoid(abs(correction),grid)/source_strength_au2)))
        profiles.append(profile);corrections.append(correction);budgets.append(budget);previous=correction
    if not records:raise ValueError('completed paired spectra required')
    passed=(len(records)>1 and records[-1]['relative_l1_correction_change']<=relative_l1_tolerance
        and records[-1]['relative_negative_area']<=relative_l1_tolerance)
    return dict(status='REFERENCE_CORRECTION_CONVERGED' if passed else 'REFERENCE_CORRECTION_REFINEMENT_REQUIRED',
        grid_cm=grid,independent_density=reference,coupled_density=profiles[-1],
        correction_density=corrections[-1],convergence=records,
        coupled_profiles=np.asarray(profiles),correction_profiles=np.asarray(corrections),
        source_strength_au2=float(source_strength_au2),relative_l1_tolerance=float(relative_l1_tolerance),
        photon_energy_factor_applied=False,normalized=False,negative_density_clipped=False,
        hamiltonian_changed=False,reference_coefficient=1.,correction_coefficient=1.)
