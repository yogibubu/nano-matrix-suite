"""Independent thermal qualification of SATI's contracted promoted coordinate.

These controls concern only the DVR/electronic factor. They do not replace
convergence of the complete correlated DVR/SAM molecular spectrum.
"""
import numpy as np
from scipy.sparse import csr_matrix
from .coupled_dvr_thermal import CoupledDVRThermalOperator,coupled_dvr_thermal_profile


def promoted_coordinate_thermal_control(fields, grid_cm, *, temperature_K=300.,
        sigma_cm=50., maximum_steps=2400, checkpoint_steps=16,
        relative_l1_tolerance=1.e-5, maximum_states=60000000,
        maximum_bytes=64*1024**3):
    """Use all finite-DVR initial levels, with no SAM factorization implied."""
    initial=np.asarray(fields['initial']['dvr_hamiltonian_cm'],float)
    final=np.asarray(fields['final']['dvr_hamiltonian_cm'],float)
    dipoles=np.asarray(fields['optical']['dvr_dipoles_au'],float)
    nr=len(initial)
    if nr<1 or final.shape[0]%nr:
        raise ValueError('identified finite promoted-coordinate operators required')
    ne=final.shape[0]//nr
    operator=CoupledDVRThermalOperator(csr_matrix((ne,ne)),final,ne,
        maximum_states=maximum_states,maximum_bytes=maximum_bytes)
    profile,audit=coupled_dvr_thermal_profile(operator,initial,dipoles,
        np.empty((0,ne,3)),np.empty(0),np.empty(0),np.empty(0),
        np.empty(0,dtype=int),0,grid_cm,temperature_K=temperature_K,
        initial_state_count=nr,sigma_cm=sigma_cm,maximum_steps=maximum_steps,
        checkpoint_steps=checkpoint_steps,relative_l1_tolerance=relative_l1_tolerance)
    return profile,audit


def qualify_promoted_coordinate_sequence(fields,grid_cm,*,relative_tolerance=.005,**controls):
    """Compare explicitly supplied basis/domain refinements without new QM."""
    grid=np.asarray(grid_cm,float)
    if not np.isfinite(relative_tolerance) or relative_tolerance<=0 or len(fields)<2:
        raise ValueError('at least two declared refinements and a positive tolerance required')
    records=[];previous=None;old_strength=None;profiles=[]
    for packet in fields:
        profile,audit=promoted_coordinate_thermal_control(packet,grid,**controls)
        strength=audit['source_strength_au2']
        if strength<=0:raise ValueError('nonzero optical source required for qualification')
        delta=None if previous is None else float(np.trapezoid(abs(profile-previous),grid)/strength)
        change=None if old_strength is None else abs(strength/old_strength-1)
        records.append(dict(dvr=packet['dvr_audit'],thermal=audit,
            relative_l1_change=delta,relative_source_change=change))
        previous=profile;old_strength=strength;profiles.append(profile)
    passed=records[-1]['relative_l1_change']<=relative_tolerance and records[-1]['relative_source_change']<=relative_tolerance
    return dict(status='PASS' if passed else 'DVR_REFINEMENT_REQUIRED',records=records,
        profiles=profiles,wavenumbers_cm=grid,relative_tolerance=relative_tolerance,
        scope='promoted coordinate and electronic factor only; full DVR/SAM convergence remains required',
        new_electronic_solves=0)
