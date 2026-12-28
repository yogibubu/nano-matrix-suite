"""AH/VH state fields in one initial-state nuclear frame, before coupling.

No surface is diagonalized independently after transport. Negative adiabatic
curvatures remain explicit until electronic coupling and DVR are assembled.
"""
from dataclasses import replace
import hashlib
import numpy as np
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from .common_quadratic_modes import quadratic_operator_coefficients


def prepare_common_quadratic_operators(initial,final_states,*,electronic_gaps_cm,labels,pes_model,
        adiabatic_shift_states=None):
    states=(initial,)+tuple(final_states)
    gaps=np.asarray(electronic_gaps_cm,float)
    if (pes_model not in {'VH','AH','AS'} or len(final_states)!=len(labels)
            or len(set(labels))!=len(labels) or gaps.shape!=(len(final_states),)
            or not np.isfinite(gaps).all()
            or any(s.coordinate_identity!=initial.coordinate_identity for s in states)):
        raise ValueError('identified AH/VH/AS fields, labels and explicit state energy gaps required')
    if pes_model=='AS':
        selected=set(labels if adiabatic_shift_states is None else adiabatic_shift_states)
        if not selected or not selected.issubset(labels):
            raise ValueError('AS requires explicitly identified final-minimum states')
        # AS changes the displacement reference, not the initial oscillator
        # frequencies. The supplied final ESALC points are the constrained
        # minima. Auxiliary states excluded from this set retain their own
        # declared local expansion (e.g. a common-geometry VH reference).
        states=(initial,)+tuple(replace(s,
            force_constants_hartree=initial.force_constants_hartree,
            metric_inverse_amu=initial.metric_inverse_amu,gradient_hartree=None)
            if label in selected else s for label,s in zip(labels,final_states))
    elif adiabatic_shift_states is not None:
        raise ValueError('minimum-state selection belongs only to AS')
    frequency,transform,_,_=initial.modes()
    c=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE)
    mass_transform=transform/c;inverse=np.linalg.inv(mass_transform)
    origin=np.asarray(initial.reference_esalc)
    identity=hashlib.sha256(initial.coordinate_identity.encode()+mass_transform.astype('<f8').tobytes()+origin.astype('<f8').tobytes()).hexdigest()
    coefficients=[]
    for state in states:
        moved=replace(state,
            force_constants_hartree=mass_transform.T@state.force_constants_hartree@mass_transform,
            metric_inverse_amu=inverse@state.metric_inverse_amu@inverse.T,
            reference_esalc=inverse@(np.asarray(state.reference_esalc)-origin),
            gradient_hartree=None if state.gradient_hartree is None else mass_transform.T@state.gradient_hartree,
            coordinate_identity=identity)
        coefficients.append(quadratic_operator_coefficients(moved,frequency))
    q0,p0,g0,e0,_=coefficients[0]
    if max(np.max(abs(q0-np.diag(frequency))),np.max(abs(p0-np.diag(frequency))))>1e-7:
        raise ValueError('initial nuclear frame fails its independent harmonic reconstruction')
    return dict(pes_model=pes_model,coordinate_basis_id=identity,labels=list(labels),
        initial_frequencies_cm=frequency,dimensionless_to_esalc=transform/np.sqrt(frequency),
        initial=dict(potential_cm=q0,kinetic_cm=p0,linear_cm=g0,constant_cm=e0),
        final=[dict(potential_cm=q,kinetic_cm=p,linear_cm=g,constant_cm=float(gap+e))
            for gap,(q,p,g,e,length) in zip(gaps,coefficients[1:])],
        all_mixed_quadratic_terms_retained=True,residual_forces_retained=True,
        scope='prepared AH/VH/AS operators; electronic mixing, DVR partition and spectral convergence remain to be qualified',
        spectral_qualification=False)
