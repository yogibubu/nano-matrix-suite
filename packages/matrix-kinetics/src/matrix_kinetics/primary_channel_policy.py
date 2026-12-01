"""Molecule-independent choice of certified saddle core or coupled primaries.

Mode promotion is a planning diagnostic, not deletion of bath states and not
an implicit replacement of the local Hamiltonian. The existing GF P/A/S
observable classifier remains the owner of auxiliary/spectator reductions.
"""
import numpy as np
from matrix_trinity.transition_state import _basis, _action_polynomial_matrices


def plan_primary_channels(normal_form, bath_states, *, action_interval=(-.5,.5),
                          coverage=.95, degeneracy_tolerance_cm=10.,
                          maximum_states=4096, maximum_dense_bytes=512*1024**2):
    interval=np.asarray(action_interval,float)
    if (interval.shape!=(2,) or not np.all(np.isfinite(interval)) or not interval[0]<0<interval[1]
            or not np.isfinite(coverage) or not 0<coverage<=1
            or not np.isfinite(degeneracy_tolerance_cm) or degeneracy_tolerance_cm<0):
        raise ValueError('finite interval containing zero, coverage in (0,1] and nonnegative degeneracy tolerance required')
    stable=[i for i in range(len(normal_form.field.signed_frequencies_cm)) if i!=normal_form.field.reaction_mode]
    basis=_basis(bath_states,len(stable),maximum_states,maximum_dense_bytes)
    a,b,c=_action_polynomial_matrices(normal_form,basis,normal_form.polynomial)
    values,vectors=np.linalg.eigh(b)
    margin=64*np.finfo(float).eps*len(basis)*max(1.,float(np.max(abs(values))))
    zero_minimum=float(values[0]-margin)
    endpoint_minima=[float(np.linalg.eigvalsh(b+2*I*c)[0]-margin) for I in interval]
    common=dict(schema='matrix.kinetics.primary_channel_plan.v1',basis_id=normal_form.field.basis_id,
        bath_state_count=len(basis),all_supplied_states_retained=True,
        minimum_action_slope_at_zero_cm=zero_minimum,endpoint_minimum_slopes_cm=endpoint_minima,
        action_interval=interval.tolist(),reactive_mode=normal_form.field.reaction_mode,
        negative_slopes_clipped=False,rate_produced=False,
        secondary_tier_owner='matrix_gf.tiered_anharmonic.classify_anharmonic_modes',
        suggested_primary_set_is_not_a_convergence_certificate=True)
    if zero_minimum>0:
        curvature=float(np.linalg.norm(c,ord=2))
        radius=zero_minimum/(2*curvature) if curvature else float('inf')
        core=[max(float(interval[0]),-.9*radius),min(float(interval[1]),.9*radius)]
        common.update(route='sctst_with_tail_continuation' if min(endpoint_minima)<=0 else 'certified_local_sctst',
            primary_modes=[normal_form.field.reaction_mode],promoted_transverse_modes=[],
            certified_common_core_interval=core,
            requires_coupled_primary_surface=False,
            reason='the complete supplied bath is monotone at the saddle; any distant loss is handled outside a common certified core')
        return common
    bad=values<=margin
    # Spectral projector scores are invariant to rotations within the bad
    # eigenspace. Include full near-degenerate mode groups afterwards.
    probabilities=np.sum(abs(vectors[:,bad])**2,axis=1)
    scores=probabilities@np.array(basis,float)
    total=float(scores.sum());selected=[];accumulated=0.
    if total>0:
        for j in np.argsort(-scores,kind='stable'):
            if scores[j]<=0:continue
            selected.append(stable[int(j)]);accumulated+=float(scores[j])
            if accumulated>=coverage*total:break
    freq=np.array(normal_form.field.signed_frequencies_cm)
    changed=True
    while changed:
        expanded=set(selected)
        for i in selected:
            expanded.update(j for j in stable if abs(freq[j]-freq[i])<=degeneracy_tolerance_cm)
        changed=expanded!=set(selected);selected=sorted(expanded)
    common.update(route='coupled_primary_scattering',
        primary_modes=sorted([normal_form.field.reaction_mode,*selected]),
        promoted_transverse_modes=selected,
        unstable_subspace_dimension=int(bad.sum()),
        mode_scores=[dict(mode=i,score=float(w)) for i,w in zip(stable,scores)],
        covered_bad_subspace_occupation_fraction=accumulated/total if total else 0.,
        requires_coupled_primary_surface=True,certified_common_core_interval=None,
        reason='no action interval containing I=0 certifies the complete supplied bath; retain the implicated transverse coordinates in the primary scattering operator')
    return common
