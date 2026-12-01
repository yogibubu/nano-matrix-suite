"""Canonical separation of variational flux and quantum transmission.

The quantum correction is normalized by the quasiclassical passage of the
same effective channel model. This removes its existing canonical barrier
suppression before imposing the chosen VTST flux. The replacement of that
quasiclassical background by VTST is an explicit factorization approximation;
it is not an exact theorem for coupled molecular channels.

The empirical residual route instead preserves the existing quantum flux
and multiplies it once by an attenuated, explicitly declared recrossing
factor. It does not perform the classical-background replacement above.

DOS, occupation reservoirs, LAM and rotational convolution belong to their
existing statistical owners. This module never constructs a new measure.
"""
import numpy as np
from .rates import HC_OVER_KB_CM_K


def classical_step_thermal_integrals(barriers_cm, thresholds_cm, *,
        temperatures_K, energy_origin_cm, energy_upper_cm):
    """Exact integral of theta(E-max(barrier,threshold)) exp[-beta(E-origin)].

    Barriers have shape (occupation channels, transmission models). Physical
    thresholds have one value per occupation channel. The finite upper bound
    must be the same as the quantum energy integration. No energy-grid
    interpolation of the step is used.
    """
    raw = [barriers_cm, thresholds_cm, temperatures_K, energy_origin_cm, energy_upper_cm]
    if any(np.iscomplexobj(v) for v in raw):
        raise ValueError('real energies and temperatures required')
    barriers = np.asarray(barriers_cm, float)
    thresholds = np.asarray(thresholds_cm, float)
    temperature = np.asarray(temperatures_K, float)
    if (barriers.ndim != 2 or not barriers.size or thresholds.shape != (len(barriers),)
            or temperature.ndim != 1 or not len(temperature) or np.any(temperature <= 0)
            or not all(np.all(np.isfinite(v)) for v in [barriers, thresholds, temperature])
            or not np.isscalar(energy_origin_cm) or not np.isfinite(energy_origin_cm)
            or not np.isscalar(energy_upper_cm) or not np.isfinite(energy_upper_cm)
            or energy_upper_cm <= energy_origin_cm):
        raise ValueError('finite matching channel barriers, thresholds and energy limits required')
    lower = np.maximum(np.maximum(barriers, thresholds[:, None]), energy_origin_cm)
    beta = HC_OVER_KB_CM_K / temperature
    span = np.maximum(energy_upper_cm - lower, 0.)
    values = np.exp(-(lower[..., None] - energy_origin_cm) * beta)
    values *= -np.expm1(-span[..., None] * beta) / beta
    if not np.all(np.isfinite(values)):
        raise FloatingPointError('classical passage integral exceeds floating range')
    return values


def factorized_vtst_tunnelling(saddle_flux, quantum_flux, classical_model_flux,
                              variational_ratio, *, statistics_id):
    """k = Gamma_VTST * k_saddle * (Phi_Q / Phi_C_same_model).

    All three fluxes must use the same energy origin, reactant denominator,
    occupation measure, harmonic reservoirs, LAM and rotations. The caller
    supplies their common provenance identifier. Independent WL replicas
    should be passed together; the ratio is formed inside each replica.

    Replacing Phi_Q by Phi_C returns Gamma*k_saddle exactly. The diagnostic
    background ratio exposes the difference between the effective model's
    classical passage and the desired VTST flux. No empirical factor is fit.
    """
    if not isinstance(statistics_id, str) or not statistics_id.strip():
        raise ValueError('common statistical provenance identifier required')
    inputs = [saddle_flux, quantum_flux, classical_model_flux, variational_ratio]
    if any(np.iscomplexobj(a) for a in inputs):
        raise ValueError('real canonical fluxes and variational ratios required')
    arrays = [np.asarray(a, float) for a in inputs]
    if any(not a.size or not np.all(np.isfinite(a)) or np.any(a <= 0) for a in arrays):
        raise ValueError('strictly positive finite canonical fluxes and ratios required')
    if np.any(arrays[-1] > 1):
        raise ValueError('minimum-flux VTST ratio must not exceed one')
    try:
        saddle, quantum, classical, gamma = np.broadcast_arrays(*arrays)
    except ValueError as error:
        raise ValueError('matching or broadcast-compatible canonical flux shapes required') from error
    log_variational = np.log(saddle) + np.log(gamma)
    log_kappa = np.log(quantum) - np.log(classical)
    log_result = log_variational + log_kappa
    result = np.exp(log_result)
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise FloatingPointError('factorized canonical rate exceeds floating range')
    return dict(schema='matrix.kinetics.variational_tunnelling.v1', rates=result,
        variational_flux=np.exp(log_variational), quantum_correction=np.exp(log_kappa),
        classical_model_over_variational=np.exp(np.log(classical)-log_variational),
        log_rates=log_result, log_quantum_correction=log_kappa,
        statistics_id=statistics_id, variational_factor_applications=1,
        equation='k=Gamma_VTST*k_saddle*Phi_Q/Phi_C_same_model',
        classical_limit='Phi_Q=Phi_C gives k=Gamma_VTST*k_saddle',
        quasiclassical_background_replacement=True, factorization_approximation=True,
        residual_dynamical_recrossing_included=False,
        absolute_molecular_accuracy_qualified=False)


def scaled_residual_recrossing(harmonic_variational_ratio, residual_ratio):
    """Empirical attenuation of a harmonic VTST free-energy penalty.

    Gamma_res = Gamma_harm**alpha, 0 <= alpha <= 1. A constant residual
    Gamma is a declared empirical closure; its equivalent alpha(T) is
    diagnostic, not a derivation from anharmonic force constants. This does
    not estimate the overlap already represented by a local SCTST model.
    """
    if any(np.iscomplexobj(v) for v in [harmonic_variational_ratio, residual_ratio]):
        raise ValueError('real harmonic and residual recrossing factors required')
    harmonic, residual = np.broadcast_arrays(np.asarray(harmonic_variational_ratio, float),
                                             np.asarray(residual_ratio, float))
    if (not harmonic.size or not np.all(np.isfinite(harmonic))
            or not np.all(np.isfinite(residual)) or np.any(harmonic <= 0)
            or np.any(harmonic > 1) or np.any(residual < harmonic) or np.any(residual > 1)):
        raise ValueError('attenuation requires 0 < Gamma_harm <= Gamma_res <= 1')
    alpha = np.zeros_like(harmonic)
    active = harmonic < 1
    alpha[active] = np.log(residual[active]) / np.log(harmonic[active])
    return dict(schema='matrix.kinetics.scaled_residual_recrossing.v1',
        harmonic_ratio=harmonic, residual_ratio=residual, logarithmic_scale=alpha,
        equation='Gamma_res=Gamma_harm**alpha=exp(-alpha*DeltaDeltaG_harm/(kBT))',
        empirical=True, anharmonic_overlap_quantified=False,
        complete_VTST_replacement=False, transferable_value_qualified=False)


def apply_residual_recrossing(uncorrected_quantum_rates, recrossing, *,
        input_recrossing_applications, statistics_id):
    """Apply one empirical residual correction to an uncorrected quantum rate.

    This route retains the local/path dynamics already in the SCTST-based
    transmission. It does NOT divide by a classical-model flux or replace it
    by a full VTST flux. The harmonic VTST ratio motivates an attenuated
    empirical correction; it is not applied a second time.
    """
    if type(input_recrossing_applications) is not int or input_recrossing_applications != 0:
        raise ValueError('residual recrossing requires a rate with no previous recrossing factor')
    if not isinstance(statistics_id, str) or not statistics_id.strip():
        raise ValueError('uncorrected-rate statistical provenance required')
    if not isinstance(recrossing, dict):
        raise ValueError('explicit scaled residual recrossing policy required')
    if recrossing.get('schema') == 'matrix.kinetics.scaled_residual_recrossing.v1':
        policy = scaled_residual_recrossing(recrossing['harmonic_ratio'], recrossing['residual_ratio'])
    elif recrossing.get('schema') == 'matrix.kinetics.ts_flux_scaled_recrossing.v1':
        policy = ts_flux_scaled_recrossing(recrossing['harmonic_ratio'],
            recrossing['log_harmonic_TS_flux'], recrossing['log_anharmonic_TS_flux'],
            residual_multiplier=recrossing['residual_multiplier'])
    else:
        raise ValueError('unsupported residual recrossing policy')
    if np.iscomplexobj(uncorrected_quantum_rates):
        raise ValueError('real uncorrected quantum rates required')
    rates = np.asarray(uncorrected_quantum_rates, float)
    if not rates.size or not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError('positive finite uncorrected quantum rates required')
    corrected = rates * policy['residual_ratio']
    if not np.all(np.isfinite(corrected)) or np.any(corrected <= 0):
        raise FloatingPointError('residual-corrected rate exceeds floating range')
    return dict(schema='matrix.kinetics.empirical_residual_rates.v1', rates=corrected,
        recrossing=policy, recrossing_applications=1, statistics_id=statistics_id,
        equation='k_residual=Gamma_res*k_uncorrected_quantum',
        classical_background_renormalized=False, harmonic_VTST_applied_separately=False,
        empirical_recrossing_included=True, absolute_molecular_accuracy_qualified=False)


def ts_flux_scaled_recrossing(harmonic_variational_ratio, log_harmonic_ts_flux,
                            log_anharmonic_ts_flux, *, residual_multiplier=1.):
    """Scale the harmonic VTST free-energy penalty by a TS flux ratio.

    r=Phi_TS,harm/Phi_TS,anh; Gamma=eta*Gamma_harm**r. Both TS fluxes
    must use the SAME treatment of the reactive coordinate (a quasiclassical
    step at action zero), same energy origin and statistical sectors. A full
    tunnelling-enhanced SCTST rate must not be used as the denominator.

    The TS ratio is computed from the fields. Using it to scale a variational
    free-energy penalty is a semiempirical ansatz, not an identity. eta is an
    additional explicit residual recrossing parameter, absent by default.
    For r>1 the formula
    strengthens rather than attenuates the harmonic penalty; no clipping.
    """
    inputs=[harmonic_variational_ratio,log_harmonic_ts_flux,log_anharmonic_ts_flux,residual_multiplier]
    if any(np.iscomplexobj(v) for v in inputs):
        raise ValueError('real TS log fluxes and recrossing factors required')
    harmonic, log_h, log_a, eta = np.broadcast_arrays(*[np.asarray(v,float) for v in inputs])
    if (not harmonic.size or any(not np.all(np.isfinite(v)) for v in [harmonic,log_h,log_a,eta])
            or np.any(harmonic<=0) or np.any(harmonic>1) or np.any(eta<=0) or np.any(eta>1)):
        raise ValueError('finite TS log fluxes, 0<Gamma_harm<=1 and 0<eta<=1 required')
    ratio=np.exp(log_h-log_a)
    if not np.all(np.isfinite(ratio)) or np.any(ratio<=0):
        raise FloatingPointError('TS flux ratio exceeds floating range')
    scaled=np.exp(ratio*np.log(harmonic));residual=eta*scaled
    if np.any(residual<=0):
        raise FloatingPointError('TS-scaled recrossing underflow')
    return dict(schema='matrix.kinetics.ts_flux_scaled_recrossing.v1',
        harmonic_ratio=harmonic,log_harmonic_TS_flux=log_h,log_anharmonic_TS_flux=log_a,
        TS_flux_ratio=ratio,logarithmic_scale=ratio,scaled_variational_ratio=scaled,
        residual_multiplier=eta,residual_ratio=residual,
        equation='r=Phi_TS,harm/Phi_TS,anh; Gamma_res=eta*Gamma_harm**r',
        scale_from_computed_TS_flux=True,free_energy_scaling_ansatz_is_empirical=True,
        reactive_coordinate_tunnelling_in_scale=False,anharmonic_overlap_quantified=False,
        complete_VTST_replacement=False,transferable_value_qualified=False)


def channel_reweighted_variational_fluxes(arc, log_harmonic_channel_flux,
        log_anharmonic_ts_channel_flux, *, reference_index):
    """Transport TS anharmonic populations with harmonic channel flux ratios.

    Harmonic log fluxes have shape (surfaces, ..., channels, temperatures).
    Anharmonic TS log fluxes have shape (..., channels, temperatures), with
    identical channel identities and statistical weights. Include completed
    reservoirs as channels, or supply enough quadrature nodes for them; this
    routine does not silently discard an infinite occupation tail. LAM and
    rotational sectors must be included once by the statistical owner.

    The sole closure freezes each channel's anharmonic correction at its TS
    value. The resulting variational minimization is exact for that hybrid
    model, not exact molecular recrossing. Individual transport ratios may
    exceed one; minimize the SUM over channels, not each channel separately.
    """
    if any(np.iscomplexobj(v) for v in
           [arc, log_harmonic_channel_flux, log_anharmonic_ts_channel_flux]):
        raise ValueError('real arc and channel log fluxes required')
    s = np.asarray(arc, float)
    h = np.asarray(log_harmonic_channel_flux, float)
    a = np.asarray(log_anharmonic_ts_channel_flux, float)
    if (s.ndim != 1 or len(s) < 3 or np.any(np.diff(s) <= 0)
            or h.ndim < 3 or not h.size or h.shape[0] != len(s)
            or a.shape != h.shape[1:]
            or any(not np.all(np.isfinite(v)) for v in [s, h, a])
            or type(reference_index) is not int or not 0 <= reference_index < len(s)):
        raise ValueError('ordered surfaces and matching finite channel log fluxes required')
    transported = a[None, ...] + h - h[reference_index]
    logs = np.logaddexp.reduce(transported, axis=-2)
    harmonic = np.logaddexp.reduce(h, axis=-2)
    relative = logs - logs[reference_index]
    indices = np.argmin(relative, axis=0)
    return dict(schema='matrix.kinetics.channel_reweighted_variational_fluxes.v1',
        variational_ratio=np.exp(np.min(relative, axis=0)),
        harmonic_ratio=np.exp(np.min(harmonic-harmonic[reference_index], axis=0)),
        dividing_surface_arc=s[indices], relative_log_flux=relative,
        endpoint_minimum=(indices == 0) | (indices == len(s)-1),
        log_reference_flux=logs[reference_index],
        equation='Gamma=min_s sum_n F_a,n(TS)*F_h,n(s)/F_h,n(TS) / sum_n F_a,n(TS)',
        closure='channel anharmonic corrections frozen at TS',
        minimization_after_channel_sum=True, additional_empirical_multiplier=1.,
        exact_within_declared_hybrid_model=True, exact_dynamical_recrossing_claimed=False)


def rescale_variational_fluxes(arc, log_harmonic_flux, log_anharmonic_flux, *, reference_index):
    """Exact algebraic harmonic-to-anharmonic variational rescaling.

    Log-flux arrays share shape (surfaces, ..., temperatures), the same
    canonical rate units, reactant denominator, energy origin and surface
    family. Corrections C(s)=Phi_anh(s)/Phi_harm(s) are needed at ALL trial
    surfaces, not only the reference TS. Minimize again after rescaling.
    Exactness here is the algebraic identity within supplied flux models;
    it does not equate VTST with exact residual dynamical recrossing.
    """
    inputs=[arc,log_harmonic_flux,log_anharmonic_flux]
    if any(np.iscomplexobj(v) for v in inputs):raise ValueError('real arc and log fluxes required')
    s,h,a=[np.asarray(v,float) for v in inputs]
    if (s.ndim!=1 or len(s)<3 or np.any(np.diff(s)<=0) or h.ndim<2 or h.shape!=a.shape
            or h.shape[0]!=len(s) or not h.size
            or any(not np.all(np.isfinite(v)) for v in [s,h,a])
            or type(reference_index)is not int or not 0<=reference_index<len(s)):
        raise ValueError('ordered arc, matching finite surface log fluxes and reference index required')
    relative=h-h[reference_index]
    correction=a-h
    rescaled=relative+correction-correction[reference_index]
    harmonic_indices=np.argmin(relative,axis=0)
    anharmonic_indices=np.argmin(rescaled,axis=0)
    if np.any((anharmonic_indices==0)|(anharmonic_indices==len(s)-1)):
        raise ValueError('anharmonic variational minimum is at the finite path endpoint')
    log_gh=np.min(relative,axis=0);log_ga=np.min(rescaled,axis=0)
    direct=np.min(a-a[reference_index],axis=0)
    error=float(np.max(abs(log_ga-direct)))
    if error>1e-10:raise FloatingPointError('variational rescaling loses numerical precision')
    old=np.take_along_axis(rescaled,harmonic_indices[None,...],axis=0)[0]
    return dict(schema='matrix.kinetics.anharmonic_variational_rescaling.v1',
        harmonic_ratio=np.exp(log_gh),anharmonic_ratio=np.exp(log_ga),
        harmonic_dividing_surface_arc=s[harmonic_indices],
        anharmonic_dividing_surface_arc=s[anharmonic_indices],
        ratio_at_old_harmonic_surface=np.exp(old),
        log_surface_anharmonic_correction=correction,
        rescaled_relative_log_flux=rescaled,algebraic_log_identity_error=error,
        equation='Gamma_anh(s)=Gamma_harm(s)*C(s)/C(TS); minimize over s again',
        extra_empirical_multiplier=1.,rescaling_is_algebraic_identity=True,
        finite_surface_grid=True,exact_dynamical_recrossing_claimed=False)
