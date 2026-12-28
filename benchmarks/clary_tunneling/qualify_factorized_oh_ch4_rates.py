"""Finite numerical qualification of SCT metric / VTST flux / SCTST core.

Original PES fields, existing WL replicas, matched occupation reservoirs and
SAM--LAM--rotation statistics are reused. No PES calls or new DVR acquisition.
The effective 1D transmission uses the existing uniform semiclassical owner.
"""
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from compute_reference_lam_rates import (
    ROOT, DEST, DIRECTORY, T, NAMES, input_data, compute_spectra,
    complete_statistics, serial,
)
from compute_hch4_comparison import _grid
from matrix_kinetics import classical_step_thermal_integrals, factorized_vtst_tunnelling
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.rates import HC_OVER_KB_CM_K
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from qualify_oh_ch4_vtst import run as qualify_variational_ratio

OUT = ROOT / 'docs/reports/oh_ch4_factorized_kinetics_20261025'


def barriers(d, subdivisions=4, inner=.1, outer=.8):
    """Exact maxima of the piecewise-linear potentials used in transmission.

    Potential interpolation refinement is evaluated only on frozen analytic
    functions. This is neither electronic sampling nor a DVR acquisition.
    """
    x = constant_mass_coordinate(d['path'])
    grid_sct = _grid(np.r_[x, 0.], subdivisions)
    from scipy.interpolate import PchipInterpolator
    tops = np.empty((len(d['states']), 4))
    thresholds = np.maximum(np.maximum(d['values'][0], d['values'][-1]), d['R0'])
    for j in range(len(d['states'])):
        path = replace(d['path'], adiabatic_potential_cm=d['values'][:, j],
                       allow_endpoint_maximum=d.get('allow_endpoint_maximum', False))
        core = ActionEquivalentEckartCore(d['A'][j], d['B'][j], d['C'][j])
        model = SwitchedPathContinuation(path, core, inner_drop_fraction=inner,
                                        outer_drop_fraction=outer)
        grid = _grid(np.r_[x, 0., -np.array(model.windows[0]), model.windows[1]], subdivisions)
        tops[j] = [max(PchipInterpolator(x, path.adiabatic_potential_cm)(grid_sct)),
                   d['A'][j], d['A'][j], max(model.potential(grid))]
    return tops, thresholds


def classical_statistics(d, energy, tops, thresholds):
    integrals = classical_step_thermal_integrals(tops, thresholds,
                    temperatures_K=d['T'], energy_origin_cm=d['origin'], energy_upper_cm=energy[-1])
    dummy = np.empty((len(d['states']), tops.shape[1], 0))
    return complete_statistics(d, energy, dummy, save_spectra=False, thermal_integrals=integrals)


def factorize(d, quantum, classical, gamma, identity):
    # The fixed-saddle quasiclassical reference is column SCTST. The same
    # occupation measure, thresholds, LAM and rotors occur in all columns.
    saddle = classical['replica_rates'][:, [NAMES.index('SCTST')], :]
    return factorized_vtst_tunnelling(saddle, quantum['replica_rates'],
            classical['replica_rates'], gamma, statistics_id=identity)


def author_wagner(d, energy, folder, saddle_probabilities):
    folder.mkdir(exist_ok=True)
    request = folder / 'wagner_request.npz'
    np.savez(request, A=d['A'], B=d['B'], C=d['C'], E=energy,
             left=d['values'][0], right=d['values'][-1], R0=d['R0'])
    # The author's deep-tunnelling construction supplies the subbarrier
    # part. Retain the SAME Miller above-barrier continuation used by the
    # archived comparator, rather than setting that flux to zero.
    np.save(folder / 'wagner.npy', np.array(saddle_probabilities, copy=True))
    np.save(folder / 'wagner_done.npy', np.zeros(len(d['states']), bool))
    with (folder / 'wagner_original.log').open('w') as log:
        status = subprocess.run([sys.executable, str(ROOT / 'benchmarks/clary_tunneling/compute_reference_lam_rates.py'),
                    '--wagner-worker', str(request)], stdout=log, stderr=subprocess.STDOUT)
    if status.returncode or not np.all(np.load(folder / 'wagner_done.npy')):
        raise ValueError('original author Wagner calculation incomplete; no substituted comparator')
    return np.load(folder / 'wagner.npy')


def numerical_identities():
    temperature = np.array([200., 300., 1000.])
    beta = HC_OVER_KB_CM_K / temperature
    barriers_ = np.array([[1210., 1500.], [2010., 1800.]])
    thresholds = np.array([1200., 1900.])
    analytic = classical_step_thermal_integrals(barriers_, thresholds,
                temperatures_K=temperature, energy_origin_cm=1000., energy_upper_cm=40000.)
    direct = np.empty_like(analytic)
    for i, j, t in np.ndindex(analytic.shape):
        lo = max(barriers_[i, j], thresholds[i], 1000.)
        direct[i, j, t] = quad(lambda e: np.exp(-beta[t] * (e-1000.)), lo, 40000., epsabs=1e-10)[0]
    energy_shift = classical_step_thermal_integrals(barriers_+317., thresholds+317.,
                temperatures_K=temperature, energy_origin_cm=1317., energy_upper_cm=40317.)
    identity = dict(exact_step_integral_relative_error=float(np.max(abs(direct / analytic - 1))),
                    energy_origin_shift_relative_error=float(np.max(abs(energy_shift / analytic - 1))))
    if max(identity.values()) > 1e-11:
        raise ValueError('analytic canonical integral qualification failed')
    return identity


def metric_identities(d):
    """Same forbidden action in s with its mass and in shortened x.

    Check individual linear-potential intervals of the actual transmission
    discretization. Inside an interval x(s) is integrated from the same mass
    interpolant; this is a coordinate change, with no second mass factor.
    """
    from scipy.interpolate import PchipInterpolator
    s = d['path'].arc_bohr_sqrt_amu
    mass = PchipInterpolator(s, d['path'].effective_mass_ratio)
    x = constant_mass_coordinate(d['path'])
    source = d['values'][:, 0]
    errors = []
    for j in [0, len(s)//2, len(s)-2]:
        a, b = float(s[j]), float(s[j+1])
        width = quad(lambda q: np.sqrt(mass(q)), a, b, epsabs=1e-12)[0]
        if abs(width-(x[j+1]-x[j])) > 1e-9:
            raise ValueError('shortened-coordinate metric integral does not reproduce')
        va, vb = source[j:j+2]
        energy = min(va, vb)-1000.
        def potential(q):
            xx = quad(lambda r: np.sqrt(mass(r)), a, q, epsabs=1e-12)[0]
            return va+(vb-va)*xx/width
        direct = quad(lambda q: np.sqrt(2*mass(q)*(potential(q)-energy)/kinetic_scale_cm()), a, b, epsabs=1e-10)[0]
        transformed = quad(lambda q: np.sqrt(2*(va+(vb-va)*q/width-energy)/kinetic_scale_cm()), 0, width, epsabs=1e-10)[0]
        errors.append(abs(direct/transformed-1))
    zero = replace(d['path'], effective_mass_ratio=np.ones(len(s)))
    zero_x = constant_mass_coordinate(zero)
    result = dict(variable_mass_vs_shortened_action_relative_error=float(max(errors)),
                  zero_curvature_coordinate_error=float(max(abs(zero_x-(s-0.)))))
    if max(result.values()) > 1e-9:
        raise ValueError('SCT metric coordinate qualification failed')
    return result


def run():
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    old_path = DEST / 'OH_CH4/rates.json'
    old_hash = hashlib.sha256(old_path.read_bytes()).hexdigest()
    old = json.loads(old_path.read_text())
    variational = qualify_variational_ratio()
    gamma = np.array(variational['controls'][variational['selected_control']]['factor'])
    d = input_data('OH_CH4')
    # The source IRC already contains the absolute torsional ground level.
    # The local normal form excludes that LAM. Add it ONCE to its action-zero
    # scalar as well, using only excitation energies in the spectral sector.
    lam0 = float(d['extra_spectral_sectors'][0]['ground_included_in_source_cm'])
    d['A'] = d['A'] + lam0
    d['model'] = replace(d['model'], zero_point_cm=d['model'].zero_point_cm+lam0)
    d['output_directory'] = OUT / 'raw_quantum'
    measure = hashlib.sha256()
    for arr in [d['states'], d['weights'], d['A'], d['B'], d['C'], d['values'],
                d['model'].fundamentals_cm, d['model'].x_matrix_cm,
                d['rotation_energy'], d['rotation_weights'], d['logden'], d['logvolume'], T,
                [d['origin'], d['R0'], d['maximum']]]:
        measure.update(np.asarray(arr).tobytes())
    for sector in d['extra_spectral_sectors']:
        measure.update(np.asarray(sector['energies_cm']).tobytes())
        measure.update(np.asarray(sector['weights']).tobytes())
    identity_hash = measure.hexdigest()
    energy, table, diagnostics = compute_spectra(d)
    table[:, 2] = author_wagner(d, energy, OUT / 'author_wagner', table[:, 1])
    quantum = complete_statistics(d, energy, table, save_spectra=False)
    tops, thresholds = barriers(d)
    classical = classical_statistics(d, energy, tops, thresholds)
    combined = factorize(d, quantum, classical, gamma, identity_hash)
    replicas = combined['rates']
    rates = replicas.mean(axis=0)
    # These checks are algebraic controls of the production replicas, not a
    # second deterministic vibrational/counting model.
    classical_limit = factorize(d, classical, classical, gamma, identity_hash)['rates']
    target = gamma * classical['replica_rates'][:, [1], :]
    identities = numerical_identities()
    identities.update(metric_identities(d))
    identities['molecular_classical_limit_relative_error'] = float(np.max(abs(classical_limit / target - 1)))
    if identities['molecular_classical_limit_relative_error'] > 1e-12:
        raise ValueError('VTST counted more than once in the molecular classical limit')
    neutral = factorize(d, classical, classical, np.ones(len(T)), identity_hash)['rates']
    identities['neutral_VTST_classical_saddle_relative_error'] = float(np.max(abs(neutral/classical['replica_rates'][:, [1], :]-1)))
    sector_factor = np.array([1.4, 1.6, 1.8, 2., 2.2, 2.4, 2.6, 2.8])
    sector_control = factorized_vtst_tunnelling(
        classical['replica_rates'][:, [1], :]*sector_factor,
        quantum['replica_rates']*sector_factor, classical['replica_rates']*sector_factor,
        gamma, statistics_id=identity_hash)
    identities['common_LAM_rotation_factor_relative_error'] = float(np.max(abs(sector_control['rates']/(replicas*sector_factor)-1)))
    baseline = gamma * quantum['replica_rates']
    raw_comparison = dict(naive_Gamma_times_quantum_rates=baseline.mean(axis=0),
                          normalized_over_naive=rates / baseline.mean(axis=0))
    # Existing source protocol must remain unchanged when the optional
    # preintegrated reference is not supplied. Reproduce its raw calculation
    # from the same owner, undoing only the newly explicit local LAM origin.
    original_d = dict(d, A=d['A']-lam0,
                        model=replace(d['model'], zero_point_cm=d['model'].zero_point_cm-lam0))
    e0, p0, _ = compute_spectra(original_d)
    p0[:, 2] = np.load(DEST / 'OH_CH4/wagner.npy')
    reproduced = complete_statistics(original_d, e0, p0, save_spectra=False)
    identities['original_rate_reproduction_relative_error'] = float(np.max(abs(reproduced['rates'] / np.array(old['rates']) - 1)))
    if identities['original_rate_reproduction_relative_error'] > 1e-10:
        raise ValueError('source production rates do not reproduce; common measure not certified')
    end_transmission = np.max(abs(table[:, :, -1]-1.))
    del table, p0
    # Finite refinements of the fixed interpolation and thermal integral.
    controls = {}
    for name, kwargs in [('spatial8', dict(subdivisions=8)), ('energy5', dict(de=5.)),
                         ('switch_inner', dict(inner=.08, outer=.75)),
                         ('switch_outer', dict(inner=.12, outer=.85))]:
        ec, pc, _ = compute_spectra(d, only_hybrid=True, **kwargs)
        qc = complete_statistics(d, ec, pc, save_spectra=False)
        bc, fc = barriers(d, subdivisions=kwargs.get('subdivisions', 4),
                          inner=kwargs.get('inner', .1), outer=kwargs.get('outer', .8))
        cc = classical_statistics(d, ec, bc, fc)
        r = factorized_vtst_tunnelling(cc['replica_rates'][:, [1], :], qc['replica_rates'],
                        cc['replica_rates'][:, [3], :], gamma, statistics_id=identity_hash)
        controls[name] = dict(rates=r['rates'].mean(axis=0)[0],
            relative_change=r['rates'].mean(axis=0)[0] / rates[3] - 1,
            maximum_classical_barrier_change_cm=float(np.max(abs(bc-tops))))
        del pc
    result = dict(schema='matrix.oh_ch4.factorized_vtst_kinetics.v1', temperatures_K=T, names=NAMES,
        rates=rates, replica_rates=replicas, units=d['units'],
        gamma_VTST=gamma, variational_arc_A_sqrt_amu=variational['controls'][variational['selected_control']]['arc_A_sqrt_amu'],
        uncorrected_quantum_rates=quantum['rates'], classical_model_rates=classical['rates'],
        saddle_reference_rates=classical['rates'][1], quantum_correction=combined['quantum_correction'].mean(axis=0),
        classical_model_over_variational=combined['classical_model_over_variational'].mean(axis=0),
        WL_relative_standard_error=replicas.std(axis=0, ddof=1) / np.sqrt(len(replicas)) / rates,
        reactant_WL_relative_standard_error=d['reactant_WL_RSE'],
        combined_WL_relative_standard_error=np.hypot(replicas.std(axis=0, ddof=1) / np.sqrt(len(replicas)) / rates,
                                                    d['reactant_WL_RSE']),
        controls=controls, identities=identities, naive_comparison=raw_comparison,
        LAM_ground_added_to_local_normal_form_cm=lam0, LAM_ground_in_source_count=1,
        LAM_spectral_sector='excitations only; symmetry 3 once',
        reactant_anharmonic_ground_cm=d['R0'], frozen_ground_leads_cm=d['values'][[0, -1], 0],
        SCT_effective_mass_range=[min(d['path'].effective_mass_ratio), max(d['path'].effective_mass_ratio)],
        SCT_role='ground-channel effective mass used only through dx=sqrt(mu_SCT(s))*ds; QNF A/B/C fix the local core in x',
        maximum_quantum_transmission_deficit_at_upper_energy=end_transmission,
        equation=combined['equation'], statistics_id=identity_hash,
        finite_path_support=True, asymptotic_path_extension_performed=False,
        factorization_approximation=True, absolute_molecular_accuracy_qualified=False,
        path_dependent_LAM_spectrum=False, residual_dynamical_recrossing_included=False,
        no_new_PES_or_electronic_points=True, no_multidimensional_propagation=True,
        archived_rates_modified=False, source_rates_sha256=old_hash,
        source_hessian_factor=variational, transmission_diagnostics=diagnostics,
        elapsed_seconds=time.perf_counter()-started)
    used = [Path(__file__), ROOT/'packages/matrix-kinetics/src/matrix_kinetics/variational_tunnelling.py',
            ROOT/'packages/matrix-kinetics/src/matrix_kinetics/switched_continuation.py',
            ROOT/'packages/matrix-kinetics/src/matrix_kinetics/quartic_path_core.py',
            ROOT/'benchmarks/clary_tunneling/freeze_reference_sctst_sct.py',
            ROOT/'benchmarks/clary_tunneling/compute_reference_lam_rates.py',
            ROOT/'benchmarks/clary_tunneling/compute_hch4_comparison.py',
            DIRECTORY/'OH_CH4/complete_statistics.json', DIRECTORY/'OH_CH4/TS_torsion_DVR.npz',
            DEST/'OH_CH4/frozen_WL_measure.npz', DEST/'OH_CH4/owner_aligned_fields/normal_form.pickle']
    result['source_sha256'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in used}
    (OUT / 'rates.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(OUT / 'classical_barriers.npz', barriers_cm=tops, thresholds_cm=thresholds,
                        states=d['states'], temperatures_K=T, Gamma_VTST=gamma)
    if hashlib.sha256(old_path.read_bytes()).hexdigest() != old_hash:
        raise ValueError('archived rates modified during calculation')
    print('FACTORIZED RATES', rates, 'seconds', result['elapsed_seconds'], flush=True)
    return result


if __name__ == '__main__':
    run()
