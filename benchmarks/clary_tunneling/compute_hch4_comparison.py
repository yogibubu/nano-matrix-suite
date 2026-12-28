"""Four-model H+CH4 constants on the common frozen path-channel support.

Native HDCPT2 regularization, frozen Wang--Landau occupation measure,
infinite last-gap harmonic cones and positive rotational convolution.
No PES calls, multidimensional propagation or fitted reference rates.
"""
import argparse
import ctypes
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
from numba import njit
from scipy.constants import atomic_mass, h, k
from scipy.integrate import simpson
from scipy.special import expit, logsumexp

from qualify_hch4_switch import prepare_channels
from qualify_pas_hch4 import REPORT, ROOT, MASSES, serial
from audit_hch4_sctst_core import REFERENCE
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_kinetics.rates import C_CM_S
from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from wagner2013_reference import PARAMETERS, AUTHOR_KCAL_PER_CM, compile_reference, SHA256 as WAGNER_SHA

DIRECTORY = REPORT/'hch4_four_model_comparison'
NAMES = ['SCT', 'SCTST', 'SCTST+Wagner', 'SCTST+SCT']
TEMPERATURES = np.array([200., 250., 300., 400., 500., 600., 800., 1000.])
R0 = 9707.553918584224
# Seven bound product modes at the last qualified frozen product-side field.
# Includes the electronic product/reactant offset, exactly once.
P0 = 8576.683522219888 + 1009.5414439


@njit
def uniform_probabilities(x, potential, energies, scale):
    """Uniform SCT transmission with piecewise-linear forbidden actions.

    Disconnected forbidden contributions are summed as in the shared SCT
    owner; no coherent phases or multidimensional scattering are introduced.
    """
    top = np.max(potential)
    floor = max(potential[0], potential[-1])
    result = np.zeros(len(energies))
    for j in range(len(energies)):
        energy = energies[j]
        if energy <= floor:
            continue
        if energy >= 2*top-floor:
            result[j] = 1.
            continue
        reflected = energy > top
        working = 2*top-energy if reflected else energy
        action = 0.
        for i in range(len(x)-1):
            a, b = potential[i]-working, potential[i+1]-working
            if a <= 0 and b <= 0:
                continue
            if a > 0 and b > 0:
                sa, sb = np.sqrt(a), np.sqrt(b)
                piece = (2./3.)*(a+sa*sb+b)/(sa+sb)
            elif a > 0:
                piece = (2./3.)*a*np.sqrt(a)/(a-b)
            else:
                piece = (2./3.)*b*np.sqrt(b)/(b-a)
            action += (x[i+1]-x[i])*piece*scale
        exponential = np.exp(-2*action)
        probability = exponential/(1+exponential)
        result[j] = 1-probability if reflected else probability
    return result


def _grid(edges, subdivisions=4):
    edges = np.unique(edges)
    return np.unique(np.r_[edges[-1], (edges[:-1, None]+
        np.diff(edges)[:, None]*np.arange(subdivisions)/subdivisions).ravel()])


def _worker(request_file):
    """Single isolated process; the author's unchanged Fortran may STOP."""
    request = np.load(request_file)
    table = np.load(DIRECTORY/'probabilities.npy', mmap_mode='r+')
    done = np.load(DIRECTORY/'wagner_done.npy', mmap_mode='r+')
    energies = request['energies']
    lib = ctypes.CDLL(str(compile_reference()))
    D = ctypes.c_double
    for j in np.flatnonzero(request['retained']):
        if done[j]:
            continue
        A, B, C, floor = (float(request[key][j]) for key in ['A', 'B', 'C', 'floor'])
        parameters = {key: D(0.) for key in PARAMETERS}
        initial = dict(v1=(A-R0)*AUTHOR_KCAL_PER_CM,
            rho=np.sqrt((A-P0)/(A-R0)), amass=1., hwf=B,
            d=B*B/(4*C)*AUTHOR_KCAL_PER_CM)
        for key, value in initial.items():
            parameters[key] = D(value)
        lib.papprep_(*[ctypes.byref(parameters[key]) for key in PARAMETERS])
        table[j, 2] = table[j, 1]
        indices = np.flatnonzero((energies > max(floor, R0)) & (energies < A))
        for index in indices:
            arguments = dict(parameters, egy=D((energies[index]-R0)*AUTHOR_KCAL_PER_CM),
                             theta=D(), prob=D(), probc=D())
            order = 'egy Db v1 rho headr headp headb zbr zbp zrb zpb theta fpia prob probc'.split()
            lib.thetamaker_(*[ctypes.byref(arguments[key]) for key in order])
            probability = arguments['probc'].value
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ArithmeticError(f'invalid Wagner probability, channel {j}, energy index {index}')
            table[j, 2, index] = probability
        done[j] = True
        if j % 500 == 0:
            table.flush()
            done.flush()
    table.flush()
    done.flush()


def spectra():
    DIRECTORY.mkdir(exist_ok=True)
    raw, retained, states, beta, base, values = prepare_channels(TEMPERATURES)
    energy = R0+np.arange(0., 50000.1, 10.)
    source = b''.join((ROOT/file).read_bytes() for file in [
        'packages/matrix-kinetics/src/matrix_kinetics/switched_continuation.py',
        'benchmarks/clary_tunneling/compute_hch4_comparison.py',
        'benchmarks/clary_tunneling/qualify_hch4_switch.py'])
    fingerprint = hashlib.sha256(source+values.tobytes()+raw['A_cm'].tobytes()).hexdigest()
    manifest = DIRECTORY/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint'] != fingerprint:
        raise ValueError('comparison cache differs from the current calculation; use a fresh directory')
    if not manifest.exists():
        table = np.lib.format.open_memmap(DIRECTORY/'probabilities.npy', mode='w+',
            dtype=float, shape=(len(retained), 4, len(energy)))
        table[:] = 0.
        np.save(DIRECTORY/'path_done.npy', np.zeros(len(retained), bool))
        np.save(DIRECTORY/'wagner_done.npy', ~retained)
        manifest.write_text(json.dumps(dict(fingerprint=fingerprint, energy_step_cm=10.,
            names=NAMES, energy_origin_cm=R0, maximum_excitation_cm=50000.), indent=2)+'\n')
    table = np.load(DIRECTORY/'probabilities.npy', mmap_mode='r+')
    done = np.load(DIRECTORY/'path_done.npy', mmap_mode='r+')
    floors = np.zeros(len(retained))
    x = constant_mass_coordinate(base)
    source_grid = _grid(np.r_[x, 0.])
    from scipy.interpolate import PchipInterpolator
    for column, j in enumerate(np.flatnonzero(retained)):
        floors[j] = max(values[0, column], values[-1, column], R0)
        if done[j]:
            continue
        path = replace(base, adiabatic_potential_cm=values[:, column])
        core = ActionEquivalentEckartCore(*(float(raw[key][j]) for key in ['A_cm', 'B_cm', 'C_cm']))
        switched = SwitchedPathContinuation(path, core)
        grid = _grid(np.r_[x, 0., -np.array(switched.windows[0]), switched.windows[1]])
        table[j, 0] = uniform_probabilities(source_grid,
            PchipInterpolator(x, values[:, column])(source_grid), energy,
            np.sqrt(2/kinetic_scale_cm()))
        table[j, 3] = uniform_probabilities(grid, switched.potential(grid), energy,
            np.sqrt(2/kinetic_scale_cm()))
        delta = energy-core.A_cm
        disc = core.B_cm**2+4*core.C_cm*delta
        action = 2*delta/(core.B_cm+np.sqrt(np.maximum(disc, 0.)))
        table[j, 1] = np.where((disc >= 0) & (energy > floors[j]), expit(2*np.pi*action), 0.)
        done[j] = True
        if column % 500 == 0:
            table.flush()
            done.flush()
            print('path spectra', column, '/', len(states), flush=True)
    table.flush()
    done.flush()
    np.savez(DIRECTORY/'worker_request.npz', energies=energy, retained=retained,
             A=raw['A_cm'], B=raw['B_cm'], C=raw['C_cm'], floor=floors)
    with (DIRECTORY/'wagner_original.log').open('w') as log:
        worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--wagner-worker',
            str(DIRECTORY/'worker_request.npz')], stdout=log, stderr=subprocess.STDOUT)
    if worker.returncode or not np.all(np.load(DIRECTORY/'wagner_done.npy')):
        raise RuntimeError('original Wagner construction failed; see wagner_original.log')
    return raw, retained, states, beta, energy, table, floors


def statistics(raw, retained, selected_states, beta, energy, table, floors):
    nf = pickle.loads(REFERENCE.read_bytes())
    model = replace(transition_state_hdc_polynomial_energy(nf, 0.),
                    zero_point_cm=saddle_channel_ground_energy(nf, 0.))
    states = raw['occupation_states']
    lookup = {tuple(n): i for i, n in enumerate(states)}
    excitation = energy-R0
    # Integrate in small blocks to keep memory bounded on the laptop.
    thermal = np.zeros((len(states), 4, len(beta)))
    for t, b in enumerate(beta):
        for j in range(0, len(states), 64):
            thermal[j:j+64, :, t] = simpson(table[j:j+64]*np.exp(-b*excitation), x=excitation, axis=2)
    controls = json.loads((REPORT/'hch4_invalid_core_flux.json').read_text())['frozen_WL']['controls']
    def indicators(rows):
        indices = np.array([lookup[tuple(n)] for n in rows])
        output = np.zeros((len(rows), len(states)))
        output[np.arange(len(rows)), indices] = 1.
        return output
    sampled = sample_integer_windowed_wang_landau(model.fundamentals_cm, model.x_matrix_cm,
        inverse_temperatures=beta, observables={'occupation_measure': indicators}, **controls)
    density = sampled.diagnostics['density_of_states_by_ladder']
    means = sampled.microcanonical_properties['occupation_measure']['mean_by_ladder'].real.copy()
    ground = lookup[(0,)*11]
    means[:, 0] = 0.
    means[:, 0, ground] = 1.
    if np.any((density > 1e-10) & ~np.all(np.isfinite(means), axis=2)):
        raise RuntimeError('unmeasured nonempty WL bin')
    occupation_weights = np.einsum('lb,lbs->ls', density, np.nan_to_num(means))
    finite = np.einsum('ls,smt->lmt', occupation_weights, thermal)
    crp = np.zeros((4, len(energy)))
    for j in range(0, len(states), 64):
        crp += np.einsum('s,sme->me', occupation_weights.mean(axis=0)[j:j+64], table[j:j+64])
    matched = matched_occupation_partition(model, inverse_temperatures=beta, max_total_quanta=5)
    tail = np.zeros_like(crp)
    thermal_tail = np.zeros((4, len(beta)))
    for count, (anchor, gaps) in enumerate(zip(matched['tail_anchor_states'], matched['tail_frequencies_cm'])):
        j = lookup[tuple(anchor)]
        if not retained[j]:
            continue
        frequencies = gaps[np.isfinite(gaps)]
        factor = np.expm1(-np.log(-np.expm1(-beta[:, None]*frequencies)).sum(axis=1))
        thermal_tail += thermal[j]*factor
        extended = np.zeros_like(crp)
        for frequency in frequencies:
            levels = frequency*np.arange(1, int(excitation[-1]/frequency)+1)
            if not len(levels):
                continue
            for m in range(4):
                shifted = convolve_discrete_measure(table[j, m]+extended[m], 10., levels,
                    np.ones(len(levels)), algorithm='positive_direct')
                extended[m] += shifted[:len(energy)]
        tail += extended
        if count % 500 == 0:
            print('infinite occupation cones', count, '/', len(matched['tail_anchor_states']), flush=True)
    crp += tail
    reactant = json.loads((REPORT/'hch4_coupled_primary/reactant_statistical_qualification.json').read_text())
    rotation_energy, rotation_weights = raw['TS_rotation_energies_cm'], raw['TS_rotation_weights']
    log_rot = logsumexp(np.log(rotation_weights)[None, :]-beta[:, None]*rotation_energy, axis=1)
    mu = MASSES[-1]*MASSES[:5].sum()/MASSES.sum()*atomic_mass
    log_volume = 1.5*np.log(h*h/(2*np.pi*mu*k*TEMPERATURES))+np.log(1e6)
    denominator = np.asarray(reactant['complete_rovibrational_log_partition'])
    factor = C_CM_S*np.exp(log_volume+log_rot-denominator-beta*R0)
    replicas = (finite+thermal_tail[None])*factor
    rates = replicas.mean(axis=0)
    exact = (thermal.sum(axis=0)+thermal_tail)*factor
    rotated = []
    micro = []
    for curve in crp:
        combined = convolve_discrete_measure(curve, 10., rotation_energy, rotation_weights,
                                             algorithm='positive_direct')
        axis = np.arange(len(combined))*10.
        micro.append(C_CM_S*np.exp(log_volume-denominator-beta*R0)*
            simpson(combined[:, None]*np.exp(-axis[:, None]*beta), x=axis, axis=0))
        rotated.append(combined)
    micro = np.array(micro)
    se = replicas.std(axis=0, ddof=1)/np.sqrt(len(replicas))
    relative_mc = micro/rates-1
    result = dict(schema='matrix.hch4.four_model_rates.v1', names=NAMES,
        temperatures_K=TEMPERATURES, units='cm3 molecule^-1 s^-1',
        rates=rates, exact_finite_occupation_control=exact,
        WL_relative_difference=rates/exact-1, WL_relative_standard_error=se/rates,
        convolved_microcanonical_rates=micro,
        microcanonical_canonical_relative_difference=relative_mc,
        retained_channels=int(retained.sum()), omitted_nonpositive_slope_channels=int((~retained).sum()),
        additional_channel_omissions=0, selected_weights_renormalized=False,
        infinite_occupation_tail_rate_fraction=thermal_tail*factor/rates,
        frozen_WL_converged=sampled.diagnostics['converged'],
        frozen_WL_measurement_complete=sampled.diagnostics['measurement_complete'],
        frozen_WL_energy_range_truncated=sampled.diagnostics['energy_range_truncated'],
        energy_origin_cm=R0, product_ground_threshold_cm=P0,
        maximum_excitation_cm=float(excitation[-1]), energy_step_cm=10.,
        common_support='Each channel is open above max(R0, its two frozen path endpoints), identically for all four models. Finite path endpoints act as constant leads.',
        SCT='Uniform effective-mass action, sum over forbidden intervals, reflected action above barrier; same ground-state SCT mass for all occupation channels.',
        SCTST='Physical positive-slope quadratic-action branch; zero below its discriminant threshold. No folded-back formal action trace.',
        Wagner='Unmodified 2013 published Fortran; three-Eckart construction and quantum threshold factor; SCTST above local A.',
        Wagner_source_sha256=WAGNER_SHA,
        occupation_tails='Native disjoint infinite last-gap harmonic cones; anchor transmission translated by reservoir excitation; omitted iff anchor omitted.',
        rotation='Explicit positive spectral convolution with native quantum B0 TS rotor; same separable-rotor approximation for all models.',
        reactant='Native nine-mode methane HDCPT2, positive occupation-tail completion and frozen Wang-Landau; quantum B0 rotor, symmetry number 12 once.',
        LAM='No additional independent periodic coordinate in the frozen methane bath; all 11 TS transverse coordinates retained as regularized SAM. No separate LAM-DVR spectrum supplied.',
        rotation_vibration_coupling_included=False,
        new_electronic_evaluations=0, multidimensional_propagation_used=False,
        complete_statistical_sum_for_declared_model=True, absolute_molecular_accuracy_qualified=False,
        literature=dict(source='Beyer et al., JPCL 2016, Table 3; Schiffel et al. 2010 MCTDH on CBE PES',
            doi='10.1021/acs.jpclett.6b02115', temperatures_K=[250., 300.],
            MCTDH_CBE_rates=[3.1e-21, 8.4e-20]))
    (DIRECTORY/'rates.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(DIRECTORY/'cumulative_reaction_probability.npz', excitation_cm=excitation,
        cumulative_probability=crp, infinite_occupation_tail=tail,
        rotated_excitation_cm=np.arange(len(rotated[0]))*10.,
        rovibrational_cumulative_probability=rotated, frozen_WL_occupation_weights=occupation_weights)
    lines = ['T_K,'+','.join(NAMES)+',MCTDH_CBE']
    for t, row in zip(TEMPERATURES, rates.T):
        reference = {250.: 3.1e-21, 300.: 8.4e-20}.get(t)
        lines.append(f'{t:g},'+','.join(f'{v:.10e}' for v in row)+','+
                     (f'{reference:.10e}' if reference else ''))
    (DIRECTORY/'comparison.csv').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    print('maximum WL relative error', np.max(abs(rates/exact-1)),
          'maximum convolution relative error', np.max(abs(relative_mc)), flush=True)
    return result


def run():
    started = time.perf_counter()
    source = spectra()
    result = statistics(*source)
    print('finished seconds', time.perf_counter()-started, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wagner-worker')
    args = parser.parse_args()
    if args.wagner_worker:
        _worker(args.wagner_worker)
    else:
        run()
