"""Restore invalid local methane branches with their acquired SCT paths.

No sign repair, new force-field/PES observation, resampling, or propagation.
Production archives are read-only. Both the computed increment and a unit-
transmission upper bound refer to the declared finite-path/occupation model.
"""
from pathlib import Path
import hashlib
import json
import pickle
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT/'packages').glob('*/src'))]


def run():
    # Check before importing numerical owners or reading a heavy checkpoint.
    if socket.getfqdn() != 'oracle.sns.it':
        import subprocess
        identity = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
        if identity != 'Mac Studio di Vincenzo':
            raise RuntimeError('Verified Mac Studio or Oracle required')
    import numpy as np
    from scipy.integrate import simpson
    from scipy.interpolate import PchipInterpolator
    from dataclasses import replace
    from qualify_hch4_switch import prepare_channels
    from compute_hch4_comparison import uniform_probabilities, _grid, R0
    from audit_hch4_sctst_core import REFERENCE
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from matrix_kinetics.channel_matching import plan_channel_matching
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from matrix_trinity.statistical_partition import matched_occupation_partition

    started = time.monotonic()
    report = ROOT/'docs/reports/clary_applications_20261024'
    output = ROOT/'docs/reports/kinetic_tail_closure_20261101/methane'
    output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((report/'hch4_four_model_comparison/rates.json').read_text())
    T = np.asarray(baseline['temperatures_K']); beta = 1.438776877/T
    raw, _, states, _, path, values = prepare_channels(T, include_nonpositive_slope=True)
    bad = raw['B_cm'] <= 0
    if int(bad.sum()) != 364 or len(states) != 4368:
        raise ValueError('Frozen methane occupation domain changed')
    nf = pickle.loads(REFERENCE.read_bytes())
    policy = plan_channel_matching(states, raw['A_cm'], raw['B_cm'], raw['C_cm'],
        reference_slope_cm=abs(nf.field.signed_frequencies_cm[nf.field.reaction_mode]),
        path_available=np.all(np.isfinite(values), axis=0))
    if np.any(policy['unresolved_mask']) or np.any(policy['routes'][bad] != 'sct_path_only'):
        raise ValueError('All failed local channels require a supplied finite SCT path')
    model = replace(transition_state_hdc_polynomial_energy(nf, 0.),
        zero_point_cm=saddle_channel_ground_energy(nf, 0.))
    matched = matched_occupation_partition(model, inverse_temperatures=beta, max_total_quanta=5)
    lookup = {tuple(n): i for i, n in enumerate(states)}
    tail_factors = np.zeros((len(states), len(T)))
    for anchor, gaps in zip(matched['tail_anchor_states'], matched['tail_frequencies_cm']):
        f = gaps[np.isfinite(gaps)]
        tail_factors[lookup[tuple(anchor)]] = np.expm1(-np.log(-np.expm1(-beta[:, None]*f)).sum(axis=1))
    old = np.load(report/'hch4_TS_ablation_20261026/frozen_thermal_kernels.npz')['thermal']
    original = np.asarray(baseline['rates'])
    old_tail = original*np.asarray(baseline['infinite_occupation_tail_rate_fraction'])
    factor = (np.asarray(baseline['exact_finite_occupation_control'])[3]-old_tail[3])/old[:, 3].sum(axis=0)
    weights = np.load(report/'hch4_four_model_comparison/cumulative_reaction_probability.npz')['frozen_WL_occupation_weights']
    reproduced = (np.einsum('ls,st->lt', weights, old[:, 3]).mean(axis=0)*factor+old_tail[3])
    reproduction = reproduced/original[3]-1
    if np.max(abs(reproduction)) > 1e-9:
        raise ValueError('Molecular prefactor or frozen WL measure differs from production')
    x = constant_mass_coordinate(path); scale = np.sqrt(2/kinetic_scale_cm())
    source_hash = hashlib.sha256(values[:, bad].tobytes()+states[bad].tobytes()+path.effective_mass_ratio.tobytes()
        +T.tobytes()+np.asarray([R0]).tobytes()+Path(__file__).read_bytes()).hexdigest()
    controls = []
    for de, subdivisions in ((10., 4), (5., 4), (10., 8)):
        cache = output/f'channels_{source_hash[:12]}_de{de:g}_s{subdivisions}.npz'
        if cache.exists():
            saved = np.load(cache)
            if str(saved['fingerprint']) != source_hash:
                raise ValueError('Checkpoint differs from source data/code')
            thermal = saved['thermal']
        else:
            energy = R0+np.arange(0., 50000.+de/2, de)
            thermal = np.zeros((int(bad.sum()), len(T)))
            grid = _grid(np.r_[x, 0.], subdivisions)
            for r, j in enumerate(np.flatnonzero(bad)):
                v = values[:, j]
                probability = uniform_probabilities(grid, PchipInterpolator(x, v)(grid), energy, scale)
                probability[energy <= max(v[0], v[-1], R0)] = 0.
                thermal[r] = [simpson(probability*np.exp(-b*(energy-R0)), x=energy-R0) for b in beta]
            np.savez_compressed(cache, thermal=thermal, fingerprint=source_hash)
        finite = np.einsum('ls,st->lt', weights[:, bad], thermal)
        tail = (thermal*tail_factors[bad]).sum(axis=0)
        replicas = (finite+tail[None])*factor
        controls.append(dict(energy_step_cm=de, subdivisions=subdivisions,
            increment=replicas.mean(axis=0), replica_increment=replicas,
            tail_increment=tail*factor))
        print('COMPLETED', de, subdivisions, controls[-1]['increment'].tolist(), flush=True)
    increment = controls[0]['increment']
    floor = np.maximum(np.maximum(values[0, bad], values[-1, bad]), R0)
    unit = np.exp(-beta[None, :]*(floor[:, None]-R0))/beta
    upper = (np.einsum('ls,st->lt', weights[:, bad], unit).mean(axis=0)
             +(unit*tail_factors[bad]).sum(axis=0))*factor
    if np.any(increment > upper*(1+1e-9)):
        raise ValueError('Computed restored-channel flux exceeds unit-transmission bound')
    result = dict(schema='matrix.hch4.path_channel_closure.v1', host=socket.getfqdn(),
        temperatures_K=T, units='cm3 molecule^-1 s^-1', states=len(states), restored_states=int(bad.sum()),
        baseline_hybrid=original[3], completed_hybrid=original[3]+increment,
        baseline_SCT=original[0], completed_SCT=original[0]+increment,
        restored_flux=increment, restored_fraction=increment/(original[3]+increment),
        unit_transmission_bound=upper, bound_relative_to_completed_rate=upper/(original[3]+increment),
        numerical_controls=[dict(energy_step_cm=c['energy_step_cm'],subdivisions=c['subdivisions'],
            relative_increment_change=c['increment']/increment-1,
            relative_complete_rate_change=(c['increment']-increment)/(original[3]+increment)) for c in controls[1:]],
        baseline_reproduction_relative_error=reproduction,
        additional_state_omissions=0, weights_renormalized=False, negative_slopes_changed=False,
        complete_finite_path_occupation_model=True, physical_exactness_claimed=False,
        source_path='Acquired regularized HDC path; same ground SCT mass; constant endpoint leads.',
        selection='Original 4004 hybrid channels unchanged; 364 nonpositive-slope branches use SCT only.',
        occupation_tail='Same disjoint positive-gap cones, with their restored anchor transmissions.',
        new_PES_points=0, new_electronic_points=0, new_IRC_points=0, multidimensional_propagation=False,
        source_fingerprint=source_hash, elapsed_seconds=time.monotonic()-started)
    def serial(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        raise TypeError(type(v).__name__)
    (output/'results.json').write_text(json.dumps(result, default=serial, indent=2, allow_nan=False)+'\n')
    print('DONE', result['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    run()
