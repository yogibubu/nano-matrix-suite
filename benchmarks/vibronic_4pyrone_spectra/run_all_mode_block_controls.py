"""All-27-mode baseline for the frozen common-coordinate molecular FGR.

The existing coupled core and independent native/harmonic blocks are combined
by the resident positive convolution owner. Interblock couplings remain an
explicit, unqualified approximation: this baseline is not the final rate.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_gf.tabulated_vscf import _unit_sine_kinetic
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_common_basis import CommonCoordinateBlock, factorized_common_coordinate_rate
from matrix_trinity.vibronic_energy_windows import acquire_dense_eigenwindow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--points', type=int, default=127)
    p.add_argument('--width', type=float, default=16.)
    p.add_argument('--bin-widths', type=float, nargs='+', default=[.04, .02])
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if args.points not in (127, 191, 255) or args.width not in (16., 20., 24.):
        raise ValueError('declared DVR grid and domain controls required')
    if any(not .005 <= delta <= .1 for delta in args.bin_widths):
        raise ValueError('bounded positive-convolution grids required')
    with threadpool_limits(limits=16): run(args)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.root/'preparation.json').read_text())
    ref = json.loads((args.root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    z = np.load(args.root/'common-native-cuts.npz')
    core = np.array(ref['modes_1based'])-1
    bath = np.setdiff1d(np.arange(27), core)
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1'))/2
    xyz0 = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
    frequency = z['frequencies_cm']
    axis = np.linspace(-args.width/2, args.width/2, args.points+2)[1:-1]
    reference_id = ref['common_chart_identity']
    directory = args.output/f'n{args.points}-L{args.width:g}'; directory.mkdir(exist_ok=True)
    states = {}; report = dict(host=socket.getfqdn(), field_hashes=meta['field_hashes'],
        mode_count=27, core_modes_1based=(core+1).tolist(), bath_modes_1based=(bath+1).tolist(),
        points=args.points, width=args.width, reference_id=reference_id,
        all_27_modes_present=True, interblock_couplings_included=False,
        full_native_molecular_rate_converged=False, new_electronic_points=0, runs=[])
    for state in ('S0', 'T1'):
        cache = directory/f'{state}-ladders.npz'
        if cache.exists():
            with np.load(cache) as data: saved = {key: data[key] for key in data.files}
        else:
            started = perf_counter()
            field_path = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models')/state/'native-field.json'
            if hashlib.sha256(field_path.read_bytes()).hexdigest() != meta['field_hashes'][state]:
                raise ValueError('frozen native field hash mismatch')
            plan = CompiledNativeEnergyPlan(load_native_pic_field(field_path))
            origin = float(plan.energies(xyz0[None], workers=8)[0])
            q = np.zeros((len(bath)*len(axis), 27))
            for i, mode in enumerate(bath): q[i*len(axis):(i+1)*len(axis), mode] = axis
            geometry = xyz0+np.einsum('pm,mac->pac', q, z['displacement_angstrom'])
            potential = (plan.energies(geometry, workers=8)-origin).reshape(len(bath), -1)*CM_PER_HARTREE
            linear = z[state+'_kq_cm']@midpoint+z[state+'_linear_cm']
            harmonic = linear[bath, None]*axis+.5*np.diag(z[state+'_kq_cm'])[bath, None]*axis**2
            saved = dict(axis=axis, bath=bath, origin=origin, potential=potential)
            for tier, values in (('native', potential), ('harmonic', harmonic)):
                energies = []; vectors = []; boundary = []
                for mode, v in zip(bath, values):
                    t = .5*z[state+'_kp_cm'][mode, mode]*_unit_sine_kinetic(len(axis))/args.width**2
                    e, u = eigh(t+np.diag(v), check_finite=False)
                    energies.append(e); vectors.append(u)
                    boundary.append(np.sum(abs(u[:3, :])**2+abs(u[-3:, :])**2, axis=0))
                saved[tier+'_energies'] = np.array(energies)
                saved[tier+'_vectors'] = np.array(vectors)
                saved[tier+'_boundary'] = np.array(boundary)
            np.savez_compressed(cache, **saved)
            print(json.dumps(dict(stage='all 24 bath ladders', state=state, points=len(axis),
                width=args.width, seconds=perf_counter()-started)), flush=True)
        for tier in ('native', 'harmonic'):
            for i, mode in enumerate(bath):
                states[state, tier, int(mode)] = FiniteVibrationalStates(np.arange(len(axis))[:, None],
                    saved[tier+'_energies'][i], saved[tier+'_vectors'][i], frequency[mode:mode+1],
                    dict(primitive_basis='shared sine DVR', interval_width=args.width,
                         points=len(axis), mode_index=int(mode), tier=tier))
    report['bath_ground_energies_cm'] = {
        state: {tier: float(sum(states[state, tier, int(mode)].energies_cm[0] for mode in bath))
                for tier in ('harmonic', 'native')} for state in ('S0', 'T1')}
    if args.prepare_only:
        report['prepared_ladders'] = True
        (directory/'preparation.json').write_text(json.dumps(report, indent=2)+'\n'); return
    source = np.load(args.root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/T1-common-n34.npz')
    initial_core = FiniteVibrationalStates(source['basis'], source['energies'], source['vectors'], frequency[core], {})
    # A block's full native core potential already includes the sole shared
    # origin; every independent cut above subtracts that origin exactly once.
    target = float(source['energies'][0]-ref['gap_final_minus_initial_cm'])
    target += sum(max(states['T1', tier, int(mode)].energies_cm[0]-states['S0', tier, int(mode)].energies_cm[0]
                      for tier in ('native', 'harmonic')) for mode in bath)
    ceiling = target+12*ref['gaussian_sigma_cm']
    core_cache = args.output/'core-n40-q96-complete-low.npz'
    if core_cache.exists():
        with np.load(core_cache) as data:
            if float(data['ceiling']) < target+10*ref['gaussian_sigma_cm']:
                raise ValueError('saved accepting core window is too short; extend explicitly')
            final_core = FiniteVibrationalStates(data['basis'], data['energies'], data['vectors'], frequency[core], {})
    else:
        path = args.root/'resonant-acceptor-dense/common-n40-q96'
        matrix = np.load(path/'matrix.npy', mmap_mode='r')
        result = acquire_dense_eigenwindow(matrix, -1e6, ceiling,
            hamiltonian_sha256=hashlib.sha256((reference_id+'core-n40-q96').encode()).hexdigest(),
            workers=16, maximum_workspace_bytes=64*1024**3)
        if result.count.below_lower != 0: raise ArithmeticError('complete-low core interval is incomplete')
        basis = np.load(path/'basis.npy')
        np.savez_compressed(core_cache, basis=basis, energies=result.energies_cm, vectors=result.eigenvectors,
            ceiling=ceiling, diagnostics_json=json.dumps(result.diagnostics))
        final_core = FiniteVibrationalStates(basis, result.energies_cm, result.eigenvectors, frequency[core], result.diagnostics)
        print(json.dumps(dict(stage='accepting core complete-low window', levels=len(result.energies_cm),
            ceiling_cm=ceiling, solver=result.diagnostics)), flush=True)
    report['accepting_core_ceiling_cm'] = ceiling
    for tier in ('harmonic', 'native'):
        blocks = [CommonCoordinateBlock(tuple(map(int, core)), initial_core, final_core, reference_id, 'coupled')]
        blocks += [CommonCoordinateBlock((int(mode),), states['T1', tier, int(mode)], states['S0', tier, int(mode)],
                    reference_id, 'harmonic' if tier == 'harmonic' else 'diagonal') for mode in bath]
        for delta in args.bin_widths:
            destination = directory/f'{tier}-delta{delta:g}.json'
            if destination.exists():
                report['runs'].append(json.loads(destination.read_text())); continue
            started = perf_counter()
            result = factorized_common_coordinate_rate(blocks, initial_levels=np.zeros(len(blocks), int),
                electronic_gap_cm=ref['gap_final_minus_initial_cm'],
                coupling_hartree=[ref['SOC_cm']/CM_PER_HARTREE], gaussian_sigma_cm=ref['gaussian_sigma_cm'],
                bin_width_cm=delta, tail_tolerance_s_1=.01, maximum_workspace_bytes=2*1024**3)
            result.update(tier=tier, seconds=perf_counter()-started,
                full_native_molecular_rate_converged=False)
            destination.write_text(json.dumps(result, indent=2)+'\n'); report['runs'].append(result)
            (directory/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(dict(stage='all27 block baseline', **result)), flush=True)


if __name__ == '__main__': main()
