"""Refine only the counted resonant S0 window of the saved 3D slice.

Reuse the unchanged native PES projector, mixed kinetic ProductOperator,
counted dense windows or PARDISO/recycled inverse iteration, coherent Gaussian
source and FGR owners. The source remains the saved common-coordinate T1 ground state.
Window completeness does not establish basis or quadrature convergence.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.basis import harmonic_mode
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.vibronic_mkl import MKLSpectralBackend, SymmetricPardisoFactor
from matrix_trinity.vibronic_energy_windows import SpectralWindowCount, acquire_dense_eigenwindow
from matrix_trinity.vibronic_inverse_iteration import refine_inverse_window
from matrix_trinity.gaussian_source_polynomial import GaussianSourceAmplitude
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator
from matrix_trinity.common_mode_vci import CommonVCIStates
from matrix_trinity.common_mode_rates import common_vci_nonradiative_rate
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def oscillator_chart(a, b, linear):
    val, vec = np.linalg.eigh(b); root = (vec*np.sqrt(val))@vec.T
    squared, u = np.linalg.eigh(root@a@root); w = np.sqrt(squared)
    return w, root@u/np.sqrt(w), -np.linalg.solve(a, linear)


def states(basis, energies, vectors, identity):
    zero = np.zeros_like(vectors)
    return CommonVCIStates(basis, energies, (vectors, zero, zero), identity, {})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mkl-library', type=Path)
    p.add_argument('--quadratures', type=int, nargs='+', default=[64, 96])
    p.add_argument('--shell', type=int, default=34)
    p.add_argument('--energy-cutoff-cm', type=float, default=1e6)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--solver', choices=('dense', 'recycled'), default='dense')
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified compute host required')
    if (not 1 <= args.workers <= 32 or not 34 <= args.shell <= 60
            or not 30000 <= args.energy_cutoff_cm <= 1e6
            or any(q not in (64, 80, 96, 128) for q in args.quadratures)):
        raise ValueError('bounded thread, basis and quadrature budgets required')
    if args.solver == 'recycled' and args.mkl_library is None:
        raise ValueError('explicit MKL library required for the recycled backend')
    with threadpool_limits(limits=args.workers):
        run(args)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    old = json.loads((args.checkpoint/'result.json').read_text())
    z = np.load(args.root/'common-native-cuts.npz')
    modes = np.array(old['modes_1based'])-1
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1'))/2
    base = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
    directions = z['displacement_angstrom'][modes]; omega = z['frequencies_cm'][modes]
    b = z['S0_kp_cm'][np.ix_(modes, modes)]
    a = z['S0_kq_cm'][np.ix_(modes, modes)]
    linear = (z['S0_kq_cm']@midpoint+z['S0_linear_cm'])[modes]
    charts = {'common': (omega, np.eye(3), np.zeros(3)), 'standard': oscillator_chart(a, b, linear)}
    source = np.load(args.checkpoint/'T1-common-n34.npz')
    source_basis = source['basis']; source_wave = source['vectors'][:, 0]; source_energy = source['energies'][:1]
    sigma = old['gaussian_sigma_cm']; gap = old['gap_final_minus_initial_cm']
    target = float(source_energy[0]-gap); lower = target-10*sigma; upper = target+10*sigma
    field_path = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/S0/native-field.json')
    if hashlib.sha256(field_path.read_bytes()).hexdigest() != old['field_hashes']['S0']:
        raise ValueError('frozen field hash changed')
    plan = CompiledNativeEnergyPlan(load_native_pic_field(field_path))
    report = dict(host=socket.getfqdn(), scope=old['scope'], field_hashes=old['field_hashes'],
        source='fixed saved common T1 shell34 q128', window_cm=[lower, upper],
        full_molecular_FGR_completed=False, basis_convergence_certified=False,
        quadrature_convergence_certified=False, new_electronic_points=0, runs=[])
    for rep in ('common', 'standard'):
        with np.load(args.checkpoint/f'S0-{rep}-n34.npz') as data:
            old_basis = data['basis']; old_e = data['energies']; old_u = data['vectors']
        w, c, d = charts[rep]
        for quadrature in args.quadratures:
            key = f'{rep}-n{args.shell}-q{quadrature}'
            if args.energy_cutoff_cm != 1e6: key += f'-e{args.energy_cutoff_cm:g}'
            directory = args.output/key; directory.mkdir(exist_ok=True)
            if (directory/'result.json').exists():
                report['runs'].append(json.loads((directory/'result.json').read_text())); continue
            started = perf_counter()
            identity = hashlib.sha256((key+old['common_chart_identity']+old['field_hashes']['S0']).encode()).hexdigest()
            window_path = directory/'window.npz'
            if window_path.exists():
                with np.load(window_path) as data:
                    basis, e, u = data['basis'], data['energies'], data['vectors']
                    diagnostics = json.loads(str(data['diagnostics_json']))
            elif args.shell == 34 and quadrature == 64 and args.energy_cutoff_cm == 1e6:
                take = (old_e > lower)&(old_e < upper)
                basis, e, u = old_basis, old_e[take], old_u[:, take]
                diagnostics = dict(solver='subset of saved complete spectrum', independently_counted_levels=int(take.sum()))
            else:
                matrix_path = directory/'matrix.npy'
                if not matrix_path.exists():
                    def potential(q):
                        xyz = base+np.einsum('pm,mac->pac', d+q@c.T, directions)
                        return (plan.energies(xyz, workers=8)-float(z['S0_reference_energy_hartree']))*CM_PER_HARTREE
                    h = build_native_modal_hamiltonian(w, potential, potential_identifier=identity,
                        maximum_total_quanta=args.shell, maximum_harmonic_energy_cm=args.energy_cutoff_cm,
                        quadrature_points=quadrature, maximum_states=12500, maximum_grid_points=2200000,
                        maximum_workspace_bytes=32*1024**3, batch_size=512, projection_method='tensor')
                    basis = h.basis; matrix = h.matrix_cm.toarray()
                    if rep == 'common':
                        local = tuple(harmonic_mode(float(x), label=str(i), active_size=args.shell+1, virtual_size=args.shell+1) for i, x in enumerate(w))
                        terms = [ProductTerm(.5*(b[i, i]-w[i]), ((i, 'p_p'),)) for i in range(3)]
                        terms += [ProductTerm(b[i, j], ((i, 'p'), (j, 'p'))) for i in range(3) for j in range(i+1, 3)]
                        correction = ProductOperator(local, tuple(terms)).sparse_matrix(tuple(map(tuple, basis)))
                        if np.max(abs(correction.data.imag), initial=0) > 1e-10: raise ArithmeticError('complex molecular kinetic action')
                        matrix += correction.real.toarray()
                    np.save(directory/'basis.npy', basis); np.save(matrix_path, matrix)
                    del h, matrix
                basis = np.load(directory/'basis.npy'); matrix = np.load(matrix_path, mmap_mode='r')
                print(json.dumps(dict(stage='matrix ready', key=key, solver=args.solver)), flush=True)
                if args.solver == 'dense':
                    result = acquire_dense_eigenwindow(matrix, lower, upper, hamiltonian_sha256=identity,
                        workers=args.workers, maximum_workspace_bytes=64*1024**3)
                else:
                    backend = MKLSpectralBackend(args.mkl_library, workers=args.workers)
                    with SymmetricPardisoFactor(backend, csr_matrix(matrix), lower) as factor:
                        nlow = factor.negative_count; factor.refactor(upper); nhigh = factor.negative_count
                        count = SpectralWindowCount(identity, lower, upper, nlow, nhigh, 'unperturbed PARDISO inertia')
                        factor.refactor(.5*(lower+upper)); factor.hamiltonian_sha256 = identity
                        take = np.flatnonzero(abs(old_e-target) < 2*(upper-target))
                        if len(take) < count.count+8: raise ArithmeticError('insufficient saved guard vectors')
                        start = np.zeros((len(basis), len(take)))
                        lookup = {tuple(row): k for k, row in enumerate(basis)}
                        indices = [lookup[tuple(row)] for row in old_basis]
                        start[indices] = old_u[:, take]
                        result = refine_inverse_window(matrix, start, count=count, shifted_inverse=factor,
                            hamiltonian_sha256=identity, workers=args.workers, maximum_iterations=40,
                            maximum_seconds=180, maximum_workspace_bytes=64*1024**3,
                            progress=lambda row: print(json.dumps(dict(stage='inverse', key=key, **row)), flush=True))
                e, u, diagnostics = result.energies_cm, result.eigenvectors, result.diagnostics
                diagnostics = dict(diagnostics, below_lower=result.count.below_lower, below_upper=result.count.below_upper)
                del matrix
            if not window_path.exists():
                np.savez_compressed(window_path, basis=basis, energies=e, vectors=u, diagnostics_json=json.dumps(diagnostics))
            if rep == 'common':
                lookup = {tuple(row): k for k, row in enumerate(basis)}
                wave = np.zeros(len(basis))
                # Exact orthogonal projection onto the acceptor product basis,
                # not coefficient thresholding or source renormalization.
                for row, coefficient in zip(source_basis, source_wave):
                    index = lookup.get(tuple(row))
                    if index is not None: wave[index] = coefficient
            else:
                transform = np.linalg.solve(c, np.eye(3)); shift = np.linalg.solve(c, -d)
                j = transform*np.sqrt(omega)[None, :]/np.sqrt(w)[:, None]
                model = HarmonicVibronicModel(omega, w, j, shift, gap, np.zeros(3), np.zeros((3, 3)))
                gen = harmonic_gaussian_generator(model)
                helper = GaussianSourceAmplitude(source_basis, source_wave, basis,
                    maximum_integrals=40000000, maximum_workspace_bytes=16*1024**3)
                wave = helper.evaluate(gen['matrix'], gen['linear'], np.exp(gen['log_ground']))
            initial = states(basis, source_energy, wave[:, None], identity)
            final = states(basis, e, u, identity)
            rate = common_vci_nonradiative_rate(initial, final, electronic_gap_cm=gap,
                coupling_hartree=[old['SOC_cm']/CM_PER_HARTREE], gaussian_sigma_cm=sigma)
            norm = float(np.vdot(wave, wave).real)
            bound = float(GOLDEN_RULE_FACTOR*(old['SOC_cm']/CM_PER_HARTREE)**2*norm*voigt_profile(10*sigma, sigma, 0.))
            row = dict(representation=rep, shell=args.shell, quadrature=quadrature,
                maximum_harmonic_excitation_cm=args.energy_cutoff_cm, product_states=len(basis),
                window_levels=len(e), rate_s_1=rate['rate_s_1'], omitted_finite_window_rate_bound_s_1=bound,
                source_projection_norm=norm, seconds=perf_counter()-started, solver=diagnostics)
            np.savez_compressed(directory/'lines.npz', energies_cm=e, source_wave=wave, basis=basis,
                strengths=rate['lines']['population_weighted_strengths'], wavenumbers_cm=rate['lines']['wavenumbers_cm'])
            (directory/'result.json').write_text(json.dumps(row, indent=2)+'\n')
            report['runs'].append(row)
            (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(dict(stage='rate', **row)), flush=True)


if __name__ == '__main__':
    main()
