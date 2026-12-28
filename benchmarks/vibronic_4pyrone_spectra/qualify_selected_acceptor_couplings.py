"""Full-native coupling in an explicitly finite resonant accepting basis.

The fixed block source isolates the accepting-operator change. No coupled
source, dark-state completeness, or molecular convergence claim is made.
"""
import argparse
import hashlib
import json
import re
import socket
from pathlib import Path
from time import perf_counter
from tempfile import NamedTemporaryFile
import numpy as np
from scipy.fft import dst
from scipy.linalg import eigh
from scipy.sparse import diags
from scipy.special import roots_hermite
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.basis import harmonic_mode
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_pdvci.block_quadrature import BlockProductQuadrature
from matrix_pdvci.tabulated_pairs import project_modal_pair_products
from matrix_pdvci.residual_control import CubicResidualControl
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_common_basis import CommonCoordinateBlock
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def prepare(root, output, candidates, core_points, identity):
    ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    z = np.load(root/'common-native-cuts.npz'); core = np.array(ref['modes_1based'])-1
    bath = np.setdiff1d(np.arange(27), core)
    catalog = []; rows = np.empty_like(candidates)
    for i in range(25):
        ids, rows[:, i] = np.unique(candidates[:, i], return_inverse=True); catalog.append(ids)
    packets = np.load(root/'all27-molecular-convergence/core-n40-q96-complete-low.npz')
    source = np.load(root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/T1-common-n34.npz')
    modes = tuple(harmonic_mode(float(z['frequencies_cm'][i]), label=str(i), active_size=1,
                               virtual_size=int(packets['basis'][:, j].max())+1) for j, i in enumerate(core))
    u = packets['vectors'][:, catalog[-1]]
    core_p = [u.T@(ProductOperator(modes, (ProductTerm(1., ((i, 'p'),)),)).sparse_matrix(
                       tuple(map(tuple, packets['basis'])))@u) for i in range(3)]
    axis, weight = roots_hermite(core_points); degree = int(packets['basis'].max())
    table = np.empty((degree+1, len(axis))); table[0] = np.pi**(-.25)
    table[1] = np.sqrt(2)*axis*table[0]
    for k in range(2, len(table)):
        table[k] = np.sqrt(2/k)*axis*table[k-1]-np.sqrt((k-1)/k)*table[k-2]
    table *= np.sqrt(weight)
    operator = NativeTensorQuadratureOperator(packets['basis'], (table,)*3, np.zeros(core_points**3),
        reference=diags(np.zeros(len(packets['basis']))), maximum_workspace_bytes=32*1024**3)
    core_functions = operator.evaluate_grid(u)
    frequency = z['frequencies_cm'][core]
    block = CommonCoordinateBlock(tuple(map(int, core)),
        FiniteVibrationalStates(source['basis'], source['energies'], source['vectors'], frequency, {}),
        FiniteVibrationalStates(packets['basis'], packets['energies'][catalog[-1]], u, frequency, {}),
        ref['common_chart_identity'], 'coupled')
    amplitudes = [block.overlaps(np.array([0]), np.arange(len(catalog[-1])))[:, 0]]
    energy = packets['energies'][candidates[:, -1]].copy(); initial = float(source['energies'][0])
    ladder_root = root/'all27-molecular-convergence/n255-L20'
    final = np.load(ladder_root/'S0-ladders.npz'); initial_ladder = np.load(ladder_root/'T1-ladders.npz')
    size = len(final['axis']); width = 20.
    rule = sine_product_quadrature([[-width/2, width/2]], [size], [2*size+4])
    p_sine = rule['values'].T@rule['momenta'][:, 0]
    p_nodes = dst(dst(p_sine, type=1, norm='ortho', axis=0), type=1, norm='ortho', axis=1)
    functions = []; momenta = []
    for i, ids in enumerate(catalog[:-1]):
        f = final['native_vectors'][i][:, ids]; functions.append(f)
        momenta.append(f.T@p_nodes@f)
        amplitudes.insert(i, f.T@initial_ladder['native_vectors'][i][:, 0])
        energy += final['native_energies'][i, candidates[:, i]]
        initial += float(initial_ladder['native_energies'][i, 0])
    functions.append(core_functions)
    dimension = max(len(x) for x in catalog); factors = np.zeros((25, dimension, dimension), complex)
    for i, p in enumerate(momenta): factors[i, :len(p), :len(p)] = p
    coupling = np.zeros((25, 25)); coupling[:24, :24] = z['S0_kp_cm'][np.ix_(bath, bath)]
    np.fill_diagonal(coupling, 0.)
    mixed = np.array(project_modal_pair_products(factors, coupling, rows,
        maximum_workspace_bytes=4*1024**3), complex)
    for a, mode in enumerate(core):
        factors[-1, :len(core_p[a]), :len(core_p[a])] = core_p[a]
        coupling[:] = 0.; coupling[-1, :24] = z['S0_kp_cm'][mode, bath]; coupling[:24, -1] = coupling[-1, :24]
        mixed += project_modal_pair_products(factors, coupling, rows,maximum_workspace_bytes=4*1024**3)
    if np.max(abs(mixed.imag)) > 1e-7: raise ArithmeticError('real mixed kinetic projection acquired an imaginary part')
    doorway = np.prod(np.column_stack([a[rows[:, i]] for i, a in enumerate(amplitudes)]), axis=1)
    # These are the exact original block source overlaps, not normalized after
    # accepting-state selection. Their tiny physical norm must be preserved.
    data = dict(rows=rows, original_configurations=candidates, diagonal=energy, mixed=mixed.real,
                doorway=doorway.real, initial_energy=initial, core_axis=axis,
                bath_axis=final['axis'], bath_potential=final['potential'], identity=identity)
    data.update({f'functions_{i}': f for i, f in enumerate(functions)})
    np.savez_compressed(output/'prepared.npz', **data)
    return data


def run(args):
    root = args.root; ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    z = np.load(root/'common-native-cuts.npz'); core = np.array(ref['modes_1based'])-1
    bath = np.setdiff1d(np.arange(27), core)
    meta = json.loads((root/'preparation.json').read_text())
    field_path = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/S0/native-field.json')
    if hashlib.sha256(field_path.read_bytes()).hexdigest() != meta['field_hashes']['S0']: raise ValueError('frozen S0 field changed')
    plan = CompiledNativeEnergyPlan(load_native_pic_field(field_path))
    control = None; control_hash = None
    if args.cubic_control:
        control_hash = hashlib.sha256(args.cubic_control.read_bytes()).hexdigest()
        with np.load(args.cubic_control) as p: control = CubicResidualControl(**{key:p[key] for key in p.files})
        validation = json.loads(args.cubic_control.with_name('validation.json').read_text())
        if validation['field_hashes'] != meta['field_hashes'] or validation['pilot_seed'] in args.seeds:
            raise ValueError('independent control pilot with identical frozen fields required')
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1'))/2
    xyz0 = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
    factor = GOLDEN_RULE_FACTOR*(ref['SOC_cm']/CM_PER_HARTREE)**2; sigma = ref['gaussian_sigma_cm']
    candidate_path = args.candidates or root/'selected-common-acceptors/candidates-p14-d0.04.npz'
    with np.load(candidate_path) as p:
        all_candidates = p['configurations']; all_contributions = p['exact_window_density_contributions']
    if any(count>len(all_candidates) for count in args.sizes): raise ValueError('requested size exceeds saved candidate list')
    cache_identity = hashlib.sha256(meta['field_hashes']['S0'].encode()+xyz0.tobytes()
        +z['displacement_angstrom'][core].tobytes()+str(args.core_points).encode()).hexdigest()
    cache_path = root/f'selected-coupled-acceptors/core-potential-q{args.core_points}.npz'
    core_values = np.full(args.core_points**3, np.nan)
    if cache_path.exists():
        with np.load(cache_path) as p:
            if str(p['identity']) != cache_identity or p['values'].shape != core_values.shape:
                raise ValueError('frozen core potential cache identity changed')
            core_values[:] = p['values']
    for count in args.sizes:
        tag = ('-tensor' if args.tensor_core_sampling else '')+('-stratified' if args.stratified else '')+('-focused' if args.mixture_weights else '')+('-cubic' if control is not None else '')
        label = '-'+args.space_label if args.space_label else ''
        output = root/f'selected-coupled-acceptors/k{count}-q{args.core_points}{label}{tag}'; output.mkdir(parents=True, exist_ok=True)
        candidate_rows = all_candidates[:count]
        identity = hashlib.sha256(json.dumps(meta['field_hashes'], sort_keys=True).encode()
            +ref['common_chart_identity'].encode()+candidate_rows.tobytes()+str(args.core_points).encode()).hexdigest()
        reference_count = args.reference_products or count
        if reference_count>count:raise ValueError('reference mixture must be a nested prefix of the target basis')
        sample_identity = hashlib.sha256(json.dumps(meta['field_hashes'],sort_keys=True).encode()
            +ref['common_chart_identity'].encode()+candidate_rows[:reference_count].tobytes()
            +str(args.core_points).encode()).hexdigest()
        prepared_path = output/'prepared.npz'
        previous_preparation = root/f'selected-coupled-acceptors/k{count}-q{args.core_points}{label}/prepared.npz'
        if args.mixture_weights:
            previous_preparation=root/f'selected-coupled-acceptors/k{count}-q{args.core_points}{label}-cubic/prepared.npz'
        if not prepared_path.exists() and (args.tensor_core_sampling or args.stratified or control is not None or args.mixture_weights) and previous_preparation.exists():
            prepared_path = previous_preparation
            if args.stratified or control is not None or args.mixture_weights: (output/'prepared.npz').symlink_to(previous_preparation)
        if prepared_path.exists():
            with np.load(prepared_path) as p: data = {k: p[k] for k in p.files}
            if str(data['identity']) != identity: raise ValueError('selected preparation identity changed')
        else: data = prepare(root, output, candidate_rows, args.core_points, identity)
        weights=None;proposal_hash=None
        if args.mixture_weights:
            with np.load(args.mixture_weights) as p:
                if (str(p['preparation_identity'])!=sample_identity or not np.array_equal(p['original_configurations'],candidate_rows[:reference_count])
                        or json.loads(str(p['field_hashes']))!=meta['field_hashes']):
                    raise ValueError('frozen proposal field or physical basis differs')
                weights=p['weights']
            proposal_hash=hashlib.sha256(weights.tobytes()).hexdigest()
            sample_identity=hashlib.sha256((sample_identity+proposal_hash).encode()).hexdigest()
        shapes = [(len(data['bath_axis']),)]*24+[(args.core_points,)*3] if args.tensor_core_sampling else None
        quadrature = BlockProductQuadrature([data[f'functions_{i}'] for i in range(25)], data['rows'], grid_shapes=shapes,
            reference_configurations=data['rows'][:reference_count],mixture_weights=weights)
        control_matrix = np.zeros((count,count))
        if control is not None:
            order = np.r_[bath,core]
            reordered = CubicResidualControl(control.center[order],control.scale[order],control.constant,
                control.linear[order],control.quadratic[np.ix_(order,order)],control.cubic[np.ix_(order,order,order)])
            axes = [data['bath_axis'][:,None]]*24
            axes.append(data['core_axis'][np.array(np.unravel_index(np.arange(args.core_points**3),(args.core_points,)*3)).T])
            control_matrix = reordered.project_blocks([data[f'functions_{i}'] for i in range(25)],axes,
                data['rows'],maximum_workspace_bytes=4*1024**3)
        target = float(data['initial_energy']-ref['gap_final_minus_initial_cm'])
        def rate(e, coefficients):
            return factor*float(np.sum(abs(coefficients)**2*np.exp(-.5*((e-target)/sigma)**2)/(sigma*np.sqrt(2*np.pi))))
        baseline_rate = rate(data['diagonal'], data['doorway'])
        expected = factor*float(np.sum(all_contributions[:count]))
        if not np.isclose(baseline_rate, expected, rtol=1e-9, atol=1e-6): raise ArithmeticError('fixed-source block reconstruction failed')
        for power in args.powers:
            for seed in args.seeds:
                destination = output/f'p{power}-s{seed}.json'
                if destination.exists():
                    saved=json.loads(destination.read_text())
                    if (saved.get('control_hash') != control_hash or saved.get('reference_products',count)!=reference_count
                            or saved.get('proposal_hash')!=proposal_hash):
                        raise ValueError('saved accepting control differs')
                    continue
                started = perf_counter(); sample = output/f'p{power}-s{seed}-residual.npz'
                if args.reuse_samples and not sample.exists():
                    choices=[folder/f'p{p}-s{seed}-residual.npz' for p in range(power,22) for folder in args.reuse_samples]
                    sample=next((path for path in choices if path.exists()),None)
                    if sample is None:raise FileNotFoundError('required frozen residual checkpoint not yet available')
                if sample.exists():
                    with np.load(sample) as p:
                        if str(p['identity']) != sample_identity: raise ValueError('reference residual identity changed')
                        ids, residual = p['indices'], p['residual']
                    if args.reuse_samples:
                        if len(ids)<2**power:raise ValueError('reference sample packet is shorter than the requested prefix')
                        ids,residual=ids[:2**power],residual[:2**power]
                else:
                    ids = (quadrature.sample_stratified(power, seed=seed) if args.stratified else
                           quadrature.sample(qmc.Sobol(quadrature.uniform_dimensions, scramble=True, seed=seed).random_base2(power)))
                    residual = np.empty(len(ids))
                    completed = 0
                    for previous_power in range(power-1, 9, -1):
                        previous = output/f'p{previous_power}-s{seed}-residual.npz'
                        if previous.exists():
                            with np.load(previous) as p:
                                if str(p['identity']) != sample_identity or not np.array_equal(ids[:len(p['indices'])], p['indices']):
                                    raise ValueError('nested accepting quadrature prefix changed')
                                completed = len(p['indices']); residual[:completed] = p['residual']
                            break
                    missing = np.unique(ids[completed:, -1])
                    missing = missing[~np.isfinite(core_values[missing])]
                    for start in range(0, len(missing), 8192):
                        nodes = missing[start:start+8192]
                        q = data['core_axis'][np.array(np.unravel_index(nodes, (args.core_points,)*3)).T]
                        geometry = xyz0+np.einsum('pm,mac->pac', q, z['displacement_angstrom'][core])
                        core_values[nodes] = plan.energies(geometry, workers=args.workers)
                    if len(missing):
                        with NamedTemporaryFile(dir=cache_path.parent, suffix='.npz', delete=False) as stream:
                            temporary = Path(stream.name)
                            np.savez(stream, values=core_values, identity=cache_identity)
                        temporary.replace(cache_path)
                    for start in range(completed, len(ids), 8192):
                        stop = min(len(ids), start+8192); q = np.zeros((stop-start, 27))
                        q[:, core] = data['core_axis'][np.array(np.unravel_index(ids[start:stop, -1], (args.core_points,)*3)).T]
                        q[:, bath] = data['bath_axis'][ids[start:stop, :24]]
                        full = xyz0+np.einsum('pm,mac->pac', q, z['displacement_angstrom'])
                        value = (plan.energies(full, workers=args.workers)-core_values[ids[start:stop, -1]])*CM_PER_HARTREE
                        value -= np.sum(data['bath_potential'][np.arange(24)[None, :], ids[start:stop, :24]], axis=1)
                        residual[start:stop] = value
                    np.savez_compressed(sample, indices=ids, residual=residual, identity=sample_identity)
                sampling_seconds = perf_counter()-started
                projected = perf_counter()
                remaining = residual
                if control is not None:
                    remaining = residual.copy()
                    for start in range(0,len(ids),8192):
                        stop=min(len(ids),start+8192);q=np.zeros((stop-start,27))
                        q[:,core]=data['core_axis'][np.array(np.unravel_index(ids[start:stop,-1],(args.core_points,)*3)).T]
                        q[:,bath]=data['bath_axis'][ids[start:stop,:24]]
                        remaining[start:stop]-=control.values(q,workers=args.workers)
                correction, gram = quadrature.project(ids, remaining, workers=args.workers)
                projection_seconds = perf_counter()-projected
                matrix = np.diag(data['diagonal'])+data['mixed']+control_matrix+correction
                diagonalized = perf_counter()
                energy, vectors = eigh(matrix, driver='evd', check_finite=False)
                diagonalization_seconds = perf_counter()-diagonalized
                coupled_rate = rate(energy, vectors.T@data['doorway'])
                report = dict(host=socket.getfqdn(), field_hashes=meta['field_hashes'], products=count,
                    modes=27, core_points=args.core_points, sample_power=power, seed=seed,
                    samples=len(ids), sampling_strategy=('weighted joint Sobol mixture' if weights is not None else
                        'component-digital-shift' if args.stratified else 'joint-scrambled-Sobol'),
                    reference_products=reference_count,reference_sample_identity=sample_identity,
                    proposal_hash=proposal_hash,
                    residual_sample_path=str(sample.relative_to(root)),
                    tensor_conditional_core_sampling=args.tensor_core_sampling,
                    potential_batch_size=8192,potential_workers=args.workers,control_hash=control_hash,
                    exact_control_integrated=control is not None,full_native_residual_retained=True,
                    fixed_block_source=True, source_couplings_included=False,
                    all_native_acceptor_potential_couplings_included=True, mixed_kinetic_included=True,
                    diagonal_same_basis_rate_s_1=baseline_rate, coupled_finite_basis_rate_s_1=coupled_rate,
                    doorway_norm=float(np.linalg.norm(data['doorway'])**2), residual_RMS_cm=float(np.sqrt(np.mean(residual**2))),
                    gram_diagonal_range=[float(gram.min()), float(gram.max())],
                    maximum_eigen_residual_cm=float(np.max(np.linalg.norm(matrix@vectors-vectors*energy, axis=0))),
                    phase_seconds=dict(residual_acquisition_or_cache=sampling_seconds,
                        projection=projection_seconds, diagonalization=diagonalization_seconds),
                    seconds=perf_counter()-started, coupled_accepting_basis_converged=False,
                    full_native_molecular_rate_converged=False)
                np.savez_compressed(destination.with_suffix('.npz'), energies=energy, vectors=vectors,
                    doorway=data['doorway'], original_configurations=data['original_configurations'])
                destination.write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--sizes', nargs='+', type=int, default=[128, 512]); p.add_argument('--powers', nargs='+', type=int, default=[12, 14])
    p.add_argument('--core-points', type=int, default=64)
    p.add_argument('--candidates', type=Path)
    p.add_argument('--space-label', default='')
    p.add_argument('--stratified', action='store_true')
    p.add_argument('--cubic-control',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261112,20261113])
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--reference-products',type=int)
    p.add_argument('--reuse-samples',type=Path,nargs='+')
    p.add_argument('--mixture-weights',type=Path)
    p.add_argument('--tensor-core-sampling', action='store_true'); args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if (any(not 32 <= k <= 8192 for k in args.sizes) or any(not 10 <= p <= 21 for p in args.powers)
            or not 1 <= args.workers <=32 or not 1<=len(args.seeds)<=32
            or len(set(args.seeds))!=len(args.seeds) or any(seed<0 for seed in args.seeds)
            or (args.reference_products is not None and args.reference_products<1)
            or (args.reuse_samples and (not args.reference_products or args.stratified or args.tensor_core_sampling))
            or (args.mixture_weights and args.stratified)
            or (args.space_label and re.fullmatch('[a-z0-9-]{1,48}',args.space_label) is None)
            or args.core_points not in (64, 96)): raise ValueError('bounded selected-space and quadrature controls required')
    with threadpool_limits(args.workers): run(args)
