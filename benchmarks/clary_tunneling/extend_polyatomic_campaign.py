"""Finite acquisition for the ethane/methanol extension; local laptop only.

Uses existing SMITH, derivative and periodic-rotor owners. The fixed torsion
samples are fitted once; dense DVR nodes evaluate only that Fourier function.
The methanol channels require their own published PES, never the unrelated
OH+CH4 VB/MM surface with the same elemental composition.
"""
import argparse
import ctypes
import hashlib
import json
import time

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from qualify_pas_hch4 import ROOT, REPORT, Provider, serial, CM_PER_HARTREE
from qualify_public_pes import Surface, BUILD, MASS_H, BOHR_ANG, gradient
from h_ch4_internal_path import rigid_basis, adaptive_irc
from start_molecular_rates import modes
from matrix_smith import write_reaction_path_build_sections_from_cartesian
from matrix_dvr.analytic_surface import fit_analytic_surface, validate_sample_plan, POLICY_ID
from matrix_dvr.msr import periodic_rotor_levels

DIRECTORY = REPORT/'extended_polyatomic_campaign_20261025'
ETHANE = DIRECTORY/'H_C2H6'
MASSES = np.array([12., 12.]+[MASS_H]*7)
SYMBOLS = ['C', 'C']+['H']*7
TEMPERATURES = np.array([200., 250., 300., 400., 500., 600., 800., 1000.])
ARCS = np.r_[-np.array([3., 2.6, 2.2, 1.8, 1.4, 1., .7, .5, .3, .15, .05, .01]),
              0., [.01, .05, .15, .3, .5, .7, 1., 1.4, 1.8, 2.2, 2.6, 3.]]


def load_ethane_surface():
    library = BUILD/'C2H6H-rev2019_wrapped.dylib'
    if not library.exists():
        raise FileNotFoundError('prepare the archived original POTLIB ethane library first')
    pes = Surface.__new__(Surface)
    pes.lib = ctypes.CDLL(str(library))
    pes.fn = pes.lib.matrix_pes_energy
    pes.fn.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64, flags='F_CONTIGUOUS'),
                      ctypes.POINTER(ctypes.c_double)]
    return pes


def write_plan():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    ETHANE.mkdir(exist_ok=True)
    source = ROOT/'benchmarks/clary_tunneling/public_pes/C2H6H-rev2019.f'
    plan = dict(schema='matrix.polyatomic_extension.acquisition.v1',
        machine='local laptop only', remote_execution=False,
        cases=['H_C2H6', 'H_CH3OH_C_H_abstraction', 'H_CH3OH_O_H_abstraction'],
        fixed_switch=dict(inner_core_drop_fraction=.1, outer_core_drop_fraction=.8,
                          reference_rate_fit=False),
        ethane=dict(surface='C2H6H-rev2019.f', doi='10.1039/D0CP02238A',
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(), symmetry_cap='Cs',
            path_field_budget=30, prescribed_path_fields=len(ARCS),
            arc_A_sqrt_amu=ARCS, adaptive_field_insertion=False,
            periodic_rotor_protocol=POLICY_ID, periodic_samples_per_reference=25,
            periodic_reference_structures=['reactant', 'TS'],
            periodic_grid_radians=np.linspace(0, 2*np.pi, 25),
            periodic_fit_degree=6, held_out_indices=[3, 7, 11, 15, 19],
            maximum_held_out_error_cm=10., dense_DVR_PES_calls=0),
        methanol=dict(status='published PES identified; complete executable source not yet recovered',
            candidate_dois=['10.1039/D2CP00864E', '10.1021/acs.jpca.0c04182'],
            ACS_supporting_information='https://acs.figshare.com/articles/journal_contribution/12619471',
            ACS_SI_contains='network architecture and ACSF descriptors, not complete trained network weights',
            rejected_substitution='ChemPotPy CH4OH_VBMM_2015/2000 are OH+CH4 surfaces, not H+CH3OH',
            coordinates_symmetry_cap='Cs or C1 according to the channel common symmetry',
            separate_C_H_and_O_H_channels=True),
        production_models=['SCT', 'SCTST', 'SCTST+Wagner', 'SCTST+SCT'],
        required_statistics=['regularized HDCPT2 SAM', 'frozen Wang-Landau',
                             'disjoint infinite occupation cones', 'periodic torsional DVR',
                             'SAM-LAM-quantum-rotation convolution'],
        multidimensional_scattering=False, new_electronic_structure_calculations=0)
    destination = DIRECTORY/'acquisition_plan.json'
    if destination.exists():
        old = json.loads(destination.read_text())
        if old['ethane'] != serial(plan['ethane']):
            raise ValueError('the finite ethane acquisition plan is already frozen')
    destination.write_text(json.dumps(serial(plan), indent=2)+'\n')
    return plan


def definition(xyz, symmetry_group='Cs'):
    source = ETHANE/'TS.xyz'
    target = ETHANE/('TS.xyzin' if symmetry_group == 'Cs' else 'TS_'+symmetry_group+'.xyzin')
    source.write_text('9\nH + ethane common Cs channel\n'+'\n'.join(
        a+' '+' '.join(f'{v:.14g}' for v in x) for a, x in zip(SYMBOLS, xyz))+'\n')
    result = write_reaction_path_build_sections_from_cartesian(source, target, symmetry_group=symmetry_group)
    if result.rank != 21:
        raise ValueError('ethane reaction chart must span all 21 vibrational coordinates')
    return result


def torsion_velocity(xyz, masses):
    axis = xyz[1]-xyz[0]
    axis /= np.linalg.norm(axis)
    velocity = np.zeros_like(xyz)
    velocity[5:8] = np.cross(axis, xyz[5:8]-xyz[1])
    weighted = (np.sqrt(masses)[:, None]*velocity).ravel()
    rigid = rigid_basis(xyz, masses)
    weighted -= rigid@np.linalg.lstsq(rigid, weighted, rcond=None)[0]
    return weighted


def torsion_geometry(xyz, phi):
    axis = xyz[1]-xyz[0]
    axis /= np.linalg.norm(axis)
    delta = xyz[5:8]-xyz[1]
    rotated = (delta*np.cos(phi)+np.cross(axis, delta)*np.sin(phi)+
               (delta@axis)[:, None]*axis*(1-np.cos(phi)))
    result = xyz.copy()
    result[5:8] = xyz[1]+rotated
    return result


def torsion(pes, xyz, label, frequencies, vectors, masses):
    cached = ETHANE/(label+'_torsion.json')
    if cached.exists():
        return json.loads(cached.read_text())
    phi = np.linspace(0, 2*np.pi, 25)
    validate_sample_plan(sample_count=len(phi), sample_budget=25, adaptive_qm=False)
    # The remote H is fixed for the reactant PES, and excluded from its
    # molecular kinetic metric below. No geometrical point is added later.
    values = np.array([pes(torsion_geometry(xyz, p)) for p in phi])*349.755088066
    values -= values[0]
    holdout = np.array([3, 7, 11, 15, 19])
    training = np.ones(len(phi), bool)
    training[holdout] = False
    test_fit = fit_analytic_surface(phi[training], values[training], degree=6, family='fourier')
    error = float(np.max(abs(test_fit.evaluate(phi[holdout])-values[holdout])))
    if error > 10.:
        raise ValueError(f'{label} fixed Fourier torsion fit failed: {error:g} cm-1; no extra samples acquired')
    fit = fit_analytic_surface(phi, values, degree=6, family='fourier')
    molecular = xyz[:len(masses)]
    velocity = torsion_velocity(molecular, masses)
    moment = float(velocity@velocity)
    overlaps = abs(vectors.T@velocity/np.sqrt(moment))
    index = int(np.argmax(overlaps))
    # Constant projected reduced inertia, declared independently of DVR size.
    angle = np.linspace(0, 2*np.pi, 2048, endpoint=False)
    potential = fit.evaluate(angle)
    spectra = [periodic_rotor_levels(moment, 3, float(np.ptp(potential)), phi_rad=angle,
        potential_cm=potential, basis_size=n) for n in [81, 121]]
    beta = 1.4387768775039338/TEMPERATURES
    logq = [logsumexp(-beta[:, None]*levels, axis=1)-np.log(3.) for levels in spectra]
    row = dict(reference=label, sample_budget=25, sample_count=25, fit_family='fourier', degree=6,
        held_out_error_cm=error, all_sample_error_cm=float(max(abs(fit.evaluate(phi)-values))),
        coefficients=fit.coefficients, moment_amu_A2=moment, periodicity=3,
        corresponding_harmonic_mode_index=index, harmonic_frequency_cm=frequencies[index],
        maximum_torsional_overlap=float(overlaps[index]), harmonic_mode_to_remove_from_SAM=index,
        DVR_basis_sizes=[81, 121], ground_energy_cm=spectra[-1][0],
        first_levels_cm=spectra[-1][:15], temperatures_K=TEMPERATURES,
        log_partition_including_LAM_ZPE=logq[-1], symmetry_number_applied_once=3,
        DVR_partition_relative_change=np.expm1(logq[0]-logq[-1]),
        barrier_cm=float(np.ptp(potential)), frozen_other_coordinates=True,
        inertia_model='mass-weighted torsional velocity with external translations and rotations projected out; fixed at reference',
        dense_DVR_PES_calls=0, rate_constant_qualification=False)
    cached.write_text(json.dumps(serial(row), indent=2)+'\n')
    np.savez_compressed(ETHANE/(label+'_torsion.npz'), phi_samples=phi, energies_samples_cm=values,
        coefficients=fit.coefficients, generated_phi=angle, generated_potential_cm=potential,
        levels_cm=spectra[-1])
    print(label, 'LAM barrier', row['barrier_cm'], 'ZPE', row['ground_energy_cm'],
          'holdout', error, 'mode', index, 'overlap', overlaps[index], flush=True)
    return row


def prepare():
    plan = write_plan()
    source = json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_C2H6']
    pes = load_ethane_surface()
    xyz = np.array(source['xyz_A'])
    freq, vectors = modes(pes, xyz, MASSES)
    if np.count_nonzero(freq < 0) != 1:
        raise ValueError('ethane TS is not index one')
    contract = definition(xyz)
    reactant = np.array(source['finite_separation_fragment_checks'][0]['xyz_A'])
    def fragment(q):
        point = reactant.copy()
        point[:8] = q
        return pes(point)
    rf, rv = modes(fragment, reactant[:8], MASSES[:8])
    if np.min(rf) <= 0:
        raise ValueError('ethane minimum has a nonpositive vibration')
    reactant_lam = torsion(pes, reactant, 'reactant', rf, rv, MASSES[:8])
    ts_lam = torsion(pes, xyz, 'TS', freq, vectors, MASSES)
    packet = dict(surface=plan['ethane'], TS_frequencies_cm=freq,
        reactant_frequencies_cm=rf, TS_xyz_A=xyz, reactant_embedded_xyz_A=reactant,
        electronic_barrier_cm=(pes(xyz)-pes(reactant))*349.755088066,
        SMITH_rank=contract.rank, SMITH_common_symmetry_cap='Cs',
        reactant_torsion=reactant_lam, TS_torsion=ts_lam,
        status='reference geometries and torsional DVR acquired; anharmonic fields and rates pending')
    (ETHANE/'reference_preparation.json').write_text(json.dumps(serial(packet), indent=2)+'\n')
    return pes, xyz, freq, vectors, contract


def transverse(pes, xyz, contract):
    roots = np.repeat(np.sqrt(MASSES), 3)
    frame = null_space(rigid_basis(xyz, MASSES).T)
    provider = Provider(pes, xyz, np.ones(21), frame, 'internal', contract, masses=MASSES)
    zero = np.zeros(21)
    H, J, g = provider.hessian(zero), provider.jacobian(zero), provider.gradient(zero)
    metric = (roots[:, None]*J).T@(roots[:, None]*J)
    eigen, u = np.linalg.eigh(metric)
    inverse = (u/np.sqrt(eigen))@u.T
    tangent = inverse@g
    tangent /= np.linalg.norm(tangent)
    bath = null_space(tangent[None, :])
    eigen, local = np.linalg.eigh(bath.T@inverse@H@inverse@bath)
    frequencies = np.sign(eigen)*np.sqrt(abs(eigen)*BOHR_ANG**2/CM_PER_HARTREE)*5140.4871437158
    return frequencies, roots[:, None]*J@inverse@bath@local


def path():
    started = time.perf_counter()
    pes, xyz, freq, vectors, contract = prepare()
    target = ETHANE/'path.json'
    if target.exists() and json.loads(target.read_text()).get('completed'):
        return json.loads(target.read_text())
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    Eref = pes(np.array(reference['reactant_embedded_xyz_A']))
    roots = np.repeat(np.sqrt(MASSES), 3)
    points = [dict(arc_A_sqrt_amu=0., xyz_A=xyz, frequencies_cm=freq[1:],
        vectors=vectors[:, 1:], tangent=vectors[:, 0], electronic_cm=(pes(xyz)-Eref)*349.755088066)]
    result = dict(schema='matrix.ethane.frozen_path.v1', acquisition_plan='acquisition_plan.json',
        field_budget=30, prescribed_fields=len(ARCS), points=points, completed=False,
        status='acquiring prescribed path fields', rejected_fields=[])
    def save():
        target.write_text(json.dumps(serial(result), indent=2)+'\n')
    save()
    for side in [-1, 1]:
        solution, _ = adaptive_irc(pes, xyz, MASSES, vectors[:, 0], side, length=3.01)
        previous = vectors[:, 1:]
        for arc in sorted(abs(ARCS[ARCS*side > 0])):
            point = (solution.sol(arc)/roots).reshape(9, 3)
            w, u = transverse(pes, point, contract)
            order = linear_sum_assignment(-abs(previous.T@u))[1]
            u, w = u[:, order], w[order]
            overlap = np.sum(previous*u, axis=0)
            u *= np.where(overlap < 0, -1., 1.)[None, :]
            previous = u
            g = gradient(lambda q: pes(q.reshape(9, 3)), point.ravel())/roots
            tangent = -side*g/np.linalg.norm(g)
            row = dict(arc_A_sqrt_amu=side*arc, xyz_A=point, frequencies_cm=w,
                vectors=u, tangent=tangent, electronic_cm=(pes(point)-Eref)*349.755088066)
            if min(w) <= 0:
                result['rejected_fields'].append(row)
            else:
                points.append(row)
            save()
            print('ethane path', side*arc, 'minimum transverse', min(w), flush=True)
    points.sort(key=lambda r:r['arc_A_sqrt_amu'])
    result.update(completed=True, status='prescribed harmonic fields collected; anharmonic acquisition pending',
                  elapsed_s=time.perf_counter()-started)
    save()
    return result


def reproject():
    """Apply the existing C1-conditioned owner chart to the same frozen nodes.

    C1 is an allowed common symmetry cap for every channel. This control
    changes no geometry, sample budget, potential or normal-mode sign.
    """
    source = json.loads((ETHANE/'path.json').read_text())
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    pes = load_ethane_surface()
    contract = definition(np.array(reference['TS_xyz_A']), 'C1')
    rows = source['points']+source['rejected_fields']
    result = dict(schema='matrix.ethane.conditioned_frozen_path.v1',
        coordinate_source='existing SMITH automatic C1-conditioned TS chart',
        common_symmetry_cap='C1', new_path_geometries=0,
        initial_Cs_negative_fields=len(source['rejected_fields']), points=[], completed=False)
    for row in sorted(rows, key=lambda row: row['arc_A_sqrt_amu']):
        row = dict(row)
        if row['arc_A_sqrt_amu'] != 0:
            w, u = transverse(pes, np.array(row['xyz_A']), contract)
            row.update(frequencies_cm=w, vectors=u)
        result['points'].append(row)
        print('C1 frozen node', row['arc_A_sqrt_amu'], 'minimum', min(row['frequencies_cm']), flush=True)
    result.update(completed=True,
        negative_transverse_fields=sum(min(r['frequencies_cm']) <= 0 for r in result['points']))
    (ETHANE/'path_C1.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    return result


def chemical_chart():
    from matrix_smith.definition_serialization import read_gic_definition_from_xyzin
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_core import read_sectioned_lines
    reference = read_gic_definition_from_xyzin(ETHANE/'TS.xyzin')
    return bond_change_analysis_definition(reference, atom_symbols=SYMBOLS,
        symmetry_operations=_symmetry_operations(read_sectioned_lines(ETHANE/'TS.xyzin')))


def chemical_path():
    """Reanalyse only the already frozen geometries with chemical TS distances."""
    source = json.loads((ETHANE/'path.json').read_text())
    chart = chemical_chart()
    pes = load_ethane_surface()
    rows = sorted(source['points']+source['rejected_fields'], key=lambda r:r['arc_A_sqrt_amu'])
    result = dict(schema='matrix.ethane.chemical_frozen_path.v1',
        point_group=chart.point_group, rank=chart.rank, new_geometries=0,
        primitive_selection='native SMITH bond_change_analysis_definition; no atom-specific selection',
        diagnostics=chart.semantic_diagnostics[-2:], points=[], unqualified_outer_fields=[])
    for row in rows:
        row = dict(row)
        if row['arc_A_sqrt_amu'] != 0:
            w, u = transverse(pes, np.array(row['xyz_A']), chart)
            row.update(frequencies_cm=w, vectors=u)
        if min(row['frequencies_cm']) <= 0:
            result['unqualified_outer_fields'].append(row)
        else:
            result['points'].append(row)
        print('chemical Cs field', row['arc_A_sqrt_amu'], min(row['frequencies_cm']), flush=True)
    result.update(completed=True, usable_fields=len(result['points']),
        minimum_usable_frequency_cm=min(min(r['frequencies_cm']) for r in result['points']))
    (ETHANE/'path_chemical.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    return result


def reference_field():
    """Acquire the full paired-quartic TS SAM reference on the fixed chart."""
    from itertools import combinations
    from qualify_pas_hch4 import native_metric_jet
    from matrix_gf import acquire_tiered_anharmonic, pas_coverage_projection
    from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    from hch4_statistical_fields import intrinsic_restriction
    started = time.perf_counter()
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    xyz = np.array(reference['TS_xyz_A'])
    pes = load_ethane_surface()
    freq, vectors = modes(pes, xyz, MASSES)
    lam = int(reference['TS_torsion']['harmonic_mode_to_remove_from_SAM'])
    active = np.array([i for i in range(len(freq)) if i != lam])
    n = len(active)
    target = ETHANE/'TS_SAM_reference.npz'
    if target.exists():
        packet = dict(np.load(target))
    else:
        provider = Provider(pes, xyz, freq, vectors, 'internal', chemical_chart(), masses=MASSES)
        def embed(z):
            value = np.zeros(len(freq))
            value[active] = z
            return value
        scans = []
        for step in [.04, .06]:
            tick = time.perf_counter()
            scan = acquire_tiered_anharmonic(lambda z: provider.energy(embed(z)),
                lambda z: provider.gradient(embed(z))[active],
                lambda z: provider.hessian(embed(z))[np.ix_(active, active)],
                np.zeros(n), reaction_mode=0, primary_modes=range(1, n), steps=step)
            scans.append(scan)
            print('ethane reference derivative step', step, 'seconds', time.perf_counter()-tick,
                  'packets', dict(provider.packet_calls), flush=True)
        cubic, quartic = [np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/
                                       (.06**2-.04**2)) for key in ['cubic', 'quartic']]
        print('ethane reference intrinsic metric', flush=True)
        metric = native_metric_jet(provider, active)
        packet = dict(hessian=scans[0]['reference_hessian'], cubic=cubic, quartic=quartic,
            **dict(zip(['G', 'G1', 'G2', 'scalar'], metric)),
            active_modes=active, excluded_LAM_mode=lam, frequencies_cm=freq[active],
            derivative_steps=np.array([.04, .06]),
            derivative_counts=np.array([provider.packet_calls[k] for k in ['energy', 'gradient', 'hessian']]))
        np.savez_compressed(target, **packet)
    # The local SAM bath excludes both the unstable mode and the separate LAM.
    stable = np.arange(1, n)
    bound = intrinsic_restriction(packet, stable)
    vacuum = anharmonic_zero_point_energy(bound)
    hdc = solve_sonic_hdcpt2(bound, temperatures_K=(250., 500., 1000.), partition_model='oscillator')
    controls = []
    for count in [0, 1, 2]:
        for primary in combinations(range(1, n), count):
            trial = pas_coverage_projection(packet['cubic'], packet['quartic'], reaction_mode=0,
                primary_modes=primary, auxiliary_modes=sorted(set(range(1, n))-set(primary)))
            candidate = dict(packet, cubic=np.nan_to_num(trial['cubic']), quartic=np.nan_to_num(trial['quartic']))
            reduced = intrinsic_restriction(candidate, stable)
            zpe = anharmonic_zero_point_energy(reduced)['zero_point_cm']
            controls.append(dict(primary_transverse_modes=primary,
                                 TS_SAM_zero_point_difference_cm=zpe-vacuum['zero_point_cm']))
        if any(len(r['primary_transverse_modes']) == count and
               abs(r['TS_SAM_zero_point_difference_cm']) <= 10 for r in controls):
            break
    passing = [r for r in controls if abs(r['TS_SAM_zero_point_difference_cm']) <= 10]
    choice = min(passing, key=lambda r:(len(r['primary_transverse_modes']),
                                      abs(r['TS_SAM_zero_point_difference_cm']))) if passing else None
    result = dict(schema='matrix.ethane.reference_sam_field.v1',
        SAM_modes_including_reaction=n, bound_TS_SAM_modes=n-1, excluded_LAM_mode=lam,
        chart='SMITH Cs, chemical bond-change analysis',
        scope='paired quartic reference; four-distinct quartics explicitly zero; no TS rate inferred',
        TS_SAM_vacuum=vacuum, TS_SAM_frequencies_cm=hdc.harmonic_frequencies_cm,
        TS_SAM_fundamentals_cm=hdc.fundamentals_cm, TS_SAM_x_matrix_cm=hdc.x_matrix_cm,
        primary_auxiliary_pilot=controls, selected_TS_pilot=choice,
        selection_tolerance_cm=10., path_constancy_validation_pending=True,
        elapsed_s=time.perf_counter()-started,
        complete_four_model_rates_computed=False)
    (ETHANE/'TS_SAM_reference.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    print('ethane SAM reference ready', 'ZPE', vacuum['zero_point_cm'], 'PAS pilot', choice, flush=True)
    return result


def bound_path_fields():
    """Acquire the transverse SAM fields on the qualified frozen Cs nodes."""
    from matrix_gf import acquire_tiered_anharmonic
    from qualify_pas_hch4 import native_metric_jet, SonicVPT2Input
    from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    started = time.perf_counter()
    source = json.loads((ETHANE/'path_chemical.json').read_text())
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    chart = chemical_chart()
    pes = load_ethane_surface()
    directory = ETHANE/'SAM_path_fields'
    directory.mkdir(exist_ok=True)
    rows = []
    for row in source['points']:
        arc = float(row['arc_A_sqrt_amu'])
        destination = directory/f'node_{arc:+.6f}.npz'
        if destination.exists():
            packet = dict(np.load(destination))
        else:
            xyz = np.array(row['xyz_A'])
            bath = np.array(row['vectors'])
            velocity = torsion_velocity(xyz, MASSES)
            velocity /= np.linalg.norm(velocity)
            lam = int(np.argmax(abs(bath.T@velocity)))
            freq = np.r_[-abs(reference['TS_frequencies_cm'][0]), row['frequencies_cm']]
            vectors = np.column_stack((row['tangent'], bath))
            provider = Provider(pes, xyz, freq, vectors, 'internal', chart, masses=MASSES)
            active = np.array([i+1 for i in range(len(bath.T)) if i != lam])
            n = len(active)
            def embed(z):
                value = np.zeros(len(freq))
                value[active] = z
                return value
            scans = [acquire_tiered_anharmonic(lambda z:provider.energy(embed(z)),
                lambda z:provider.gradient(embed(z))[active],
                lambda z:provider.hessian(embed(z))[np.ix_(active, active)],
                np.zeros(n), reaction_mode=0, primary_modes=range(1, n), steps=h)
                for h in [.04, .06]]
            C, Q = [np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/
                                  (.06**2-.04**2)) for key in ['cubic', 'quartic']]
            metric = native_metric_jet(provider, active)
            packet = dict(hessian=scans[0]['reference_hessian'], cubic=C, quartic=Q,
                **dict(zip(['G', 'G1', 'G2', 'scalar'], metric)),
                arc=arc, xyz=xyz, electronic_cm=row['electronic_cm'],
                active_modes=active, excluded_LAM_transverse_index=lam,
                LAM_overlap=float(abs(bath[:, lam]@velocity)))
            field = SonicVPT2Input(packet['hessian']/CM_PER_HARTREE,
                C/CM_PER_HARTREE, Q/CM_PER_HARTREE, *metric, 'semidiagonal_model')
            try:
                vacuum = anharmonic_zero_point_energy(field)
                hdc = solve_sonic_hdcpt2(field, temperatures_K=(250., 500., 1000.), partition_model='oscillator')
                packet.update(zero_point_cm=vacuum['zero_point_cm'],
                    frequencies_cm=hdc.harmonic_frequencies_cm, fundamentals_cm=hdc.fundamentals_cm,
                    x_matrix_cm=hdc.x_matrix_cm, status='positive native HDC anchors')
            except ValueError as exc:
                packet['status'] = 'unqualified: '+str(exc)
            np.savez_compressed(destination, **packet)
        status = str(packet['status'])
        rows.append(dict(arc_A_sqrt_amu=arc, archive=destination.name, status=status,
                         LAM_overlap=float(packet['LAM_overlap'])))
        result = dict(schema='matrix.ethane.bound_sam_path.v1', records=rows,
            SAM_modes=19, LAM_modes_separately_removed=1, new_path_geometries=0,
            common_symmetry_cap='Cs', completed=False, complete_rates_computed=False)
        (ETHANE/'SAM_path_fields.json').write_text(json.dumps(result, indent=2)+'\n')
        print('ethane SAM path', arc, status, flush=True)
    result.update(completed=True, elapsed_s=time.perf_counter()-started)
    (ETHANE/'SAM_path_fields.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def auxiliary_control():
    """Actually acquire the selected P/A field; do not only mask a full field."""
    from qualify_pas_hch4 import actual_acquisition
    from hch4_statistical_fields import intrinsic_restriction
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    reference = json.loads((ETHANE/'TS_SAM_reference.json').read_text())
    choice = reference['selected_TS_pilot']
    if choice is None:
        raise ValueError('no primary/auxiliary pilot met the declared 10 cm-1 criterion')
    packet = dict(np.load(ETHANE/'TS_SAM_reference.npz'))
    active = packet['active_modes']
    primary = [int(active[i]) for i in choice['primary_transverse_modes']]
    auxiliary = sorted(set(map(int, active[1:]))-set(primary))
    row = json.loads((ETHANE/'reference_preparation.json').read_text())
    pes = load_ethane_surface()
    xyz = np.array(row['TS_xyz_A'])
    frequencies, vectors = modes(pes, xyz, MASSES)
    provider = Provider(pes, xyz, frequencies, vectors, 'internal', chemical_chart(), masses=MASSES)
    acquired = actual_acquisition(provider, primary, auxiliary)
    candidate = dict(packet,
        hessian=acquired['hessian'][np.ix_(active, active)],
        cubic=np.nan_to_num(acquired['cubic'][np.ix_(active, active, active)]),
        quartic=np.nan_to_num(acquired['quartic'][np.ix_(active, active, active, active)]))
    field = intrinsic_restriction(candidate, np.arange(1, len(active)))
    zero = anharmonic_zero_point_energy(field)['zero_point_cm']
    difference = zero-reference['TS_SAM_vacuum']['zero_point_cm']
    result = dict(schema='matrix.ethane.actual_auxiliary_acquisition.v1',
        primary_original_mode_indices=primary, auxiliary_original_mode_indices=auxiliary,
        separate_LAM_original_mode_index=int(packet['excluded_LAM_mode']),
        SAM_vacuum_cm=zero, difference_to_full_paired_reference_cm=difference,
        difference_to_masked_P_A_trial_cm=difference-choice['TS_SAM_zero_point_difference_cm'],
        actual_packet_counts=acquired['packet_counts'],
        full_reference_packet_counts=dict(zip(['energy', 'gradient', 'hessian'],
                                             map(int, packet['derivative_counts']))),
        elapsed_s=acquired['elapsed_s'], tolerance_cm=10., passed=bool(abs(difference) <= 10.),
        path_validation_pending=True, molecular_rate_validation_pending=True)
    (ETHANE/'TS_actual_auxiliary_control.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    np.savez_compressed(ETHANE/'TS_actual_auxiliary_field.npz', **candidate)
    print('actual primary/auxiliary control', serial(result), flush=True)
    return result


def reactant_field():
    """Independent ethane SAM field; the methyl torsion is counted by DVR."""
    from matrix_smith.definition import write_sonic_build_sections_from_cartesian
    from matrix_gf import acquire_tiered_anharmonic
    from qualify_pas_hch4 import native_metric_jet, SonicVPT2Input
    from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    started = time.perf_counter()
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    embedding = np.array(reference['reactant_embedded_xyz_A'])
    xyz = embedding[:8].copy()
    pes = load_ethane_surface()
    def fragment(q):
        point = embedding.copy()
        point[:8] = q
        return pes(point)
    freq, vectors = modes(fragment, xyz, MASSES[:8])
    source, target = ETHANE/'reactant.xyz', ETHANE/'reactant.xyzin'
    source.write_text('8\nEthane minimum, channel symmetry cap Cs\n'+'\n'.join(
        a+' '+' '.join(f'{v:.14g}' for v in x) for a,x in zip(SYMBOLS[:8], xyz))+'\n')
    chart = write_sonic_build_sections_from_cartesian(source, target,
        symmetrize=True, symmetry_group='Cs', fragment_context='minimum')
    if chart.rank != 18:
        raise ValueError('the ethane minimum chart must span 18 vibrations')
    provider = Provider(fragment, xyz, freq, vectors, 'internal', chart, masses=MASSES[:8])
    lam = int(reference['reactant_torsion']['harmonic_mode_to_remove_from_SAM'])
    active = np.array([i for i in range(18) if i != lam])
    def embed(z):
        value = np.zeros(18)
        value[active] = z
        return value
    scans = [acquire_tiered_anharmonic(lambda z:provider.energy(embed(z)),
        lambda z:provider.gradient(embed(z))[active],
        lambda z:provider.hessian(embed(z))[np.ix_(active, active)],
        np.zeros(17), reaction_mode=0, primary_modes=range(1,17), steps=h)
        for h in [.04,.06]]
    C,Q = [np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/
                          (.06**2-.04**2)) for key in ['cubic','quartic']]
    metric = native_metric_jet(provider, active)
    packet = dict(hessian=scans[0]['reference_hessian'], cubic=C, quartic=Q,
        **dict(zip(['G','G1','G2','scalar'],metric)), active_modes=active,
        excluded_LAM_mode=lam, xyz=xyz)
    field = SonicVPT2Input(packet['hessian']/CM_PER_HARTREE,C/CM_PER_HARTREE,
        Q/CM_PER_HARTREE,*metric,'semidiagonal_model')
    vacuum = anharmonic_zero_point_energy(field)
    hdc = solve_sonic_hdcpt2(field, temperatures_K=TEMPERATURES, partition_model='oscillator')
    packet.update(zero_point_cm=vacuum['zero_point_cm'],
        frequencies_cm=hdc.harmonic_frequencies_cm, fundamentals_cm=hdc.fundamentals_cm,
        x_matrix_cm=hdc.x_matrix_cm)
    np.savez_compressed(ETHANE/'reactant_SAM_field.npz',**packet)
    result = dict(schema='matrix.ethane.reactant_sam.v1', SAM_modes=17,
        separate_LAM_modes=1, symmetry_cap='Cs', rank=chart.rank, vacuum=vacuum,
        fundamentals_cm=hdc.fundamentals_cm, packet_counts=dict(provider.packet_calls),
        elapsed_s=time.perf_counter()-started, complete_rates_computed=False)
    (ETHANE/'reactant_SAM_field.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print('ethane reactant SAM',serial(result),flush=True)
    return result


def reactant_statistics():
    """Frozen native WL SAM measure plus independent LAM and external rotation."""
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
    from qualify_hch4_reactant_statistics import quantum_rotor
    started = time.perf_counter()
    field = dict(np.load(ETHANE/'reactant_SAM_field.npz'))
    model = HDCPolynomialEnergy(float(field['zero_point_cm']),
        field['fundamentals_cm'], field['x_matrix_cm'])
    beta = 1.4387768775039338/TEMPERATURES
    matched = {}
    for cutoff in [4,5,6]:
        value = matched_occupation_partition(model,inverse_temperatures=beta,
            max_total_quanta=cutoff,max_partition_states=150000)
        matched[str(cutoff)] = {key:value[key] for key in
            ['log_partition','tail_fraction','explicit_state_count','maximum_explicit_quanta']}
    controls = dict(max_total_quanta=5,energy_bins=96,window_bins=48,ladders=8,
        adaptation_steps=4000000,measurement_steps=5000000,burn_in_steps=50000,
        target_log_modification_factor=.001,seed=741025)
    sampled = sample_hdc_windowed_wang_landau(model,temperatures_K=tuple(TEMPERATURES),**controls)
    reference = matched['5']
    finite = reference['log_partition']+np.log1p(-reference['tail_fraction'])
    completed = np.logaddexp(sampled['log_partition_vibrational'],
        reference['log_partition']+np.log(reference['tail_fraction']))
    error = np.expm1(sampled['log_partition_vibrational']-finite)
    shell_change = np.expm1(matched['6']['log_partition']-reference['log_partition'])
    rotor = quantum_rotor(field['xyz'],SYMBOLS[:8],MASSES[:8].tolist(),6,TEMPERATURES)
    lam = json.loads((ETHANE/'reactant_torsion.json').read_text())
    total = completed+rotor['log_partition']+np.array(lam['log_partition_including_LAM_ZPE'])
    sampling = sampled['sampling']
    result = dict(schema='matrix.ethane.reactant_statistics.v1',temperatures_K=TEMPERATURES,
        SAM_modes=17,LAM_modes=1,controls=controls,converged=sampled['converged'],
        diagnostics=sampled['sampling'].diagnostics,
        complete_SAM_log_partition=completed,complete_rovibrational_log_partition=total,
        WL_relative_error_same_finite_model=error,
        WL_relative_standard_error=sampling.partition_standard_error/sampling.partition_sums,
        tail_shell_5_to_6_relative_change=shell_change,matched_domain_controls=matched,
        rotation={k:v for k,v in rotor.items() if k not in ['energies_cm','weights']},
        internal_rotor_symmetry_number_once=3,external_rotor_symmetry_number_once=6,
        sectors='separable SAM-LAM-external quantum rotor; no coupling between sectors',
        regularization='finite HDC polynomial plus native disjoint last-gap infinite harmonic cones',
        qualified=bool(sampled['converged'] and max(abs(error))<.02 and max(abs(shell_change))<.01),
        elapsed_s=time.perf_counter()-started,complete_molecular_rates_computed=False)
    np.savez_compressed(ETHANE/'reactant_statistics.npz',
        energy_bin_edges_cm=sampling.energy_bin_edges_cm,density_of_states=sampling.density_of_states,
        rotation_energies_cm=rotor['energies_cm'],rotation_weights=rotor['weights'])
    (ETHANE/'reactant_statistics.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print('ethane reactant statistics',serial(result),flush=True)
    return result


def normal_form(*, source_field='TS_actual_auxiliary_field.npz',
                output_stem='TS_SAM_normal_form'):
    """Use the resident complete quartic algebra with its existing budgets."""
    import pickle
    from math import comb
    from qualify_pas_hch4 import SonicVPT2Input
    from matrix_trinity import TransitionStateField, solve_transition_state_normal_form
    started = time.perf_counter()
    source_path = ETHANE/source_field
    packet = dict(np.load(source_path))
    reference = json.loads((ETHANE/'reference_preparation.json').read_text())
    field = SonicVPT2Input(packet['hessian']/CM_PER_HARTREE,
        packet['cubic']/CM_PER_HARTREE, packet['quartic']/CM_PER_HARTREE,
        *(packet[k] for k in ['G', 'G1', 'G2', 'scalar']), 'semidiagonal_model')
    modal = TransitionStateField.from_trinity(field,
        barrier_energy_cm=reference['electronic_barrier_cm']+reference['TS_torsion']['ground_energy_cm'],
        basis_id='H_C2H6:automatic_SMITH_Cs:chemical_analysis:SAM_without_LAM')
    # Ordered metric terms and the cubic Moyal bracket also generate lower
    # degrees. Budget the complete canonical polynomial through degree four.
    term_budget = max(100000, comb(2*len(modal.signed_frequencies_cm)+4,4))
    from matrix_trinity.transition_state import (
        _Algebra, _partition, _canonical_cubic_terms, _canonical_quartic_terms,
    )
    cubic_terms = list(_canonical_cubic_terms(modal.cubic_cm, modal.metric_first_cm, 0.))
    quartic_terms = list(_canonical_quartic_terms(modal.quartic_cm, modal.metric_second_cm))
    # Count every possibly nonzero bracket pair with support bitsets. This
    # sizes the work guard from the supplied field, without dropping terms.
    algebra = _Algebra(len(modal.signed_frequencies_cm), modal.reaction_mode,
                       term_budget, 5000000)
    cubic = algebra.ordered(cubic_terms)
    z3, w3, _ = _partition(cubic, modal.signed_frequencies_cm, modal.reaction_mode, 100.)
    rhs = algebra.add(cubic, z3)
    support = [0]*(2*len(modal.signed_frequencies_cm))
    for j, key in enumerate(rhs):
        for i, power in enumerate(key):
            if power:
                support[i] |= 1 << j
    bracket_pairs = 0
    for key in w3:
        candidates = 0
        for i, power in enumerate(key):
            if power:
                candidates |= support[i ^ 1]
        bracket_pairs += candidates.bit_count()
    # After k<=3 factors there are at most 2*k variables and C(3*k,k)
    # monomials through degree k. Twice their sum is 206 pairs per ordered
    # term; use the conservative finite allowance 330, without truncation.
    ordered_bound = 330*(len(cubic_terms)+len(quartic_terms))
    pair_budget = max(5000000, bracket_pairs+ordered_bound+1)
    result = dict(schema='matrix.ethane.saddle_normal_form.v1',
        source_field=source_field,
        source_field_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        modes=len(modal.signed_frequencies_cm),
        LAM_zero_point_added_once_cm=reference['TS_torsion']['ground_energy_cm'],
        resonance_window_cm=100., maximum_terms=term_budget, maximum_bracket_pairs=pair_budget,
        predicted_bracket_pairs=bracket_pairs, ordered_pair_upper_bound=ordered_bound,
        term_budget_basis="complete canonical polynomial through degree four",
        local_oscillator_modes=modal.signed_frequencies_cm)
    try:
        print('ethane finite normal-form budget', term_budget, pair_budget,
              'bracket pairs', bracket_pairs, flush=True)
        value = solve_transition_state_normal_form(modal, resonance_window_cm=100., maximum_terms=term_budget,
                                                  maximum_bracket_pairs=pair_budget)
        (ETHANE/(output_stem+'.pickle')).write_bytes(pickle.dumps(value))
        result.update(completed=True, diagnostics=value.diagnostics)
    except (MemoryError, ValueError, FloatingPointError) as exc:
        result.update(completed=False, reason=str(exc),
                      owner_defaults_unchanged=True, fallback_or_shortcut_used=False)
    result['elapsed_s'] = time.perf_counter()-started
    (ETHANE/(output_stem+'.json')).write_text(json.dumps(serial(result), indent=2)+'\n')
    print('ethane normal form', serial(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['prepare', 'path', 'reproject', 'chemical', 'reference', 'fields', 'auxiliary', 'normal', 'reactant', 'statistics'], default='path')
    args = parser.parse_args()
    {'prepare': prepare, 'path': path, 'reproject': reproject, 'chemical': chemical_path,
     'reference': reference_field, 'fields': bound_path_fields,
     'auxiliary': auxiliary_control, 'normal': normal_form, 'reactant': reactant_field, 'statistics': reactant_statistics}[args.phase]()
