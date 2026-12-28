"""Ethane kinetics on the archived PES-2019 fields, with separate DVR torsions.

No new PES/QM/DVR observations. Native SCT, Miller, original Wagner,
Wang--Landau, matched reservoirs and rotational owners are reused.
"""
import csv
import hashlib
import json
import pickle
from pathlib import Path
import time
import numpy as np
from scipy.constants import h, k, atomic_mass
from scipy.optimize import linear_sum_assignment
from extend_polyatomic_campaign import ROOT, ETHANE, MASSES, SYMBOLS, TEMPERATURES as T
from qualify_pas_hch4 import CM_PER_HARTREE, KANG, SonicVPT2Input, serial
from compute_reference_lam_rates import occupation_domain, frozen_measure
from freeze_reference_sctst_sct import compute_spectra, complete_statistics
from produce_complete_h2co_constants import production_model
from qualify_factorized_oh_ch4_rates import author_wagner
from qualify_hch4_reactant_statistics import quantum_rotor
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition, matched_occupation_energies
from matrix_gf.tunneling_path import InternalPathGeometry
from matrix_kinetics.advanced_tunneling import build_sct_path
from matrix_kinetics.variational_path import canonical_variational_path_flux
from matrix_kinetics.rates import HC_OVER_KB_CM_K

OUT = ROOT/'docs/reports/h_c2h6_kinetics_20261025'
NAMES = ['SCT', 'SCTST', 'Wagner', 'SCTST+SCT']


def path_inputs(states):
    source = json.loads((ETHANE/'path_chemical.json').read_text())
    source_rows = {float(r['arc_A_sqrt_amu']): r for r in source['points']}
    manifest = json.loads((ETHANE/'SAM_path_fields.json').read_text())
    rows, files = [], []
    roots = np.repeat(np.sqrt(MASSES), 3)
    for record in manifest['records']:
        file = ETHANE/'SAM_path_fields'/record['archive']
        packet = dict(np.load(file)); files.append(file)
        arc = float(packet['arc']); row = source_rows[arc]
        field = SonicVPT2Input(packet['hessian']/CM_PER_HARTREE,
            packet['cubic']/CM_PER_HARTREE, packet['quartic']/CM_PER_HARTREE,
            *(packet[q] for q in ['G', 'G1', 'G2', 'scalar']), 'semidiagonal_model')
        frequency, displacement, *_ = _modalize_sonic_field(field)
        active = packet['active_modes']-1
        # Reconstruct the exact linear displacement frame used by Provider;
        # modalize its archived field without evaluating a new PES point.
        linear = np.asarray(row['vectors'])[:, active]/roots[:, None]
        linear *= np.sqrt(KANG/np.asarray(row['frequencies_cm'])[active])[None, :]
        vectors = roots[:, None]*(linear@displacement)
        vectors /= np.linalg.norm(vectors, axis=0)
        packet.update(arc=arc, vectors=vectors, tangent=np.asarray(row['tangent']),
                      frequencies_cm=frequency, native_status=str(packet['status']))
        rows.append(packet)
    rows.sort(key=lambda r: r['arc'])
    center = next(i for i, row in enumerate(rows) if row['arc'] == 0.)
    for sign in [-1, 1]:
        last = rows[center]['vectors']
        for row in sorted([r for r in rows if sign*r['arc'] > 0], key=lambda r: abs(r['arc'])):
            order = linear_sum_assignment(-abs(last.T@row['vectors']))[1]
            row['frequencies_cm'] = row['frequencies_cm'][order]
            row['vectors'] = row['vectors'][:, order]
            if 'fundamentals_cm' in row:
                row['fundamentals_cm'] = row['fundamentals_cm'][order]
                row['x_matrix_cm'] = row['x_matrix_cm'][np.ix_(order, order)]
            last = row['vectors']
    # Keep the connected native-positive component, explicitly recording all
    # excluded nodes. No negative HDC fundamental is replaced or reflected.
    valid = [r['native_status'] == 'positive native HDC anchors' for r in rows]
    if not valid[center]:
        raise ValueError('the native TS transverse field is not positive')
    left = right = center
    while left and valid[left-1]: left -= 1
    while right+1 < len(rows) and valid[right+1]: right += 1
    usable = rows[left:right+1]
    arc = np.array([r['arc']/.529177210903 for r in usable])
    tangent = np.array([r['tangent'] for r in usable])
    curvature = np.gradient(tangent, arc, axis=0, edge_order=2)
    curvature -= np.sum(curvature*tangent, axis=1)[:, None]*tangent
    lam0 = json.loads((ETHANE/'TS_torsion.json').read_text())['ground_energy_cm']
    geometries, values, occupation = [], [], []
    for row, curve in zip(usable, curvature):
        components = row['vectors'].T@curve
        retained = row['vectors']@components
        geometries.append(InternalPathGeometry(row['tangent'], retained, components,
            row['vectors'], row['frequencies_cm'], float(np.linalg.norm(components)),
            0., 'ethane: archived SMITH Cs SAM frame', 'curvilinear_surface'))
        model = HDCPolynomialEnergy(float(row['electronic_cm']+row['zero_point_cm']+lam0),
                                   row['fundamentals_cm'], row['x_matrix_cm'])
        for shell in range(int(max(states.sum(axis=1))), -1, -1):
            try:
                matched = matched_occupation_partition(model, inverse_temperatures=HC_OVER_KB_CM_K/T,
                                                       max_total_quanta=shell)
                value = matched_occupation_energies(model, states, matched)
                break
            except ValueError:
                continue
        else:
            raise ValueError('no positive native path occupation reservoir')
        values.append(value); occupation.append(dict(arc=row['arc'], explicit_shell=shell))
    path = build_sct_path(arc, [float(r['electronic_cm']) for r in usable], geometries,
        transverse_zero_point_cm=[float(r['zero_point_cm'])+lam0 for r in usable],
        basis_id='H_C2H6:SMITH_Cs:SAM_LAM', allow_subbarrier_extrema=True)
    summary = dict(native_support_A_sqrt_amu=[usable[0]['arc'], usable[-1]['arc']],
        nodes=len(usable), occupation_completion=occupation,
        excluded_native_fields=[dict(arc=r['arc'], reason=r['native_status']) for i,r in enumerate(rows) if not left <= i <= right],
        finite_leads=True, asymptotic_extension_added=False,
        LAM='same frozen TS torsional DVR sector along this finite path')
    return path, np.array(values), rows, summary, files


def harmonic_vtst(rows):
    beta = HC_OVER_KB_CM_K/T
    logs, rotations = [], []
    for row in rows:
        w = row['frequencies_cm']
        if np.any(w <= 0): raise ValueError('nonpositive harmonic transverse mode')
        logs.append(-.5*beta*w.sum()-np.log(-np.expm1(-beta[:, None]*w)).sum(axis=1))
        q = row['xyz']-np.average(row['xyz'], axis=0, weights=MASSES)
        inertia = np.eye(3)*np.einsum('i,ij,ij->', MASSES, q, q)-np.einsum('i,ij,ik->jk', MASSES, q, q)
        sign, det = np.linalg.slogdet(inertia)
        if sign <= 0: raise ValueError('nonpositive rotational inertia')
        rotations.append(.5*det)
    center = next(i for i,r in enumerate(rows) if r['arc'] == 0.)
    rot = np.array(rotations)
    result = canonical_variational_path_flux([r['arc'] for r in rows],
        [float(r['electronic_cm']) for r in rows], logs, temperatures_K=T,
        log_reactant_partition=np.zeros(len(T)),
        log_external_partition_ratio=np.repeat((rot-rot[center])[:, None], len(T), axis=1))
    result['Gamma'] = np.exp(result['log_rates']-result['log_surface_rates'][center])
    return result


def inputs():
    OUT.mkdir(exist_ok=True)
    nf_path = ETHANE/'TS_SAM_normal_form.pickle'
    record = json.loads((ETHANE/'TS_SAM_normal_form.json').read_text())
    if not record['completed']:
        raise ValueError('complete native saddle normal form required')
    nf = pickle.loads(nf_path.read_bytes())
    (shell, states, A, B, C), domain = occupation_domain(nf, 4)
    model = production_model(nf, 0.)
    weights, wl = frozen_measure(model, states, shell, OUT)
    path, values, rows, summary, files = path_inputs(states)
    prep = json.loads((ETHANE/'reference_preparation.json').read_text())
    reactant = json.loads((ETHANE/'reactant_statistics.json').read_text())
    if not reactant['qualified']: raise ValueError('reactant statistics unqualified')
    rotor_cache = OUT/'TS_quantum_rotation.npz'
    if not rotor_cache.exists():
        rotor = quantum_rotor(np.array(prep['TS_xyz_A']), SYMBOLS, MASSES.tolist(), 1, T)
        np.savez_compressed(rotor_cache, energies_cm=rotor['energies_cm'], weights=rotor['weights'])
    rotor = np.load(rotor_cache)
    reactant_field = json.loads((ETHANE/'reactant_SAM_field.json').read_text())
    R0 = reactant_field['vacuum']['zero_point_cm']+prep['reactant_torsion']['ground_energy_cm']
    mu = MASSES[-1]*MASSES[:-1].sum()/MASSES.sum()*atomic_mass
    volume = 1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)
    levels = np.load(ETHANE/'TS_torsion.npz')['levels_cm']
    ground = prep['TS_torsion']['ground_energy_cm']
    if abs(levels[0]-ground) > 1e-7: raise ValueError('torsional ground origin mismatch')
    d = dict(case='H_C2H6', T=T, path=path, allow_endpoint_maximum=True,
        states=states, values=values, A=A, B=B, C=C, keep=np.ones(len(states), bool),
        model=model, maximum=shell, weights=weights, WL=wl, nf=nf,
        energies=R0+np.arange(0., 50000.1, 10.), R0=R0, origin=R0,
        logvolume=volume, logden=np.array(reactant['complete_rovibrational_log_partition']),
        rotation_energy=rotor['energies_cm'], rotation_weights=rotor['weights'],
        extra_spectral_sectors=[dict(label='TS torsional DVR', energies_cm=levels-ground,
            weights=np.full(len(levels), 1/3), ground_included_in_source_cm=ground)],
        reactant_WL_RSE=np.array(reactant['WL_relative_standard_error']),
        output_directory=OUT, wagner=np.zeros((len(states), 5001)), units='cm3 molecule^-1 s^-1')
    return d, rows, summary, files, domain


def run():
    started = time.perf_counter()
    d, rows, summary, fields, domain = inputs()
    print('ethane explicit channels', len(d['states']), 'shell', d['maximum'], 'support', summary['native_support_A_sqrt_amu'], flush=True)
    energy, table, diagnostics = compute_spectra(d)
    table[:, 2] = author_wagner(d, energy, OUT/'author_wagner', table[:, 1])
    raw = complete_statistics(d, energy, table, save_spectra=False)
    cvt = harmonic_vtst(rows); gamma = cvt['Gamma']
    corrected_replicas = raw['replica_rates'][:, 3, :]*gamma
    corrected = corrected_replicas.mean(axis=0)
    controls = {}
    for label, settings in [('energy5', dict(de=5.)), ('spatial8', dict(subdivisions=8)),
                            ('switch_inner', dict(inner=.05)), ('switch_outer', dict(outer=.9))]:
        e, p, diag = compute_spectra(d, only_hybrid=True, **settings)
        values = complete_statistics(d, e, p, save_spectra=False)['rates'][0]
        controls[label] = dict(rates=values, relative_change=values/raw['rates'][3]-1, diagnostics=diag)
    refs = json.loads((ETHANE/'published_reference_rates.json').read_text())
    comparison = []
    for j,t in enumerate(T):
        ids = np.flatnonzero(np.asarray(refs['temperatures_K']) == t)
        for method in ['CVT_LAT', 'RPMD', 'experiment']:
            if method == 'experiment':
                value = refs['experimental_table_entries'].get(str(int(t)))
            else:
                value = refs[method][int(ids[0])] if len(ids) else None
            if value is None: continue
            comparison.append(dict(T_K=float(t), reference=method, reference_rate=value,
                raw_hybrid=raw['rates'][3,j], corrected_hybrid=corrected[j],
                raw_relative_error_percent=100*(raw['rates'][3,j]/value-1),
                corrected_relative_error_percent=100*(corrected[j]/value-1),
                reference_in_interval=bool(corrected[j] <= value <= raw['rates'][3,j])))
    files = [Path(__file__), ETHANE/'TS_SAM_normal_form.pickle', ETHANE/'TS_SAM_normal_form.json',
        ETHANE/'reactant_statistics.json', ETHANE/'reactant_SAM_field.json', ETHANE/'reference_preparation.json',
        ETHANE/'path_chemical.json', ETHANE/'SAM_path_fields.json', ETHANE/'published_reference_rates.json',
        ETHANE/'TS_torsion.npz', ETHANE/'TS_torsion.json', ETHANE/'reactant_torsion.json',
        ETHANE/'TS_actual_auxiliary_control.json', OUT/'frozen_WL_measure.npz', OUT/'TS_quantum_rotation.npz',
        ROOT/'packages/matrix-trinity/src/matrix_trinity/transition_state.py',
        ROOT/'benchmarks/clary_tunneling/freeze_reference_sctst_sct.py',
        ROOT/'benchmarks/clary_tunneling/public_pes/C2H6H-rev2019.f', *fields]
    result = dict(schema='matrix.h_c2h6.complete_kinetics.v1', names=NAMES, temperatures_K=T,
        raw_rates=raw['rates'], raw_replica_rates=raw['replica_rates'], Gamma_harmonic=gamma,
        hybrid_with_VTST=corrected, interval=np.stack([corrected, raw['rates'][3]]),
        interval_is_rigorous_bound=False, units=d['units'], references=refs, comparison=comparison,
        variational=cvt, source_summary=summary, occupation_domain=domain,
        explicit_channels=len(d['states']), occupation_cutoff=d['maximum'],
        tail_fraction=raw['tail_fraction'], combined_WL_RSE=np.hypot(raw['WL_relative_standard_error'],d['reactant_WL_RSE']),
        controls=controls, diagnostics=diagnostics, WL=d['WL'],
        TS_LAM_ground_once_cm=d['extra_spectral_sectors'][0]['ground_included_in_source_cm'],
        reactant_ground_cm=d['R0'], rotation='equilibrium quantum rigid rotor; separable convolution',
        torsion='independent reference DVR; frozen TS spectrum along IRC; symmetry 3 once per side',
        additional_Pollak_shift=False, new_PES_or_QM_or_DVR_observations=0,
        full_dimension_retained=True, absolute_accuracy_qualified=False,
        source_PES='original C2H6H-rev2019.f, not ZAFF', source_DOI='10.1039/D0CP02238A',
        elapsed_seconds=time.perf_counter()-started,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'rates.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    with (OUT/'rates.csv').open('w') as f:
        writer = csv.writer(f); writer.writerow(['T_K', *NAMES, 'Gamma_harmonic', 'hybrid_with_VTST'])
        for j,t in enumerate(T): writer.writerow([t, *raw['rates'][:,j], gamma[j], corrected[j]])
    with (OUT/'reference_comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    print('ETHANE RATES', raw['rates'], 'GAMMA', gamma, 'VTST', corrected, flush=True)
    return result


if __name__ == '__main__': run()
