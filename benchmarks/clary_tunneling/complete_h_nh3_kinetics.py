"""Four NH3 rate models and harmonic VTST on existing molecular inputs.

Reuse native kinetic/statistical owners and the archived author Wagner table.
No electronic, PES or DVR observations are acquired. Source rates are immutable.
"""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from compute_reference_lam_rates import (
    ROOT, DEST, DIRECTORY, SPECS, T, input_data, compute_spectra,
    complete_statistics, serial,
)
from matrix_kinetics.variational_path import canonical_variational_path_flux
from matrix_kinetics.rates import HC_OVER_KB_CM_K

OUT = ROOT/'docs/reports/h_nh3_kinetics_20261025'


def harmonic_variational_factor():
    folder = DEST/'H_NH3/owner_aligned_fields'
    manifest = folder/'fields.json'
    files = [ROOT/r['file'] for r in json.loads(manifest.read_text())['nodes']]
    rows = sorted([dict(np.load(p)) for p in files], key=lambda r: float(r['arc']))
    arc = np.array([float(r['arc']) for r in rows])
    ref = int(np.flatnonzero(arc == 0)[0])
    beta = HC_OVER_KB_CM_K/T
    masses = np.array(SPECS['H_NH3']['masses'])
    logs, rot = [], []
    for row in rows:
        w = row['frequencies_cm']
        if np.any(w <= 0):
            raise ValueError('nonpositive transverse harmonic frequency; no clipping')
        logs.append(-.5*beta*w.sum()-np.log(-np.expm1(-beta[:, None]*w)).sum(axis=1))
        q = row['xyz']-np.average(row['xyz'], axis=0, weights=masses)
        inertia = np.eye(3)*np.einsum('i,ij,ij->', masses, q, q)-np.einsum('i,ij,ik->jk', masses, q, q)
        sign, logdet = np.linalg.slogdet(inertia)
        if sign <= 0:
            raise ValueError('nonpositive nonlinear rotational inertia')
        rot.append(.5*logdet)
    rot = np.array(rot)
    external = np.repeat((rot-rot[ref])[:, None], len(T), axis=1)
    controls = {}
    for label, ext in [('harmonic_SAM_only', np.zeros_like(external)),
                       ('harmonic_SAM_and_geometry_rotation', external)]:
        result = canonical_variational_path_flux(arc, [float(r['electronic_cm']) for r in rows],
            logs, temperatures_K=T, log_reactant_partition=np.zeros(len(T)),
            log_external_partition_ratio=ext)
        relative = result['log_surface_rates']-result['log_surface_rates'][ref]
        controls[label] = dict(Gamma=np.exp(result['log_rates']-result['log_surface_rates'][ref]),
            dividing_surface_arc=result['dividing_surface_arc'], relative_log_flux=relative,
            relative_free_energy_cm=-relative/beta[None, :])
    return controls, arc, files+[manifest]


def run():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    original = DEST/'H_NH3/rates.json'
    source = json.loads(original.read_text())
    source_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    d = input_data('H_NH3')
    if d['extra_spectral_sectors']:
        raise ValueError('NH3 inversion belongs to the reactant denominator, not an added TS LAM')
    energy, table, diagnostics = compute_spectra(d)
    request_path = DEST/'H_NH3/wagner_request.npz'
    request = np.load(request_path)
    for key, value in dict(A=d['A'], B=d['B'], C=d['C'], E=energy,
                           left=d['values'][0], right=d['values'][-1], R0=d['R0']).items():
        if not np.array_equal(request[key], value):
            raise ValueError('archived Wagner inputs differ: '+key)
    done = DEST/'H_NH3/wagner_done.npy'
    if not np.all(np.load(done)):
        raise ValueError('archived author Wagner table is incomplete')
    wagner_path = DEST/'H_NH3/wagner.npy'
    table[:, 2] = np.load(wagner_path)
    fresh = complete_statistics(d, energy, table, save_spectra=False)
    replay = float(np.max(abs(fresh['rates']/np.asarray(source['rates'])-1)))
    if replay > 1e-10:
        raise ValueError('archived rates not reproduced by current owners')
    controls, arc, field_files = harmonic_variational_factor()
    chosen = controls['harmonic_SAM_and_geometry_rotation']
    gamma = chosen['Gamma']
    index = source['names'].index('SCTST+SCT')
    hybrid = fresh['rates'][index]
    corrected_replicas = fresh['replica_rates'][:, index, :]*gamma
    corrected = corrected_replicas.mean(axis=0)
    ref_path = ROOT/'docs/reports/kinetics_independent_references_20261025/references.json'
    references = [r for r in json.loads(ref_path.read_text())['sources'] if r.get('case') == 'H_NH3']
    experiment = dict(id='Ko_Marshall_Fontijn_1990_combined_experimental_fit',
        doi='10.1021/j100367a037', url='https://digital.library.unt.edu/ark:/67531/metadc503262/',
        reference_class='combined experimental correlation, not an exact quantum rate',
        valid_temperature_range_K=[490., 1780.], equation='9.00e-19*(T/K)**2.40*exp(-4991 K/T)',
        temperatures_K=T[T >= 490.], rates=9e-19*T[T >= 490.]**2.4*np.exp(-4991/T[T >= 490.]))
    references.append(experiment)
    comparison = []
    for ref in references:
        for t, k in zip(ref['temperatures_K'], ref['rates']):
            ids = np.flatnonzero(T == t)
            if not len(ids):
                continue
            j = int(ids[0])
            comparison.append(dict(reference=ref['id'], T_K=float(t), reference_rate=float(k),
                raw_hybrid=float(hybrid[j]), harmonic_VTST_hybrid=float(corrected[j]),
                raw_relative_error_percent=100*(hybrid[j]/k-1),
                corrected_relative_error_percent=100*(corrected[j]/k-1),
                reference_in_interval=bool(corrected[j] <= k <= hybrid[j])))
    files = [Path(__file__), original, request_path, wagner_path, done, ref_path,
        DEST/'H_NH3/owner_aligned_fields/normal_form.pickle',
        DEST/'H_NH3/frozen_WL_measure.npz', DIRECTORY/'H_NH3/complete_statistics.json',
        DIRECTORY/'H_NH3/inversion_DVR.json', DIRECTORY/'H_NH3/inversion_DVR.npz',
        DIRECTORY/'H_NH3/quantum_rotation_spectra.npz',
        ROOT/'benchmarks/clary_tunneling/compute_reference_lam_rates.py',
        ROOT/'benchmarks/clary_tunneling/freeze_reference_sctst_sct.py',
        ROOT/'packages/matrix-kinetics/src/matrix_kinetics/variational_path.py', *field_files]
    result = dict(schema='matrix.h_nh3.complete_kinetics.v1', temperatures_K=T,
        names=source['names'], raw_rates=fresh['rates'], raw_replica_rates=fresh['replica_rates'],
        Gamma_harmonic=gamma, hybrid_with_harmonic_VTST=corrected,
        hybrid_with_harmonic_VTST_replicas=corrected_replicas,
        interval=np.stack([corrected, hybrid]), interval_is_rigorous_bound=False,
        units=source['units'], references=references, comparison=comparison,
        variational_controls=controls, arc_A_sqrt_amu=arc,
        original_rate_reproduction_relative_error=replay, transmission_diagnostics=diagnostics,
        retained_channels=fresh['retained_channels'], omitted_channels=fresh['omitted_channels'],
        occupation_cutoff=fresh['occupation_cutoff'], tail_fraction=fresh['tail_fraction'],
        combined_WL_RSE=np.hypot(fresh['WL_relative_standard_error'], d['reactant_WL_RSE']),
        archived_grid_and_switch_controls=source['controls'],
        archived_occupation_completion_control=source['occupation_completion_control'],
        source_PES=source['source_PES'], source_DOI=source['source_DOI'],
        new_PES_or_QM_or_DVR_observations=0, no_multidimensional_propagation=True,
        VTST_factor_applied_only_to='additional column for SCTST+SCT; all four raw comparators unchanged',
        LAM='reactant inversion DVR retained in Q_R and R0 once; no bound inversion assigned to TS',
        rotation='quantum B0 spectra in rates; common classical inertia ratio only in Gamma',
        source_rates_overwritten=False, absolute_accuracy_qualified=False,
        elapsed_seconds=time.perf_counter()-started,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'rates.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    with (OUT/'rates.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['T_K', *source['names'], 'Gamma_harmonic', 'SCTST+SCT_with_VTST'])
        for j, t in enumerate(T):
            writer.writerow([t, *fresh['rates'][:, j], gamma[j], corrected[j]])
    with (OUT/'reference_comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
        writer.writeheader(); writer.writerows(comparison)
    if hashlib.sha256(original.read_bytes()).hexdigest() != source_hash:
        raise ValueError('original rates changed')
    plot(result)
    for j, t in enumerate(T):
        print(t, 'Gamma', gamma[j], 'four raw rates', fresh['rates'][:, j], 'hybrid+VTST', corrected[j], flush=True)
    print('REPLAY', replay, 'SECONDS', result['elapsed_seconds'], flush=True)
    return result


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for name, values in zip(data['names'], data['raw_rates']):
        ax[0].semilogy(1000/T, values, '.-', label=name)
    lo, hi = data['interval']
    ax[0].fill_between(1000/T, lo, hi, color='.75', alpha=.4, label='Hybrid: with/without harmonic VTST')
    ax[0].semilogy(1000/T, lo, '--', color='black', label='SCTST+SCT × Γh')
    for ref in data['references']:
        tt = np.asarray(ref['temperatures_K'])
        label = 'CVT/LAT 2011, same PES' if ref['id'].startswith('HNH3') else 'Experimental fit 1990'
        ax[0].semilogy(1000/tt, ref['rates'], 's', mfc='none', label=label)
    ax[0].set(xlabel='1000/T / K⁻¹', ylabel='k / cm³ molecule⁻¹ s⁻¹', title='H + NH₃ → H₂ + NH₂')
    ax[0].legend(fontsize=6.5)
    for temp in [200, 300, 500, 1000]:
        j = int(np.flatnonzero(T == temp)[0])
        v = data['variational_controls']['harmonic_SAM_and_geometry_rotation']
        ax[1].plot(data['arc_A_sqrt_amu'], v['relative_free_energy_cm'][:, j], '.-', label=f'{temp} K')
    ax[1].axvline(-.05, color='.5', ls=':')
    ax[1].set(xlim=(-.15, .1), ylim=(-300, 260), xlabel='s / Å √amu', ylabel='G(s,T) − G(0,T) / cm⁻¹', title='Harmonic variational bottleneck')
    ax[1].legend(fontsize=8)
    fig.savefig(OUT/'rates_and_bottleneck.pdf'); fig.savefig(OUT/'rates_and_bottleneck.png', dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    run()
