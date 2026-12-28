"""Same-bath full paired-quartic versus actual P/A ethane saddle rates.

Only the saddle derivative field and its dependent occupation model change.
Reactants, DVR spectra, IRC, WL measure, rotations, switch and energy grids
are common. No PES point, Hessian or gradient is newly acquired.
"""
import hashlib
import csv
import json
import pickle
import time
from pathlib import Path
import numpy as np
from complete_h_c2h6_kinetics import (
    ROOT, OUT, ETHANE, NAMES, inputs, compute_spectra, complete_statistics,
    production_model, author_wagner, serial,
)
from extend_polyatomic_campaign import normal_form


def write_comparison_artifacts(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    temperature = np.asarray(result['temperatures_K'])
    errors = 100*np.asarray(result['pa_relative_error'])
    with (OUT/'full_pa_rate_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['T_K', 'model', 'full_reference_rate_cm3_molecule_s',
                         'PA_rate_cm3_molecule_s', 'PA_relative_error_percent'])
        for i, name in enumerate(NAMES):
            for j, t in enumerate(temperature):
                writer.writerow([t, name, result['full_reference_rates'][i][j],
                                 result['pa_rates'][i][j], errors[i, j]])
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    for name, row in zip(NAMES, errors):
        ax.plot(temperature, row, marker='o', markersize=3.5, label=name)
    ax.axhline(0, color='.6', lw=.7)
    ax.set(xlabel='Temperature / K', ylabel='P/A rate deviation / %',
           title='H + C$_2$H$_6$: same bath, different saddle derivative coverage')
    ax.legend(ncols=2, frameon=False)
    ax.grid(alpha=.15)
    for ext in ['pdf', 'png']:
        fig.savefig(OUT/('full_pa_rate_comparison.'+ext), dpi=180)
    plt.close(fig)


def run():
    start = time.perf_counter()
    stem = 'TS_full_reference_normal_form'
    full_source = ETHANE/'TS_SAM_reference.npz'
    full_nf = ETHANE/(stem+'.pickle')
    metadata = ETHANE/(stem+'.json')
    digest = hashlib.sha256(full_source.read_bytes()).hexdigest()
    if not full_nf.exists() or not metadata.exists():
        record = normal_form(source_field=full_source.name, output_stem=stem)
        if not record['completed']:
            raise ValueError('full-reference saddle normal form failed: '+record['reason'])
    record = json.loads(metadata.read_text())
    if not record['completed'] or record['source_field_sha256'] != digest:
        raise ValueError('full-reference normal form provenance differs')
    d, _, _, _, _ = inputs()
    nf = pickle.loads(full_nf.read_bytes())
    if not np.array_equal(nf.field.signed_frequencies_cm, d['nf'].field.signed_frequencies_cm):
        raise ValueError('full and P/A harmonic mode frames differ')
    models = {i: production_model(nf, i) for i in [-1, 0, 1]}
    A = models[0].energies(d['states'])
    minus, plus = [models[i].energies(d['states']) for i in [-1, 1]]
    B, C = (plus-minus)/2, (plus+minus)/2-A
    if np.any(B <= 0) or np.any(C <= 0):
        raise ValueError('full field does not admit the complete existing P/A occupation bath')
    full = dict(d, nf=nf, model=models[0], A=A, B=B, C=C)
    energy, table, diagnostics = compute_spectra(full)
    table[:, 2] = author_wagner(full, energy, OUT/'full_reference_wagner', table[:, 1])
    stats = complete_statistics(full, energy, table, save_spectra=False)
    baseline_path = OUT/'rates.json'
    baseline = json.loads(baseline_path.read_text())
    pa = np.asarray(baseline['raw_rates'])
    pa_replicas = np.asarray(baseline['raw_replica_rates'])
    if not np.array_equal(baseline['temperatures_K'], d['T']):
        raise ValueError('P/A reference temperature grid differs')
    error = pa/stats['rates']-1
    paired = pa_replicas/stats['replica_rates']-1
    files = [Path(__file__), full_source, full_nf, metadata, baseline_path,
             ETHANE/'TS_actual_auxiliary_field.npz', ETHANE/'TS_actual_auxiliary_control.json',
             ROOT/'benchmarks/clary_tunneling/extend_polyatomic_campaign.py',
             ROOT/'benchmarks/clary_tunneling/complete_h_c2h6_kinetics.py',
             ROOT/'packages/matrix-trinity/src/matrix_trinity/transition_state.py']
    result = dict(schema='matrix.h_c2h6.full_pa_rate_comparison.v1',
        temperatures_K=d['T'], names=NAMES, full_reference_rates=stats['rates'], pa_rates=pa,
        pa_relative_error=error, paired_relative_error=paired,
        paired_relative_error_standard_error=paired.std(axis=0, ddof=1)/np.sqrt(len(paired)),
        full_reference_replica_rates=stats['replica_rates'],
        common_harmonic_VTST=baseline['Gamma_harmonic'],
        same_VTST_factor_cancels_in_relative_error=True,
        complete_common_occupation_shell=d['maximum'], common_explicit_states=len(d['states']),
        common_frozen_WL_measure=True, common_reactant_SAM_LAM_rotations=True,
        common_IRC_and_switch=True, only_TS_derivative_coverage_changes=True,
        full_reference_coverage='full acquired cubic and paired quartic field; four-distinct quartics remain model zeros',
        full_reference_tail_fraction=stats['tail_fraction'],
        full_reference_ground_barrier_cm=float(A[0]), pa_ground_barrier_cm=float(d['A'][0]),
        numerical_diagnostics=diagnostics, source_fields_modified=False,
        new_PES_or_QM_or_DVR_observations=0, elapsed_seconds=time.perf_counter()-start,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'full_pa_rate_comparison.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    write_comparison_artifacts(serial(result))
    print('P/A RATE ERRORS IN PERCENT', 100*error, flush=True)
    print('MAXIMUM HYBRID ERROR', 100*np.max(abs(error[3])), flush=True)
    return result


if __name__ == '__main__': run()
