"""OH+CH4: frozen TS anharmonic correction, harmonic IRC transport only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from compute_reference_lam_rates import ROOT, DEST, SPECS, input_data
from qualify_pas_hch4 import serial
from matrix_kinetics import rescale_variational_fluxes
from matrix_kinetics.rates import HC_OVER_KB_CM_K
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition


def run():
    d = input_data('OH_CH4')
    beta = HC_OVER_KB_CM_K / d['T']
    manifest = DEST / 'OH_CH4/owner_aligned_fields/fields.json'
    files = [ROOT / r['file'] for r in json.loads(manifest.read_text())['nodes']]
    rows = sorted([dict(np.load(p)) for p in files], key=lambda r: float(r['arc']))
    ref = next(i for i, r in enumerate(rows) if float(r['arc']) == 0.)
    for sign in [-1, 1]:
        last = rows[ref]['vectors']
        for row in sorted([r for r in rows if sign*float(r['arc']) > 0], key=lambda r: abs(float(r['arc']))):
            order = linear_sum_assignment(-abs(last.T @ row['vectors']))[1]
            row['frequencies_cm'] = row['frequencies_cm'][order]
            row['vectors'] = row['vectors'][:, order]
            last = row['vectors']
    w0 = rows[ref]['frequencies_cm']
    nf_w = d['nf'].field.signed_frequencies_cm
    if not np.allclose(w0, nf_w[nf_w > 0], rtol=1e-7, atol=1e-5):
        raise ValueError('TS occupation labels do not match the harmonic IRC frame')
    e0 = float(rows[ref]['electronic_cm'])
    masses = np.asarray(SPECS['OH_CH4']['masses'])
    hlogs, alogs = [], []
    def log_partition(model):
        matched = matched_occupation_partition(model, inverse_temperatures=beta,
                                                max_total_quanta=d['maximum'])
        energy = model.energies(d['states'])
        origin = float(min(energy))
        finite = d['weights'] @ np.exp(-beta[None, :]*(energy[:, None]-origin))
        tail = np.exp(matched['log_partition']+beta*origin)*matched['tail_fraction']
        return np.log(finite+tail[None, :])-beta*origin
    for row in rows:
        w = row['frequencies_cm']
        delta = w-w0
        shift = float(row['electronic_cm'])-e0+.5*delta.sum()
        transported = HDCPolynomialEnergy(d['model'].zero_point_cm+shift,
            d['model'].fundamentals_cm+delta, d['model'].x_matrix_cm,
            d['model'].y_tensor_cm)
        harmonic = HDCPolynomialEnergy(float(row['electronic_cm'])+.5*w.sum(),
                                       w, np.zeros((len(w), len(w))))
        q = row['xyz']-np.average(row['xyz'], axis=0, weights=masses)
        inertia = np.eye(3)*np.einsum('i,ij,ij->', masses, q, q)-np.einsum('i,ij,ik->jk', masses, q, q)
        sign, logdet = np.linalg.slogdet(inertia)
        if sign <= 0:
            raise ValueError('nonpositive rotational inertia')
        # Only frequencies, geometry and electronic energy are read off TS.
        # In particular no off-saddle cubic or quartic field is consumed.
        hlogs.append(log_partition(harmonic)+.5*logdet)
        alogs.append(log_partition(transported)+.5*logdet)
    arc = np.array([float(r['arc']) for r in rows])
    policy = rescale_variational_fluxes(arc, hlogs, alogs, reference_index=ref)
    out = ROOT/'docs/reports/oh_ch4_channel_reweighted_vtst_20261025'
    out.mkdir(exist_ok=True)
    result = dict(temperatures_K=d['T'], harmonic_Gamma=policy['harmonic_ratio'].mean(axis=0),
                  reweighted_Gamma=policy['anharmonic_ratio'].mean(axis=0), policy=policy,
                  off_TS_anharmonic_fields_used=False, new_PES_or_QM_points=0,
                  WL_replicas=len(d['weights']), explicit_states=len(d['states']),
                  tail='complete positive disjoint transported harmonic reservoirs',
                  LAM='frozen TS DVR spectrum cancels; no path-dependent LAM claimed',
                  rotation='common classical geometry-dependent inertia ratio',
                  quantum_rates_modified=False, additional_empirical_multiplier=1.,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in files+[manifest, Path(__file__)]})
    (out/'rescaling.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    print(json.dumps(serial({k: result[k] for k in ['temperatures_K', 'harmonic_Gamma', 'reweighted_Gamma']}), indent=2))
    return result


if __name__ == '__main__':
    run()
