"""Hellmann--Feynman sensitivity to LAM coupling terms in a frozen DVR.

Uses saved full J0/J1 states; no new eigensolve, fit or electronic point.
Derivatives at the complete model are diagnostics, not finite ablation results.
"""
from pathlib import Path
import itertools, json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from frozen_angular_basis import replay_case_basis
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_dvr.periodic_hermite import periodic_surface_from_dict


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote nuclear diagnostic only')
    cfg = json.loads((ROOT/'pilot_config.json').read_text())
    folder = ROOT/'eckart_physical_mean_bath/parent'/cfg['case']
    out = ROOT/'LOCK_LAM_coupling_sensitivity'
    out.mkdir(exist_ok=True)
    request = json.loads((folder/'request.json').read_text())
    fields = np.load(folder/'fields.npz')
    saved = np.load(folder/'Q12_states.npz')
    full = np.load(folder/'LOCK_finite_J/full_J1_checkpoint.npz')
    basis = replay_case_basis(ROOT, request)
    q = fields['q']
    center = np.argmin(np.linalg.norm(q, axis=1))
    weighted = orthonormalize_physical_measure(basis['values'], basis['momenta'],
        np.exp(fields['volume']-fields['volume'][center]))
    C = saved['active_expansion']
    u = weighted['values']@C
    p = (weighted['momenta'].reshape(-1, C.shape[0])@C).reshape(len(q), 4, C.shape[1])
    psi = saved['vectors'][:, 0].reshape(C.shape[1], -1)
    rv = full['vectors'].reshape(C.shape[1], psi.shape[1]*3, 3)
    density_file = out/'saved_state_densities.npz'
    if density_file.exists():
        z = np.load(density_file); rho, delta = z['rho'], z['delta']
    else:
        rho = np.empty(len(q)); delta = np.empty((len(q), 3))
        for start in range(0, len(q), 2000):
            stop = min(start+2000, len(q)); grid = u[start:stop]
            ground = grid@psi
            rho[start:stop] = np.sum(abs(ground)**2, axis=1)
            wave = (grid@rv.reshape(C.shape[1], -1)).reshape(stop-start, -1, 3)
            delta[start:stop] = np.sum(abs(wave)**2, axis=1)-rho[start:stop, None]
        np.savez_compressed(density_file, rho=rho, delta=delta)
    norm = rho.sum(); rv_norm = delta.sum(axis=0)+norm
    if abs(norm-1) > 1e-7 or abs(rv_norm-1).max() > 1e-7:
        raise ValueError('Saved J0/J1 densities are not normalized in this measure')
    minimum = periodic_surface_from_dict(json.loads((ROOT/request['minimum_surface_file']).read_text()))
    def values(axes):
        key = 'axes_'+''.join(str(a) for a in axes)+'.npy'
        if (out/key).exists():
            return np.load(out/key)
        points = np.zeros_like(q); points[:, axes] = q[:, axes]
        result = np.concatenate([minimum.evaluate(points[i:i+2000], allow_extrapolation=True)
                                 for i in range(0, len(points), 2000)])
        np.save(out/key, result)
        return result
    V0 = float(minimum.evaluate(np.zeros((1, 4)), allow_extrapolation=True)[0])
    singles = [values((a,))-V0 for a in range(4)]
    pairs = list(itertools.combinations(range(4), 2))
    components = {}
    for a, b in pairs:
        components[f'potential_pair_{a}_{b}'] = values((a, b))-singles[a]-singles[b]-V0
    whole = values((0, 1, 2, 3))
    components['potential_three_and_four_coordinate'] = (
        whole-V0-sum(singles)-sum(components.values()))
    components['potential_water_vs_all_H'] = whole-values((0, 1, 2))-singles[3]
    def abc(gaps):
        lo, mid, hi = np.asarray(gaps)
        return np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi])/2
    rows = []
    for name, field in components.items():
        derivative = delta.T@field*29979.2458
        rows.append(dict(term=name, ground_mean_cm=float(rho@field),
            derivative_ABC_MHz_per_lambda=abc(derivative)))
    for a, b in pairs:
        # Exact cross term in the same weak kinetic form as the DVR owner.
        A = .5*p[:, a].conj().T@(fields['G'][:, a, b, None]*p[:, b])
        A += A.conj().T
        zero = np.vdot(psi, A@psi).real
        derivatives = [np.vdot(rv[:, :, k], A@rv[:, :, k]).real-zero for k in range(3)]
        rows.append(dict(term=f'vibrational_kinetic_pair_{a}_{b}',
            ground_mean_cm=float(zero),
            derivative_ABC_MHz_per_lambda=abc(np.array(derivatives)*29979.2458)))
    report = dict(host=os.uname().nodename, case=cfg['case'], new_QM=0,
        coordinate_labels=['NH_syn', 'NH_anti', 'HCO', 'water'],
        J0_normalization=float(norm), J1_normalizations=rv_norm,
        lambda_definition='Multiplier of the named vibrational operator; derivative at lambda=1',
        scope='Other metric and matched fast-space rotational coefficients frozen; no terms removed in an adopted model',
        caveat='First-order derivative does not equal the result of deleting a finite coupling',
        rows=rows)
    base.save(out/'sensitivity_report.json', report)
    print(json.dumps(report, default=lambda a:a.tolist(), indent=2), flush=True)


if __name__ == '__main__':
    main()
