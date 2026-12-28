"""Refit measured LAM interactions with exact native quartics in the fit.

Regularization is selected by grouped training-point cross validation. The
two reused validation points never enter coefficients or model selection.
No local residual interpolant is added to force exact training interpolation.
"""
from pathlib import Path
from math import factorial
import itertools, json, os, sys, hashlib, importlib, argparse
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
import matrix_dvr
matrix_dvr.__path__.insert(0, str(ROOT/'runtime_constrained/matrix_dvr'))
import matrix_dvr.damped_periodic
importlib.reload(matrix_dvr.damped_periodic)
from matrix_dvr.damped_periodic import fit_damped_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders
from matrix_gaussian import read_gaussian_fchk


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote fitting only')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--water-order', type=int, default=0)
    args = parser.parse_args()
    if args.water_order and (args.water_order < 6 or args.water_order % 2):
        raise ValueError('Even periodic water power at least six required')
    src = Path(os.environ['IA_RELAXED_SOURCE'])
    out = src/(f'constrained_LAM_fourier{args.water_order}_refit' if args.water_order else 'constrained_LAM_refit')
    out.mkdir(exist_ok=True)
    plan = json.loads((src/'acquisition_plan.json').read_text())
    native_path = ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz'
    ref = np.load(native_path)
    Eref = float(read_gaussian_fchk(ROOT/'reference.fchk').total_energy_hartree)
    q, E, G, H, held = [], [], [], [], []
    for point in plan['points']:
        z = np.load(src/'transported'/(point['id']+'.npz'))
        step = z['quadratic_stationarity_displacement']
        q.append(z['q_radian'])
        E.append((float(z['energy_hartree'])-Eref)*219474.6313632+.5*z['gradient_cm'][4:]@step)
        G.append(z['gradient_cm'][:4]+z['hessian_cm'][:4, 4:]@step)
        H.append(z['minimum_hessian_cm']); held.append(point['role']=='held_out')
    q, E, G, H, held = np.array(q), np.array(E), np.array(G), np.array(H), np.array(held)
    old = np.load(ROOT/'relaxed_response_refinement/old_minimum_source.npz')
    tq = np.vstack([old['q'], q[~held]])
    te = np.r_[old['energy'], E[~held]]
    tg = np.vstack([old['gradient'], G[~held]])
    th = np.concatenate([old['hessian'], H[~held]])
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    orders = derivative_orders(4)
    y = np.array([te, *tg.T, *[th[:, i, j] for i, j in pairs]])
    scales = np.array([.35, .35, .35, 1.5])
    weights = np.array([np.prod(scales**a)/np.prod([factorial(k) for k in a]) for a in orders])
    if args.water_order:
        powers = np.array([(*h, w) for h in itertools.product(range(5), repeat=3)
            if sum(h) <= 4 for w in range(args.water_order+1)
            if sum(h)+w >= 4 and (sum(h)+w)%2 == 0])
    else:
        powers = np.array([p for p in itertools.product(range(7), repeat=4) if sum(p) in (4, 6)])
    groups = []
    for i in range(len(tq)):
        if np.linalg.norm(tq[i]) < 1e-8 or any(i in group for group in groups):
            continue
        groups.append([j for j in range(len(tq)) if
            min(np.linalg.norm(tq[j]-tq[i]), np.linalg.norm(tq[j]+tq[i])) < 2e-5])
    def fit(mask, ridge):
        return fit_damped_periodic_surface(tq[mask], y[:, mask], ref['reference_H'],
            powers=powers, feature_scales=scales, tail_lengths_radian=[.8, .8, .8, 2.],
            orders=orders, derivative_weights=weights, relative_ridge=ridge,
            envelope_power=4, reference_quartic=ref['minimum_fourth_cm'])
    candidates = []
    grid = np.array(np.meshgrid(*([np.radians([-45, -25, 0, 25, 45])]*3
        +[np.linspace(-np.pi, np.pi, 49)]), indexing='ij')).reshape(4, -1).T
    for ridge in (1e-6, 1e-5, 1e-4, 1e-3):
        errors = []
        for group in groups:
            mask = np.ones(len(tq), bool); mask[group] = False
            surface, _ = fit(mask, ridge)
            prediction = np.array([surface.evaluate(tq[group], a, allow_extrapolation=True) for a in orders])
            errors.extend(((prediction-y[:, group])*weights[:, None]).ravel())
        surface, audit = fit(np.ones(len(tq), bool), ridge)
        prediction = np.array([surface.evaluate(q[held], a, allow_extrapolation=True) for a in orders])
        target = np.array([E[held], *G[held].T, *[H[held, i, j] for i, j in pairs]])
        energies = surface.evaluate(grid, allow_extrapolation=True)
        folder = out/f'ridge_{ridge:g}'; folder.mkdir(exist_ok=True)
        base.save(folder/'minimum.json', surface.to_dict())
        row = dict(ridge=ridge, grouped_training_CV_RMS_cm=float(np.sqrt(np.mean(np.array(errors)**2))),
            reused_validation_energy_errors_cm=(prediction[0]-target[0]),
            reused_validation_gradient_errors_cm_per_rad=(prediction[1:5]-target[1:5]).T,
            reused_validation_Hessian_component_errors_cm_per_rad2=(prediction[5:]-target[5:]).T,
            broad_analytic_grid_minimum_cm=float(energies.min()),
            broad_minimum_angles_degrees=np.degrees(grid[np.argmin(energies)]), fit=audit,
            minimum_file=str(folder/'minimum.json'))
        row['tail_control_pass'] = bool(energies.min() >= min(te.min(), E[~held].min())-20.)
        base.save(folder/'audit.json', row); candidates.append(row)
        print(json.dumps(row, default=lambda a:a.tolist()), flush=True)
    qualified = [row for row in candidates if row['tail_control_pass']]
    selected = min(qualified, key=lambda row:row['grouped_training_CV_RMS_cm']) if qualified else None
    if selected is not None:
        base.save(out/'minimum.json', json.loads(Path(selected['minimum_file']).read_text()))
    report = dict(host=os.uname().nodename, new_QM=0, candidates=candidates,
        water_order=args.water_order, intrinsic_order=4 if args.water_order else 6,
        selection='Grouped training-point cross validation and broad analytic tail control; no validation-point selection',
        reused_validation_points=[p['id'] for p in plan['points'] if p['role']=='held_out'],
        reused_validation_is_new_blind_validation=False, selected=selected,
        protocol_id='dvr-sparse-analytic-fit.v1',
        native_reference_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
        acquisition_plan_sha256=hashlib.sha256((src/'acquisition_plan.json').read_bytes()).hexdigest())
    base.save(out/'selection.json', report)


if __name__ == '__main__':
    main()
