"""Frozen-data functional and finite-support flux controls for the C2 switch.

No electronic/PES evaluation or channel propagation. These finite-support
thermal fluxes are sensitivity controls, not completed molecular rates.
"""
from dataclasses import replace
import json
import time
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from qualify_pas_hch4 import REPORT, BOHR_ANG, serial
from matrix_kinetics.advanced_tunneling import SCTPath, kinetic_scale_cm
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.occupation_selection import select_saddle_occupation_channels
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition, matched_occupation_energies
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff


@njit
def thermal_flux(x, v, energies, weights, beta, origin, scale):
    """Uniform semiclassical transmission; exact action for each linear cell."""
    top = np.max(v)
    floor = max(v[0], v[-1])
    total = np.zeros(len(beta))
    for j in range(len(energies)):
        energy = floor + (top-floor)*energies[j]
        action = 0.
        for i in range(len(x)-1):
            a, b = v[i]-energy, v[i+1]-energy
            if a <= 0 and b <= 0:
                continue
            if a > 0 and b > 0:
                sa, sb = np.sqrt(a), np.sqrt(b)
                piece = (2./3.)*(a+sa*sb+b)/(sa+sb)
            elif a > 0:
                piece = (2./3.)*a*np.sqrt(a)/(a-b)
            else:
                piece = (2./3.)*b*np.sqrt(b)/(b-a)
            action += (x[i+1]-x[i])*piece*scale
        p = np.exp(-2*action)/(1+np.exp(-2*action))
        for k in range(len(beta)):
            total[k] += weights[j]*(top-floor)*(
                p*np.exp(-beta[k]*(energy-origin)) +
                (1-p)*np.exp(-beta[k]*(2*top-energy-origin)))
    for k in range(len(beta)):
        total[k] += np.exp(-beta[k]*(2*top-floor-origin))/beta[k]
    return total


def prepare_channels(temperatures):
    """Load the unchanged, regularized frozen path and selected TS channels."""
    raw = np.load(REPORT/'hch4_invalid_core_flux.npz')
    states = raw['occupation_states']
    select_saddle_occupation_channels(states, raw['B_cm'],
        invalid_channel_policy='omit_nonpositive_saddle_slope')
    keep = raw['B_cm'] > 0
    states = states[keep]
    temperatures = np.asarray(temperatures, float)
    beta = 1.438776877/temperatures
    rows = json.loads((REPORT/'hch4_smith_variational_path.json').read_text())['points']
    s = np.array([r['arc_A_sqrt_amu']/BOHR_ANG for r in rows])
    tangent = np.array([r['tangent'] for r in rows])
    cur = np.gradient(tangent, s, axis=0, edge_order=2)
    cur -= np.sum(cur*tangent, axis=1)[:, None]*tangent
    vectors = np.array([r['vectors'] for r in rows])
    frequencies = np.array([r['frequencies_cm'] for r in rows])
    bc = np.einsum('xij,xi->xj', vectors, cur)
    curvature = np.linalg.norm(bc, axis=1)
    omega = np.sqrt(np.sum(bc*bc*frequencies**2, axis=1)/np.maximum(curvature**2, 1e-30))
    turn = np.sqrt(kinetic_scale_cm()/omega)
    mass = np.exp(np.minimum(-2*curvature*turn-(curvature*turn)**2+
                            np.gradient(turn, s, edge_order=2)**2, 0))
    records = []
    for filename in (REPORT/'complete_hch4_fields').glob('node_*.npz'):
        packet = dict(np.load(filename))
        if 'fundamentals_cm' not in packet:
            continue
        order = linear_sum_assignment(abs(np.diag(packet['hessian'])[:, None]-
                                         packet['frequencies_cm'][None, :]))[1]
        model = HDCPolynomialEnergy(float(packet['electronic_cm']+packet['zero_point_cm']),
            packet['fundamentals_cm'][order], packet['x_matrix_cm'][np.ix_(order, order)])
        cutoff, _ = _certified_polynomial_cutoff(model.fundamentals_cm, model.x_matrix_cm, model.y_tensor_cm, 5)
        matched = matched_occupation_partition(model, inverse_temperatures=beta, max_total_quanta=cutoff)
        records.append((float(packet['arc'])/BOHR_ANG, matched_occupation_energies(model, states, matched)))
    records.sort(key=lambda record: record[0])
    arcs = np.array([r[0] for r in records])
    use = (s >= arcs[0]-1e-8) & (s <= arcs[-1]+1e-8)
    values = PchipInterpolator(arcs, np.array([r[1] for r in records]))(s[use])
    base = SCTPath(s[use], values[:, 0], mass[use], turn[use], curvature[use],
                   'native_regularized_HDC_path', 'HCH4:SMITH:C3v', 'curvilinear_surface', True)
    return raw, keep, states, beta, base, values


def run():
    start = time.perf_counter()
    temperatures = np.array([250., 300., 400., 500., 600., 800., 1000.])
    raw, keep, states, beta, base, values = prepare_channels(temperatures)
    settings = [(.1, .8, 4), (.08, .75, 4), (.12, .85, 4), (.1, .8, 8)]
    nodes, weights = np.polynomial.legendre.leggauss(192)
    nodes = (nodes+1)/2
    weights = weights/2
    totals = []
    for inner, outer, subdivisions in settings:
        total = np.zeros(len(beta))
        for j, (A, B, C) in enumerate(zip(raw['A_cm'][keep], raw['B_cm'][keep], raw['C_cm'][keep])):
            model = SwitchedPathContinuation(replace(base, adiabatic_potential_cm=values[:, j]),
                ActionEquivalentEckartCore(float(A), float(B), float(C)),
                inner_drop_fraction=inner, outer_drop_fraction=outer)
            edges = np.unique(np.r_[model.x, 0., -np.array(model.windows[0]), model.windows[1]])
            grid = np.unique(np.r_[edges[-1],
                (edges[:-1, None]+np.diff(edges)[:, None]*np.arange(subdivisions)/subdivisions).ravel()])
            potential = model.potential(grid)
            if not np.all(np.isfinite(potential)):
                raise ValueError('nonfinite switched channel')
            total += thermal_flux(grid, potential, nodes, weights, beta, 9707.553918584224,
                                  np.sqrt(2/kinetic_scale_cm()))
        totals.append(total)
        print('completed', inner, outer, subdivisions, total.tolist(), flush=True)
    totals = np.array(totals)
    switch_change = totals[1:3]/totals[0]-1
    refinement_change = totals[3]/totals[0]-1
    report = dict(schema='matrix.hch4.switch_controls.v1', temperatures_K=temperatures,
        retained_channels=len(states), omitted_nonpositive_slope_channels=int((~keep).sum()),
        additional_omitted_channels=0, new_electronic_evaluations=0,
        settings=settings, finite_support_thermal_fluxes_cm=totals,
        switch_relative_changes=switch_change,
        spatial_refinement_relative_change=refinement_change,
        switch_sensitivity_budget=.1, spatial_refinement_budget=.01,
        finite_support_switch_control_passed=bool(np.max(abs(switch_change)) <= .1 and
                                                  np.max(abs(refinement_change)) <= .01),
        scope='finite occupation sum and finite path support; no infinite occupation tails or rotation convolution; not molecular rate constants',
        metadata=model.metadata(), elapsed_s=time.perf_counter()-start)
    target = REPORT/'hch4_switch_controls.json'
    target.write_text(json.dumps(serial(report), indent=2)+'\n')
    print(target, flush=True)
    return report


if __name__ == '__main__':
    run()
