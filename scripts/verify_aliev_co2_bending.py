#!/usr/bin/env python3
"""Compare the leading quartic bending correction of linear 12C16O2."""
from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path
import socket

import mpmath as mp
from matrix_rovib.centrifugal_algebra import centrifugal_coefficients_from_ladders
from matrix_trinity.occupation_operators import ladder_polynomial_from_qp


def molecular_field():
    # Csaszar, J. Phys. Chem. 96, 7898 (1992), Table III, stationary TZ2P SCF.
    # Internal derivatives in aJ, angstrom, and radian.
    frr, frp, ftt, frrr, frrp, frtt, frrrr, frrrp, frrpp, frrtt, frptt = map(
        mp.mpf, ("19.067", "2.342", ".977", "-138.6", "-2.917", "-1.232",
                 "750.1", "4.125", "10.086", ".066", "3.047")
    )
    re, mo, mc = map(mp.mpf, ("1.1349", "15.99491461957", "12"))
    # hbar^2/(hc u Å²) and 1 aJ/(hc), both in cm^-1.
    h, speed, amu = map(mp.mpf, ("6.62607015e-34", "299792458", "1.66053906660e-27"))
    kinetic = h / (4 * mp.pi**2 * speed * amu * mp.mpf("1e-18"))
    aj = mp.mpf("1e-20") / (h * speed)
    mass_stretch = 2 * mo
    mass_jacobi = mc * mass_stretch / (mc + mass_stretch)
    inertia = mass_stretch * re**2
    b = kinetic / (2 * inertia)

    def diagonal_stretch(delta):
        return aj * ((frr + frp)*delta**2 + (frrr/3 + frrp)*delta**3
                     + (frrrr/12 + frrrp/3 + frrpp/4)*delta**4)

    def ka(delta):
        return 2*aj/mass_jacobi * (frr-frp + (frrr-frrp)*delta
                                  + (frrrr-frrpp)*delta**2/2)

    def kt(delta):
        length = re + delta
        return (mp.diff(diagonal_stretch, delta)/length + 4*aj/length**2 *
                (ftt + 2*frtt*delta + (frrtt+frptt)*delta**2)) / mass_jacobi

    ws = mp.sqrt(kinetic*mp.diff(diagonal_stretch, 0, 2)/mass_stretch)
    wa, wt = (mp.sqrt(kinetic*k(0)) for k in (ka, kt))
    bs = mp.sqrt(kinetic/(ws*mass_stretch))
    return {
        "frequencies": (ws, wa, wt), "b": b, "d": bs/re, "bond_angstrom": re,
        "sss": bs**3*mp.diff(diagonal_stretch, 0, 3),
        "ssss": bs**4*mp.diff(diagonal_stretch, 0, 4),
        "saa": bs*mp.diff(ka, 0)*kinetic/wa,
        "ssaa": bs**2*mp.diff(ka, 0, 2)*kinetic/wa,
        "stt": bs*mp.diff(kt, 0)*kinetic/wt,
        "sstt": bs**2*mp.diff(kt, 0, 2)*kinetic/wt,
        "ka": ka, "kt": kt, "kinetic": kinetic,
        "diagonal_stretch": diagonal_stretch,
    }


def oscillator_trace(field, coriolis):
    ws, wa, wt = map(float, field["frequencies"])
    b, d = float(field["b"]), float(field["d"])
    s, a, x, y = (("q", i) for i in range(4))
    pa, py = ("p", 1), ("p", 3)
    vertices = []

    def add(order, count, terms):
        op = ladder_polynomial_from_qp(4, terms, coordinate_id="linear-co2-jacobi")
        vertices.append((order, (0,)*count, op))

    add(1, 0, [(float(field["sss"])/6, (s,)*3),
               (float(field["saa"])/2, (s, a, a)),
               *[(float(field["stt"])/2, (s, t, t)) for t in (x, y)]])
    add(2, 0, [(float(field["ssss"])/24, (s,)*4),
               (float(field["ssaa"])/4, (s, s, a, a)),
               *[(float(field["sstt"])/4, (s, s, t, t)) for t in (x, y)]])
    for k in range(1, 4):
        add(k, 2, [(b*(-d)**k*(k+1), (s,)*k)])
    if coriolis:
        for k in range(2):
            g = 2*b*(-d)**k*(k+1)
            add(k+1, 1, [(-g*(wa/wt)**.5, (s,)*k+(y, pa)),
                          (g*(wt/wa)**.5, (s,)*k+(a, py))])

    targets = ((0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    ground, along, across = [
        centrifugal_coefficients_from_ladders(
            (ws, wa, wt, wt), target, vertices, taylor_order=4, angular_order=4,
            maximum_contractions=5_000_000,
        ).get((4, (0,)*4), 0.).real
        for target in targets
    ]
    return {"centroid": (along+across)/2-ground,
            "parallel_to_rotation_axis": along-ground,
            "perpendicular_to_rotation_axis": across-ground}


def frequency_trace(field, coriolis):
    """Numerical Taylor extraction from the full local mixed frequencies."""
    b, re = field["b"], field["bond_angstrom"]
    potential, kinetic, ka, kt = (field[key] for key in
                                 ("diagonal_stretch", "kinetic", "ka", "kt"))

    def frequency(x):
        def torque_balance(delta):
            return mp.diff(potential, delta) - 2*b*x/re/(1+delta/re)**3

        delta = mp.findroot(torque_balance, 0)
        bs, aa = kinetic*kt(delta), kinetic*ka(delta)
        g2 = (4*b**2*x/(1+delta/re)**4) if coriolis else 0
        trace = aa+bs+2*g2
        determinant = (aa-g2)*(bs-g2)
        lower = (trace-mp.sqrt(trace**2-4*determinant))/2
        return (mp.sqrt(bs)+mp.sqrt(lower))/2

    steps = [mp.mpf(i) for i in (4, 2, 1)]
    return [(-frequency(2*h)+16*frequency(h)-30*frequency(0)
             +16*frequency(-h)-frequency(-2*h))/(24*h**2) for h in steps]


def aliev_printed(field):
    """Use the English Eq. (3), with an index swap in Eq. (8) for U_tt."""
    ws, wa, wt = field["frequencies"]
    b, d = field["b"], field["d"]
    c = 2*b*d/ws
    dj = ws*c**2/2
    r = 4*ws*c*(dj/b-b**2/ws**2) + field["sss"]*c**2/2
    du = wt**2-wa**2
    rtt, raa = field["stt"]*c/2, field["saa"]*c/2
    x_upper = 2*b*mp.sqrt(wt*wa)/du
    x_lower = b*(wt**2+wa**2)/(mp.sqrt(wt*wa)*du)
    f_a_upper, f_t_upper = -2*b*b*wa/du, 2*b*b*wt/du
    f_a_lower = raa-b*b*(wa**2+wt**2)/(wa*du)
    f_t_lower = rtt+b*b*(wa**2+wt**2)/(wt*du)
    u_same = rtt/(8*wt)+b*b/(4*wa*wt)
    # Reversing both the Coriolis indices and the frequency denominator
    # leaves the X coefficients unchanged.
    return {
        "quartic_force": field["sstt"]*c*c/4,
        "bare_coriolis_product": b*wt/wa,
        "second_stretch_displacement": -field["stt"]*r/(2*ws),
        "rotation_derivative": -4*b*ws*c*c*(3*wt**2+wa**2)/(wt*du),
        "stretch_quadratic": 4*(x_lower*x_lower*f_a_upper+x_upper*x_upper*f_a_lower),
        "bend_quadratic": -4*x_lower*x_upper*(f_t_lower+f_t_upper),
        "pair_curvature": -32*wt*u_same*u_same,
    }


def corrected_aliev_specialization(field, printed):
    """CO2 form of Eq. (3) with both bending contractions evaluated."""
    ws, _, wt = field["frequencies"]
    b, d = field["b"], field["d"]
    c = 2*b*d/ws
    u_parallel = field["stt"]*c/(16*wt)
    u_perpendicular = u_parallel-b*b/(4*wt*wt)
    return {
        "quartic_force": printed["quartic_force"],
        "displaced_coriolis_square": mp.mpf(0),
        "second_stretch_displacement": printed["second_stretch_displacement"],
        "rotation_derivative": printed["rotation_derivative"]/2,
        "stretch_quadratic": printed["stretch_quadratic"]/2,
        "bend_quadratic": printed["bend_quadratic"]/2,
        "pair_curvature": -16*wt*(u_parallel**2+u_perpendicular**2),
    }


def analytic_trace(field):
    """Closed X^2 coefficient from the quadratic Jacobi Hamiltonian."""
    ws, wa, wt = field["frequencies"]
    b, d = field["b"], field["d"]
    c = 2*b*d/ws
    dj = ws*c**2/2
    r = 6*b*d**2*c + field["sss"]*c*c/2
    t, a = wt**2, wa**2
    t1, a1 = wt*field["stt"]*c, wa*field["saa"]*c
    t2 = wt*(field["sstt"]*c*c/2-field["stt"]*r/ws)
    f = (3*t+a)/(t-a)
    f1 = 4*(t*a1-a*t1)/(t-a)**2
    g = -(f-1)**2/(t-a)
    h1, h2 = 4*b*b, -16*b*dj
    return {
        "centrifugal_displacement": t2/(2*wt)-t1*t1/(8*wt**3),
        "coriolis_rotation_derivative": h2*f/(4*wt),
        "coriolis_force_derivatives": h1*(f1/(4*wt)-f*t1/(8*wt**3)),
        "four_coriolis_vertices": h1*h1*(g/(4*wt)-f*f/(16*wt**3)),
    }


def watson_contact_terms(field):
    """Sequential quadratic contacts in the linear Hamiltonian, through J^4."""
    ws, wa, wt = field["frequencies"]
    b, d = field["b"], field["d"]
    c = 2*b*d/ws
    dj = ws*c**2/2
    r = 6*b*d**2*c + field["sss"]*c*c/2
    da, dt = field["saa"]*c, field["stt"]*c

    # Hessians in (q_t, q_a, p_t, p_a) for the Coriolis-active plane.
    omega = mp.matrix([[0, 0, 1, 0], [0, 0, 0, 1],
                       [-1, 0, 0, 0], [0, -1, 0, 0]])
    first = mp.zeros(4)
    first[0, 3] = first[3, 0] = -2*b*mp.sqrt(wa/wt)
    first[1, 2] = first[2, 1] = 2*b*mp.sqrt(wt/wa)
    second = mp.diag([dt, da, 0, 0])
    generator = mp.zeros(4)
    delta = wa**2-wt**2
    generator[0, 1] = generator[1, 0] = 2*b*(wa**2+wt**2)/(mp.sqrt(wa*wt)*delta)
    generator[2, 3] = generator[3, 2] = 4*b*mp.sqrt(wa*wt)/delta

    def contact(hessian):
        return generator*omega*hessian - hessian*omega*generator

    def half_trace(hessian):
        return (hessian[0, 0]+hessian[2, 2])/4

    h0 = mp.diag([wt, wa, wt, wa])
    if mp.norm(contact(h0)+first) > mp.mpf("1e-55"):
        raise ArithmeticError("First Watson contact fails its homological equation")
    second_commutator = contact(first)
    f = second + second_commutator/4
    mixed_stretch = mp.diag([0, f[1, 1], 0, f[3, 3]])
    mixed_bend = mp.diag([f[0, 0], 0, f[2, 2], 0])
    h2_after_first = second+second_commutator/2
    squeeze_active = (h2_after_first[0, 0]-h2_after_first[2, 2])/2
    squeeze_inactive = dt/2
    return {
        "quartic_force": field["sstt"]*c*c/4,
        "displaced_coriolis_square": mp.mpf(0),
        "second_stretch_displacement": -field["stt"]*r/(2*ws),
        "rotation_derivative": half_trace(contact(-2*dj/b*first)),
        "stretch_quadratic": half_trace(contact(contact(mixed_stretch)))/2,
        "bend_quadratic": half_trace(contact(contact(mixed_bend)))/2,
        "pair_curvature": -(squeeze_active**2+squeeze_inactive**2)/(4*wt),
    }


def main(output):
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Run numerical benchmark on Oracle")
    mp.mp.dps = 62
    field = molecular_field()
    trace = oscillator_trace(field, True)
    trace_without = oscillator_trace(field, False)
    spectral = frequency_trace(field, True)
    spectral_without = frequency_trace(field, False)
    terms = aliev_printed(field)
    analytic = analytic_trace(field)
    contacts = watson_contact_terms(field)
    corrected = corrected_aliev_specialization(field, terms)
    for key, value in contacts.items():
        if abs(value-corrected[key]) > mp.mpf("1e-55"):
            raise ArithmeticError(f"Corrected Aliev term differs from the Watson contact: {key}")
    correction = {key: value-terms[key] for key, value in corrected.items()
                  if key in terms}
    details = {
        "molecule": "12C16O2", "units": "cm^-1",
        "field": {key: float(field[key]) for key in ("bond_angstrom", "b", "sss", "saa", "stt", "sstt")},
        "frequencies_parallel_parallel_perpendicular": list(map(float, field["frequencies"])),
        "oscillator_trace_and_branches": trace,
        "oscillator_trace_and_branches_without_coriolis": trace_without,
        "frequency_trace_steps_4_2_1": list(map(float, spectral)),
        "frequency_trace_without_coriolis_steps_4_2_1": list(map(float, spectral_without)),
        "aliev_eq3_terms": {key: float(value) for key, value in terms.items()},
        "aliev_eq3_printed": float(sum(terms.values())),
        "aliev_eq3_pair_evaluation": "An index-swapped Eq. (8) for U_tt in the printed comparison; Eq. (8) explicitly gives U_nn'.",
        "aliev_eq3_without_bare_product": float(sum(value for key, value in terms.items()
                                                  if key != "bare_coriolis_product")),
        "jacobi_closed_terms": {key: float(value) for key, value in analytic.items()},
        "jacobi_closed_total": float(sum(analytic.values())),
        "watson_sequential_contact_terms": {key: float(value) for key, value in contacts.items()},
        "watson_sequential_contact_total": float(sum(contacts.values())),
        "corrected_aliev_total": float(sum(corrected.values())),
        "residual_from_printed_after_restoring_displacement_factors": float(sum(correction.values())),
        "corrected_minus_printed_common_terms": {key: float(value) for key, value in correction.items()},
    }
    output.write_text(json.dumps(details, indent=2)+"\n")
    print(json.dumps(details, indent=2))
    for value in (*spectral, sum(analytic.values()), sum(contacts.values())):
        if not isclose(trace["centroid"], value, rel_tol=1e-11, abs_tol=1e-21):
            raise ArithmeticError("Coriolis-inclusive oscillator and Jacobi results differ")
    for value in (*spectral_without, analytic["centrifugal_displacement"]):
        if not isclose(trace_without["centroid"], value, rel_tol=1e-11, abs_tol=1e-21):
            raise ArithmeticError("Coriolis-free oscillator and Jacobi results differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
