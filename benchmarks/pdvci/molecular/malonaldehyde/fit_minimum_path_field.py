"""Curvilinear ESALC-I path-tube fit on the published malonaldehyde PES."""

from __future__ import annotations

import argparse
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline, CubicSpline, PPoly, PchipInterpolator
from scipy.linalg import null_space

from decompose_high_level_bath_zpe import BOHR_ANGSTROM, MASSES
from minimum_quartic_dvr import DATA, PublishedPES, saddle_modes
from symmetric_qim_dvr import HARTREE_TO_CM
from matrix_gf import gf_from_cartesian_hessian_and_gic_b_matrix
from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
from matrix_smith.evaluation import evaluate_gic_values

DEFINITION = Path(__file__).resolve().parent / "results/minimum.sonic.xyzin"


def b_matrix(definition, selected, xyz):
    return np.asarray(build_gic_b_matrix(
        definition, coordinates_angstrom=xyz).rows)[selected]


def internal_jet(pes, definition, selected, xyz, mode_map, basis, reference, e0):
    energy, gradient_bohr, hessian_bohr = pes.evaluate(
        xyz, hessian=True, with_gradient=True)
    b = b_matrix(definition, selected, xyz)
    minv = 1 / np.repeat(MASSES, 3)
    inverse = (minv[:, None] * b.T) @ np.linalg.inv((b * minv) @ b.T)
    tangent = inverse @ mode_map
    gradient_ang = gradient_bohr / BOHR_ANGSTROM
    gradient = tangent.T @ gradient_ang
    hessian = tangent.T @ hessian_bohr @ tangent / BOHR_ANGSTROM**2
    projected_gradient = gradient_ang @ inverse
    correction = np.empty_like(hessian)
    for j in range(15):
        step = (1e-4 * tangent[:, j]).reshape(xyz.shape)
        bprime = (b_matrix(definition, selected, xyz + step)
                  - b_matrix(definition, selected, xyz - step)) / 2e-4
        correction[j] = -projected_gradient @ bprime @ tangent
    hessian += (correction + correction.T) / 2
    values = evaluate_gic_values(definition, coordinates_angstrom=xyz)[selected]
    coordinate = np.linalg.solve(mode_map, values - reference)
    return (float((energy - e0) * HARTREE_TO_CM),
            basis.T @ coordinate, basis.T @ gradient * HARTREE_TO_CM,
            basis.T @ hessian @ basis * HARTREE_TO_CM)


def fit_path(points):
    t = np.array([p[1][0] for p in points])
    y = np.array([p[1][1:] for p in points])
    energy = np.array([p[0] for p in points])
    gradient = np.array([p[2] for p in points])
    hessian = np.array([p[3] for p in points])
    if not np.all(np.diff(t) > 0):
        raise ValueError("nonmonotone ESALC-I transfer coordinate")
    path = PchipInterpolator(t, y, axis=0)
    yp, ypp = path.derivative()(t), path.derivative(2)(t)
    g0, k0 = gradient[:, 1:], hessian[:, 1:, 1:]
    gp = hessian[:, 0, 1:] + np.einsum("nij,nj->ni", k0, yp)
    g = CubicHermiteSpline(t, g0, gp, axis=0)
    k = CubicSpline(t, k0, axis=0)
    ep = gradient[:, 0] + np.einsum("ni,ni->n", g0, yp)
    epp = (hessian[:, 0, 0] + 2 * np.einsum("ni,ni->n", gp, yp)
           + np.einsum("ni,ni->n", g0, ypp)
           - np.einsum("ni,nij,nj->n", yp, k0, yp))
    u = BPoly.from_derivatives(t, [[energy[i], ep[i], epp[i]]
                                    for i in range(len(t))])
    return path, g, k, u


def predict(model, coordinates):
    path, g, k, u = model[:4]
    t = float(coordinates[0])
    delta = coordinates[1:] - path(t)
    yp = path.derivative()(t)
    gradient = np.empty(15)
    gradient[1:] = g(t) + k(t) @ delta
    gradient[0] = (u.derivative()(t) + g.derivative()(t) @ delta
                   - g(t) @ yp + 0.5 * delta @ k.derivative()(t) @ delta
                   - delta @ k(t) @ yp)
    energy = u(t) + g(t) @ delta + 0.5 * delta @ k(t) @ delta
    if len(model) == 6:
        cubic, quartic = model[4:]
        energy += np.dot(cubic(t), delta**3) / 6
        energy += np.dot(quartic(t), delta**4) / 24
        gradient[1:] += cubic(t) * delta**2 / 2 + quartic(t) * delta**3 / 6
        gradient[0] += (np.dot(cubic.derivative()(t), delta**3) / 6
                        + np.dot(quartic.derivative()(t), delta**4) / 24
                        - np.dot(cubic(t) * delta**2 / 2
                                 + quartic(t) * delta**3 / 6, yp))
    if len(model) == 8:
        cubic, quartic = model[4:6]
        energy += np.dot(cubic(t), delta**3) / 6
        energy += np.dot(quartic(t), delta**4) / 24
        gradient[1:] += cubic(t) * delta**2 / 2 + quartic(t) * delta**3 / 6
        gradient[0] += (np.dot(cubic.derivative()(t), delta**3) / 6
                        + np.dot(quartic.derivative()(t), delta**4) / 24
                        - np.dot(cubic(t) * delta**2 / 2
                                 + quartic(t) * delta**3 / 6, yp))
        local, spatial_metric = model[6:]
        local_energy = 0.0
        local_gradient = np.zeros(15)
        for order, tensor in enumerate(local, start=2):
            local_energy += np.einsum(
                "abcdefghijklmnopqrstuvwxyz"[:order] + "," +
                ",".join("abcdefghijklmnopqrstuvwxyz"[i]
                         for i in range(order)) + "->",
                tensor, *([coordinates] * order), optimize=True) / factorial(order)
            local_gradient += np.einsum(
                "abcdefghijklmnopqrstuvwxyz"[:order] + "," +
                ",".join("abcdefghijklmnopqrstuvwxyz"[i]
                         for i in range(1, order)) + "->a",
                tensor, *([coordinates] * (order - 1)), optimize=True
            ) / factorial(order - 1)
        radius_sq = coordinates @ spatial_metric @ coordinates
        sigma = 0.02
        weight = np.exp(-(radius_sq / sigma**2)**3)
        weight_gradient = (-6 * radius_sq**2 / sigma**6 * weight
                           * (spatial_metric @ coordinates))
        gradient = (weight * local_gradient + (1 - weight) * gradient
                    + weight_gradient * (local_energy - energy))
        energy = weight * local_energy + (1 - weight) * energy
    return float(energy), gradient, k(t), float(np.linalg.norm(delta))


def fit_transverse_anharmonicity(pes, definition, selected, mode_map,
                                basis, reference, e0, model, training_items):
    minv = 1 / np.repeat(MASSES, 3)
    cubic, quartic = [], []
    for (energy, coordinate, _, _), xyz in training_items:
        b = b_matrix(definition, selected, xyz)
        tangent = ((minv[:, None] * b.T)
                   @ np.linalg.inv((b * minv) @ b.T) @ mode_map @ basis)
        c3, c4 = np.zeros(14), np.zeros(14)
        for mode in range(1, 15):
            unit = 0.02 / np.linalg.norm(tangent[:, mode])
            design, residual = [], []
            for displacement in (-2 * unit, -unit, unit, 2 * unit):
                shifted_xyz = xyz + (displacement * tangent[:, mode]).reshape(9, 3)
                values = evaluate_gic_values(
                    definition, coordinates_angstrom=shifted_xyz)[selected]
                shifted = basis.T @ np.linalg.solve(mode_map, values - reference)
                delta = shifted[1 + mode - 1] - model[0](shifted[0])[mode - 1]
                design.append([delta**3 / 6, delta**4 / 24])
                residual.append((pes.evaluate(shifted_xyz) - e0) * HARTREE_TO_CM
                                - predict(model, shifted)[0])
            c3[mode - 1], c4[mode - 1] = np.linalg.lstsq(
                np.asarray(design), np.asarray(residual), rcond=None)[0]
        cubic.append(c3)
        quartic.append(c4)
    t = np.array([jet[1][0] for jet, _ in training_items])
    return (*model, CubicSpline(t, np.asarray(cubic), axis=0),
            CubicSpline(t, np.asarray(quartic), axis=0))


def load_field(path):
    """Reload the numerical field without re-evaluating the published PES."""
    with np.load(path) as data:
        splines = [PPoly(data[f"{name}_c"], data[f"{name}_x"], extrapolate=False)
                   for name in ("path", "gradient", "hessian")]
        splines.append(BPoly(data["energy_c"], data["energy_x"], extrapolate=False))
        splines.extend(PPoly(data[f"{name}_c"], data[f"{name}_x"], extrapolate=False)
                       for name in ("cubic", "quartic"))
        splines.extend((tuple(data[f"f{order}"] for order in (2, 3, 4)),
                        data["spatial_metric"]))
    return tuple(splines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pes = PublishedPES(args.library)
    _, minimum, _, _ = saddle_modes(pes)
    definition = read_gic_definition_from_xyzin(DEFINITION)
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    if len(selected) != 15:
        raise ValueError("expected 15 in-plane ESALC-I coordinates")
    _, h0 = pes.evaluate(minimum, hessian=True)
    gf = gf_from_cartesian_hessian_and_gic_b_matrix(
        h0, b_matrix(definition, selected, minimum), MASSES,
        gic_labels=tuple(definition.gics[i].name for i in selected))
    mode_map = gf.modes_internal
    reference = evaluate_gic_values(definition, coordinates_angstrom=minimum)[selected]
    records = json.loads((DATA / "relaxed_qim_1d.json").read_text())["records"]
    records = [r for r in records if r["q"] <= 0.9000001]
    internal = [np.linalg.solve(mode_map,
        evaluate_gic_values(definition,
            coordinates_angstrom=np.asarray(r["xyz_angstrom"]))[selected] - reference)
        for r in records]
    direction = internal[9] - internal[7]
    direction /= np.linalg.norm(direction)
    basis = np.column_stack((direction, null_space(direction[None, :])))
    e0 = pes.evaluate(minimum)
    q_values = np.asarray([r["q"] for r in records])
    xyz_values = np.asarray([r["xyz_angstrom"] for r in records])
    geometry_path = PchipInterpolator(q_values, xyz_values, axis=0)
    dense_q = np.linspace(0.0, 0.9, 37)
    dense_xyz = geometry_path(dense_q)
    rows = [(i, r["q"], internal_jet(pes, definition, selected,
             np.asarray(xyz), mode_map, basis, reference, e0))
            for i, (r, xyz) in enumerate(zip(
                ({"q": float(q)} for q in dense_q), dense_xyz, strict=True))]
    minimum_jet = internal_jet(pes, definition, selected, minimum,
                               mode_map, basis, reference, e0)
    training_items = sorted(
        [(jet, np.asarray(xyz)) for (i, _, jet), xyz in zip(
            rows, dense_xyz, strict=True) if i != 16]
        + [(minimum_jet, minimum)], key=lambda item: item[0][1][0])
    training = [item[0] for item in training_items]
    midpoints = (dense_q[:-1] + dense_q[1:]) / 2
    holdout = [(float(q), internal_jet(pes, definition, selected,
                np.asarray(geometry_path(q)), mode_map, basis, reference, e0))
               for q in midpoints]
    holdout.append((float(dense_q[16]), rows[16][2]))
    model = fit_transverse_anharmonicity(
        pes, definition, selected, mode_map, basis, reference, e0,
        fit_path(training), training_items)
    from esalci_local_quartic import local_force_field
    local, local_steps, local_points = local_force_field(
        pes, definition, selected, minimum, mode_map, basis, reference, e0)
    minv = 1 / np.repeat(MASSES, 3)
    b0 = b_matrix(definition, selected, minimum)
    tangent0 = ((minv[:, None] * b0.T)
                @ np.linalg.inv((b0 * minv) @ b0.T) @ mode_map @ basis)
    model = (*model, local, tangent0.T @ tangent0)
    names = ("path", "gradient", "hessian", "energy", "cubic", "quartic")
    splines = {f"{name}_{key}": np.asarray(getattr(item, key))
               for name, item in zip(names, model[:6], strict=True)
               for key in ("c", "x")}
    np.savez_compressed(args.output.with_suffix(".npz"),
                        **splines, f2=local[0], f3=local[1], f4=local[2],
                        finite_difference_steps=local_steps,
                        spatial_metric=tangent0.T @ tangent0,
                        mode_map=mode_map, basis=basis,
                        reference_values=reference,
                        minimum_geometry_angstrom=minimum)
    restored = load_field(args.output.with_suffix(".npz"))
    roundtrip_error = max(abs(predict(restored, jet[1])[0]
                              - predict(model, jet[1])[0])
                          for _, jet in holdout)
    errors = []
    transverse_errors = []
    for q, (energy, coordinate, gradient, hessian) in holdout:
        pe, pg, pk, py = predict(model, coordinate)
        errors.append({"q_ts": q, "energy_cm": pe - energy,
                       "gradient_max_cm": float(np.max(abs(pg - gradient))),
                       "transverse_hessian_max_cm": float(np.max(abs(
                           pk - hessian[1:, 1:]))),
                       "path_coordinate_norm": py})
        xyz = np.asarray(geometry_path(q))
        b = b_matrix(definition, selected, xyz)
        minv = 1 / np.repeat(MASSES, 3)
        tangent = ((minv[:, None] * b.T)
                   @ np.linalg.inv((b * minv) @ b.T) @ mode_map @ basis)
        for mode in range(1, 15):
            # Internal normal coordinates have different Cartesian lengths;
            # use a common physical displacement (total Cartesian norm).
            unit = 0.01 / np.linalg.norm(tangent[:, mode])
            for displacement in (-2 * unit, -unit, unit, 2 * unit):
                shifted_xyz = xyz + (displacement * tangent[:, mode]).reshape(9, 3)
                shifted_values = evaluate_gic_values(
                    definition, coordinates_angstrom=shifted_xyz)[selected]
                shifted_coordinate = basis.T @ np.linalg.solve(
                    mode_map, shifted_values - reference)
                actual = (pes.evaluate(shifted_xyz) - e0) * HARTREE_TO_CM - energy
                predicted = predict(model, shifted_coordinate)[0] - pe
                transverse_errors.append(float(predicted - actual))
    result = {
        "schema": "matrix.pdvci.malonaldehyde.esalci_path_tube.v1",
        "surface": "published malonaldehyde PES",
        "coordinates": "15 in-plane ESALC-I normal coordinates at positive minimum",
        "field": "path Hermite energy, gradient and Hessian; diagonal transverse cubic/quartic",
        "hessian_transform": "includes gradient-curvature term from B prime",
        "training_count": len(training), "holdout_count": len(holdout),
        "holdout": errors,
        "max_energy_error_cm": max(abs(e["energy_cm"]) for e in errors),
        "max_gradient_error_cm": max(e["gradient_max_cm"] for e in errors),
        "max_transverse_hessian_error_cm": max(
            e["transverse_hessian_max_cm"] for e in errors),
        "max_path_coordinate_error": max(e["path_coordinate_norm"] for e in errors),
        "transverse_displacement_count": len(transverse_errors),
        "max_transverse_energy_difference_error_cm": max(abs(v) for v in transverse_errors),
        "rms_transverse_energy_difference_error_cm": float(np.sqrt(np.mean(
            np.square(transverse_errors)))),
        "local_quartic_preserved": True,
        "local_quartic_hessian_samples": local_points,
        "local_blend_cartesian_radius_angstrom": 0.02,
        "reload_max_energy_difference_cm": roundtrip_error,
        "curvilinear_kinetic_included": False,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "holdout"}, indent=2))


if __name__ == "__main__":
    main()
