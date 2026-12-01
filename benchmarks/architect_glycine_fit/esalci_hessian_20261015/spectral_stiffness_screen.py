"""Screen stiffness-separated ZAFF terms by their actual modal derivatives."""

from dataclasses import replace
import itertools
import json
import pickle

import numpy as np

from fit import BOHR, MASSES, OUT
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_chem.primitive_coordinates import eval_primitives, primitive_b_matrix
from matrix_chem.primitive_force_field import (
    evaluate_primitive_functional_parameter,
    evaluate_torsion_fourier_parameter,
)
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2


def local_primitive_frequency_scales(primitives, field, reference):
    """Return comparable local scales sqrt(abs(G_ii K_ii))."""
    values = eval_primitives(primitives, reference)
    b_matrix = primitive_b_matrix(primitives, reference)
    inverse_masses = np.repeat(1.0 / np.asarray(MASSES, float), 3)
    metric_diagonal = np.diag((b_matrix * inverse_masses[None, :]) @ b_matrix.T)
    functions = {item.primitive_type_id: item for item in field.functional_parameters}
    torsions = {item.primitive_type_id: item for item in field.torsion_fourier_parameters}
    curvatures = []
    for index, primitive in enumerate(primitives):
        parameter = (
            torsions[field.primitive_type_ids[index]]
            if primitive.kind == "dihedral"
            else functions[field.primitive_type_ids[index]]
        )
        evaluator = (
            evaluate_torsion_fourier_parameter
            if primitive.kind == "dihedral"
            else evaluate_primitive_functional_parameter
        )
        curvatures.append(evaluator(parameter, values[index])[2])
    curvatures = np.asarray(curvatures, float)
    for coupling in field.retained_couplings:
        support = set(coupling.primitive_indices)
        if len(support) == 1:
            curvatures[next(iter(support))] += coupling.force_constant
    return np.sqrt(np.maximum(abs(curvatures * metric_diagonal), np.finfo(float).tiny))


def assemble_modal_derivatives(modal_hessians, steps):
    n = modal_hessians.shape[1]
    cubic = np.zeros((n, n, n))
    quartic = np.zeros((n, n, n, n))
    counts = np.zeros_like(quartic)
    for mode, step in enumerate(steps):
        plus, minus = modal_hessians[1 + 2 * mode : 3 + 2 * mode]
        cubic[:, :, mode] = (plus - minus) / (2 * step)
        second = (plus + minus - 2 * modal_hessians[0]) / step**2
        for i in range(n):
            for j in range(n):
                for indices in set(itertools.permutations((i, j, mode, mode))):
                    quartic[indices] += second[i, j]
                    counts[indices] += 1
    cubic = sum(cubic.transpose(order) for order in itertools.permutations(range(3))) / 6
    np.divide(quartic, counts, out=quartic, where=counts > 0)
    return cubic, quartic


def solve(field, metric):
    f2, f3, f4 = (np.array(value, copy=True) for value in field)
    for axis in range(3):
        index = [slice(None)] * 3
        index[axis] = 0
        f3[tuple(index)] = 0
    for axis in range(4):
        index = [slice(None)] * 4
        index[axis] = 0
        f4[tuple(index)] = 0
    return solve_sonic_gvpt2(
        SonicVPT2Input(
            f2,
            f3,
            f4,
            np.eye(len(f2)),
            np.zeros_like(f3),
            metric,
            0.0,
            quartic_coverage="semidiagonal",
        ),
        max_quanta=2,
        max_states=500,
        resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
        polyad_excluded_modes=(0,),
    )


def main():
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    fitted = pickle.load(open(OUT / "pre_stiffness_fit.pkl", "rb"))
    comparison = np.load(OUT / "comparison_fields.npz")
    data = np.load(OUT / "qm_stencil.npz")
    reference = data["coordinates"][0]
    modes = comparison["normal_modes"]
    steps = comparison["step_s"]
    metric = comparison["metric_second"]
    scales = local_primitive_frequency_scales(primitives, base, reference)
    candidates = []
    for index, term in enumerate(fitted.corrections):
        support = sorted({factor.primitive_index for factor in term.factors})
        ratio = max(scales[support]) / min(scales[support]) if len(support) > 1 else 1.0
        if ratio >= 4.0:
            candidates.append((index, ratio, term))
    factors = [
        tuple((v.primitive_index, v.form, v.power, v.harmonic) for v in term.factors)
        for _index, _ratio, term in candidates
    ]
    design = NativeCorrectionHessianDesign(primitives, field, factors)
    geometries = [reference]
    for mode, step in enumerate(steps):
        displacement = BOHR * step * modes[:, mode].reshape(-1, 3)
        geometries.extend((reference + displacement, reference - displacement))
    modal = []
    for point_index, geometry in enumerate(geometries):
        hessian_design = BOHR**2 * design.value(geometry)[2]
        modal.append(np.einsum("ai,abk,bj->ijk", modes, hessian_design, modes, optimize=True))
        if point_index % 8 == 0:
            print("modal designs", point_index + 1, flush=True)
    modal = np.asarray(modal)
    coefficients = np.array([term.coefficient for _index, _ratio, term in candidates])
    weighted = modal * coefficients[None, None, None, :]
    cubic_score = np.zeros(len(candidates))
    quartic_score = np.zeros(len(candidates))
    for mode, step in enumerate(steps):
        plus, minus = weighted[1 + 2 * mode : 3 + 2 * mode]
        cubic_score = np.maximum(cubic_score, np.max(abs((plus - minus) / (2 * step)), axis=(0, 1)))
        quartic_score = np.maximum(
            quartic_score,
            np.max(abs((plus + minus - 2 * weighted[0]) / step**2), axis=(0, 1)),
        )
    full = (comparison["zaff_F2"], comparison["zaff_F3"], comparison["zaff_F4"])
    score = np.maximum(
        cubic_score / max(np.max(abs(full[1])), np.finfo(float).tiny),
        quartic_score / max(np.max(abs(full[2])), np.finfo(float).tiny),
    )
    order = np.argsort(score, kind="stable")
    reference_result = solve(full, metric)
    qm_fundamentals = np.array(
        [
            row["anharmonic_QM_cm"]
            for row in json.loads((OUT / "frequency_comparison.json").read_text())["rows"]
        ]
    )[1:]
    trials = []
    accepted = None
    for count in (8, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        selected = order[:count]
        removed_modal = np.einsum(
            "pijt,t->pij", modal[..., selected], coefficients[selected], optimize=True
        )
        removed_f3, removed_f4 = assemble_modal_derivatives(removed_modal, steps)
        result = solve((full[0], full[1] - removed_f3, full[2] - removed_f4), metric)
        delta = result.fundamentals_cm[1:] - reference_result.fundamentals_cm[1:]
        qm_delta = result.fundamentals_cm[1:] - qm_fundamentals
        record = {
            "removed_terms": count,
            "maximum_change_from_certified_cm-1": float(np.max(abs(delta))),
            "rms_change_from_certified_cm-1": float(np.sqrt(np.mean(delta**2))),
            "qm_mae_cm-1": float(np.mean(abs(qm_delta))),
            "qm_max_cm-1": float(np.max(abs(qm_delta))),
        }
        trials.append(record)
        print(json.dumps(record), flush=True)
        if record["maximum_change_from_certified_cm-1"] <= 0.10:
            accepted = selected.copy()
        else:
            break
    if accepted is None:
        raise RuntimeError("No stiffness-separated spectral deletion passed 0.10 cm-1")
    removed_global = {candidates[index][0] for index in accepted}
    survivor_terms = tuple(
        term for index, term in enumerate(fitted.corrections) if index not in removed_global
    )
    screened = replace(fitted, corrections=survivor_terms)
    pickle.dump(screened, open(OUT / "spectrally_screened_frozen_fit.pkl", "wb"))
    report = {
        "schema": "matrix.architect.zaff.combined_pruning.v1",
        "criteria": {
            "local_scale_ratio_minimum": 4.0,
            "modal_derivative_score": "max of individual F3 and semidiagonal F4 contributions normalized by the complete tensors",
            "maximum_vpt2_fundamental_change_cm-1": 0.10,
            "refit": "pending constrained refit around certified coefficients",
        },
        "candidate_terms": len(candidates),
        "selected_terms": len(accepted),
        "selected_global_indices": sorted(removed_global),
        "trials": trials,
    }
    (OUT / "spectral_stiffness_screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
