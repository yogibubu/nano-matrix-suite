"""Separate the independently measured QM central-branch offset from fit error."""

import itertools

from fit import (
    BOHR,
    OUT,
    SOURCE,
    json,
    np,
)
from tools.benchmarks.architect_glycine_spectral_audit import (
    reference_limit_check,
    matched_fundamentals,
)
from matrix_chem.geometry_alignment import kabsch_rotation, rotate_cartesian_derivatives
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2

z = np.load(OUT / "comparison_fields.npz")
n = 24
raw = np.load(SOURCE / "quartic_reference_branch_c1_points.npz")
ref = np.load(OUT / "qm_stencil.npz")["coordinates"][0]
R = kabsch_rotation(raw["xyz_angstrom"][0], ref)
hs = {}
gs = {}
for mode, step, sign, g, h in zip(
    raw["mode_one_based"],
    raw["step_dimensionless"],
    raw["sign"],
    raw["gradient_offset_corrected_hartree_per_bohr"],
    raw["hessian_hartree_per_bohr2"],
):
    gg, hh = rotate_cartesian_derivatives(g, R, h)
    hs[int(mode), float(step), int(sign)] = hh
    gs[int(mode), float(step), int(sign)] = gg
steps = (0.08, 0.16, 0.24)
vandermonde = np.array([[s ** (2 * k) for k in range(3)] for s in steps])
dh = (
    np.linalg.solve(
        vandermonde, np.array([(hs[15, s, 1] + hs[15, s, -1]) / 2 for s in steps]).reshape(3, -1)
    )[0].reshape(30, 30)
    - hs[0, 0.0, 0]
)
dg = (
    np.linalg.solve(vandermonde, np.array([(gs[15, s, 1] + gs[15, s, -1]) / 2 for s in steps]))[0]
    - gs[0, 0.0, 0]
)
info = reference_limit_check(
    {
        "reference": ref,
        "modes": z["normal_modes"],
        "step_s": z["step_s"],
        "QM_F2": z["normal_modes"].T @ hs[0, 0.0, 0] @ z["normal_modes"],
        "delta_cart_hartree_bohr2": dh,
        "delta_gradient_hartree_bohr": dg,
    }
)
info["saved_vs_symmetrized_reference_modal_H_max_Eh"] = float(
    np.max(abs(z["normal_modes"].T @ hs[0, 0.0, 0] @ z["normal_modes"] - z["qm_F2"]))
)
dh += hs[0, 0.0, 0] - np.load(OUT / "qm_stencil.npz")["qm_hessians"][0] * BOHR**2
branch = json.loads((SOURCE / "quartic_reference_branch_c1.json").read_text())
odd = {v - 1 for v in branch["symmetry_breaking_modes_one_based"]}
np.savez_compressed(
    OUT / "qm_reference_limit.npz",
    delta_cart_Eh_bohr2=dh,
    symmetry_breaking_modes=np.array(sorted(odd)),
)
modal = z["normal_modes"].T @ dh @ z["normal_modes"]
correction = np.zeros((n,) * 4)
count = np.zeros_like(correction)
for k in range(n):
    value = -2 * modal / z["step_s"][k] ** 2 if k in odd else np.zeros_like(modal)
    for i in range(n):
        for j in range(n):
            for ix in set(itertools.permutations((i, j, k, k))):
                correction[ix] += value[i, j]
                count[ix] += 1
np.divide(correction, count, out=correction, where=count > 0)


def solve(kind, corrected=False, common=False):
    f2 = z["qm_F2" if common else kind + "_F2"].copy()
    f3 = z[kind + "_F3"].copy()
    f4 = z[kind + "_F4"].copy()
    if corrected:
        f4 += correction
    for axis in range(3):
        sl = [slice(None)] * 3
        sl[axis] = 0
        f3[tuple(sl)] = 0
    for axis in range(4):
        sl = [slice(None)] * 4
        sl[axis] = 0
        f4[tuple(sl)] = 0
    return solve_sonic_gvpt2(
        SonicVPT2Input(
            f2,
            f3,
            f4,
            np.eye(n),
            np.zeros_like(f3),
            z["metric_second"],
            0.0,
            quartic_coverage="semidiagonal",
        ),
        max_quanta=2,
        max_states=500,
        resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
        polyad_excluded_modes=(0,),
    )


qm = solve("qm", True)
rawqm = solve("qm")
ff = solve("zaff")
common = solve("zaff", common=True)
matched, overlap = matched_fundamentals(qm, ff, {"QM_F2": z["qm_F2"], "ZAFF_F2": z["zaff_F2"]})
rows = []
for i in range(1, n):
    row = {
        "mode": i + 1,
        "QM_raw_cm": float(rawqm.fundamentals_cm[i]),
        "QM_consistent_centre_cm": float(qm.fundamentals_cm[i]),
        "ZAFF_cm": float(ff.fundamentals_cm[i]),
        "difference_consistent_cm": float(ff.fundamentals_cm[i] - qm.fundamentals_cm[i]),
        "difference_common_harmonic_cm": float(common.fundamentals_cm[i] - qm.fundamentals_cm[i]),
        "matched_state": matched[i - 1],
    }
    rows.append(row)
diff = np.array([row["difference_consistent_cm"] for row in rows])
matched_diff = np.array([row["matched_state"]["difference_cm"] for row in rows])
report = {
    "reference_branch_check": info,
    "harmonic_input_changed": False,
    "QM_cubic_changed": False,
    "ZAFF_changed": False,
    "reference_quartic_change": "Measured C1-limit centre used only for even differences along symmetry-breaking modes; existing correction, independently checked",
    "rows": rows,
    "MAE_cm": float(np.mean(abs(diff))),
    "max_absolute_cm": float(np.max(abs(diff))),
    "max_mode": int(np.argmax(abs(diff)) + 2),
    "matched_MAE_cm": float(np.mean(abs(matched_diff))),
    "matched_max_cm": float(np.max(abs(matched_diff))),
    "minimum_harmonic_overlap_squared": overlap,
}
(OUT / "reference_limit_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
