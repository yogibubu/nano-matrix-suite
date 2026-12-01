"""Matched Hessian-only normal-mode stencils: QM versus fitted native ZAFF."""

# ruff: noqa: F403, F405

import itertools

from fit import *
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input,
    solve_sonic_gvpt2,
    rectilinear_coriolis_metric_second,
)
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

p, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
result = pickle.load(open(OUT / "local_fit_dynamics_final.pkl", "rb"))
local_result = pickle.load(open(OUT / "local_fit.pkl", "rb"))
reference_data = np.load(OUT / "qm_stencil.npz")
reference = reference_data["coordinates"][0]
h0 = reference_data["qm_hessians"][0] * BOHR**2
w, L = _eckart_projected_cartesian_modes(h0, reference / BOHR, MASSES, 3)
gamma = np.sqrt(w * CM) / HESSIAN_EIGENVALUE_TO_CM
baseline = Baseline(p, base)
c = np.array([v.coefficient for v in result.corrections])
basis = NativeCorrectionHessianDesign(
    p,
    field,
    [
        tuple((v.primitive_index, v.form, v.power, v.harmonic,
               v.window_start, v.window_end) for v in t.factors)
        for t in result.corrections
    ],
)
local_count = len(local_result.corrections)


def fitted_hessian(x):
    h = baseline(x).hessian_hartree_per_bohr2 + BOHR**2 * (basis.value(x)[2] @ c)
    return (h + h.T) / 2


# Identify actual archived Cartesian displacements by their projection on the
# reference modes. Internal paths have finite displacements on other modes.
candidates = {}
for path in sorted((OUT / "point_cache").glob("*.npz")):
    data = np.load(path)
    delta = ((data["xyz"] - reference) / BOHR).ravel()
    q = (L.T @ (np.repeat(MASSES, 3) * delta)) * gamma
    k = int(np.argmax(abs(q)))
    other = q.copy()
    other[k] = 0.0
    off = float(np.max(abs(other)))
    if abs(abs(q[k]) - 0.16) < 1e-6 and off < 1e-7:
        key = (k, int(np.sign(q[k])))
        if key not in candidates or off < candidates[key][0]:
            candidates[key] = (off, path, float(q[k]))
if len(candidates) != 48:
    raise RuntimeError(f"Expected 48 Cartesian stencil points, found {len(candidates)}")
points = ElectronicPoints(OUT, reference / BOHR, ATOMS, allow_new=False)
symmetry = analyze_molecular_symmetry(
    MolecularGeometry(atoms=ATOMS, coordinates_angstrom=reference),
    distance_tolerance=1e-8,
    inertia_tolerance=1e-8,
    max_rotation_order=6,
)
electronic = SymmetryStencilEvaluator(
    points.evaluate, reference, MASSES, symmetry.operations, tolerance_angstrom=1e-8
)
qmh = [h0]
ffh = [fitted_hessian(reference)]
steps = []
sources = []
offmax = 0.0
for k in range(24):
    pair = []
    for sign in (1, -1):
        off, path, amplitude = candidates[(k, sign)]
        raw = np.load(path)
        x = raw["xyz"]
        point = electronic(x)
        qmh.append(point.hessian_hartree_per_bohr2)
        ffh.append(fitted_hessian(x))
        pair.append(abs(amplitude) / gamma[k])
        offmax = max(offmax, off)
        sources.append(path.name)
    assert abs(pair[0] - pair[1]) < 1e-8
    steps.append(np.mean(pair))
    if k % 6 == 0:
        print("paired Hessians", k + 1, flush=True)
metric = rectilinear_coriolis_metric_second(reference / BOHR, MASSES, L)


def assemble(hessians):
    modal = np.einsum("ai,nab,bj->nij", L, np.array(hessians), L, optimize=True)
    n = 24
    f3 = np.zeros((n,) * 3)
    f4 = np.zeros((n,) * 4)
    count = np.zeros_like(f4)
    for k, step in enumerate(steps):
        plus, minus = modal[1 + 2 * k : 3 + 2 * k]
        f3[:, :, k] = (plus - minus) / (2 * step)
        even = (plus + minus - 2 * modal[0]) / step**2
        for i in range(n):
            for j in range(n):
                for idx in set(itertools.permutations((i, j, k, k))):
                    f4[idx] += even[i, j]
                    count[idx] += 1
    f3 = sum(f3.transpose(t) for t in itertools.permutations(range(3))) / 6
    np.divide(f4, count, out=f4, where=count > 0)
    return modal[0], f3, f4


qm = assemble(qmh)
ff = assemble(ffh)

def solve(parts):
    f2, f3, f4 = (v.copy() for v in parts)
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
            f2, f3, f4, np.eye(24), np.zeros_like(f3), metric, 0.0, quartic_coverage="semidiagonal"
        ),
        max_quanta=2,
        max_states=500,
        resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
        polyad_excluded_modes=(0,),
    )


raw_qr = solve(qm)
fr = solve(ff)
common = solve((qm[0], ff[1], ff[2]))
certified_reference = json.loads((OUT / "reference_limit_comparison.json").read_text())
certified_rows = {row["mode"]: row for row in certified_reference["rows"]}
rows = []
for i in range(24):
    certified = certified_rows.get(i + 1)
    rows.append(
        {
            "mode": i + 1,
            "harmonic_QM_cm": float(raw_qr.frequencies_cm[i]),
            "harmonic_ZAFF_cm": float(fr.frequencies_cm[i]),
            "anharmonic_QM_cm": None if i == 0 else float(certified["QM_consistent_centre_cm"]),
            "anharmonic_ZAFF_cm": None if i == 0 else float(fr.fundamentals_cm[i]),
            "difference_cm": None
            if i == 0
            else float(fr.fundamentals_cm[i] - certified["QM_consistent_centre_cm"]),
            "ZAFF_at_common_harmonic_cm": None if i == 0 else float(common.fundamentals_cm[i]),
        }
    )
diff = np.array([r["difference_cm"] for r in rows[1:]])
raw_diff = np.array([
    fr.fundamentals_cm[i] - raw_qr.fundamentals_cm[i] for i in range(1, 24)
])
added_coefficients = c[local_count:]
added_hessian_max = 0.0
if len(added_coefficients):
    for xyz in [reference] + [np.load(OUT / "point_cache" / name)["xyz"] for name in sources]:
        added_hessian_max = max(
            added_hessian_max,
            float(np.max(np.abs(basis.value(xyz)[2][..., local_count:] @ added_coefficients))),
        )
report = {
    "method": "B3LYP-D3BJ/6-31G*",
    "acquisition": "Same saved ESALC-I normal-mode geometries, Hessian-only central finite differences, h=0.16 dimensionless",
    "F3": "all permutation estimates averaged",
    "F4": "single-mode semidiagonal; no four-distinct-index observations",
    "symmetry": "same existing molecular stabilizer projection for QM Hessians; every Hessian symmetrized",
    "Coriolis": "same rectilinear Coriolis metric second derivative",
    "LAM": "Mode 1 excluded from F3/F4 and polyads in both; separate DVR comparison in result.json",
    "resonances": "same TRINITY fermi_auto/tars_auto; max_quanta=2, max_states=500",
    "frequency_fitting": False,
    "QM_reference_branch_correction": "independently measured centre from the frozen certified comparison; dynamic extension is proven Hessian-null on every contributing stencil point",
    "dynamic_extension_hessian_max_on_spectroscopic_stencil_Eh_angstrom2": added_hessian_max,
    "new_QM_jobs": 0,
    "source_files": sources,
    "max_off_direction_dimensionless": offmax,
    "MAE_cm": float(np.mean(abs(diff))),
    "RMS_cm": float(np.sqrt(np.mean(diff**2))),
    "max_absolute_cm": float(np.max(abs(diff))),
    "max_mode": int(np.argmax(abs(diff)) + 2),
    "raw_uncorrected_QM_centre_MAE_cm": float(np.mean(abs(raw_diff))),
    "raw_uncorrected_QM_centre_max_cm": float(np.max(abs(raw_diff))),
    "harmonic_max_difference_cm": float(np.max(abs(fr.frequencies_cm - raw_qr.frequencies_cm))),
    "rows": rows,
}
(OUT / "dynamics_frequency_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
lines = [
    "# Glycine: frequencies from fitted ZAFF versus QM Hessian differences",
    "",
    report["acquisition"] + ".",
    "Frequencies in cm⁻¹. The fit was frozen before this comparison. Mode 1 uses separate DVR; all other modes use the same TRINITY SAM treatment.",
    "",
    "| Mode | QM harmonic | ZAFF harmonic | QM anharmonic | ZAFF anharmonic | ZAFF − QM |",
    "|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    vals = [str(row["mode"])] + [
        "DVR" if row[k] is None else f"{row[k]:.2f}"
        for k in [
            "harmonic_QM_cm",
            "harmonic_ZAFF_cm",
            "anharmonic_QM_cm",
            "anharmonic_ZAFF_cm",
            "difference_cm",
        ]
    ]
    lines.append("| " + " | ".join(vals) + " |")
lines += [
    "",
    f"MAE {report['MAE_cm']:.3f}; RMS {report['RMS_cm']:.3f}; maximum {report['max_absolute_cm']:.3f} (mode {report['max_mode']}).",
    "",
    "This is a comparison of two PES representations, not a claim that the quartic QM finite-difference representation is uniformly more accurate.",
    "The additional common-harmonic control is saved in dynamics_frequency_comparison.json.",
]
(OUT / "dynamics_frequency_comparison.md").write_text("\n".join(lines) + "\n")
np.savez_compressed(
    OUT / "dynamics_comparison_fields.npz",
    qm_F2=qm[0],
    qm_F3=qm[1],
    qm_F4=qm[2],
    zaff_F2=ff[0],
    zaff_F3=ff[1],
    zaff_F4=ff[2],
    normal_modes=L,
    step_s=steps,
    metric_second=metric,
)
print(
    json.dumps({k: v for k, v in report.items() if k not in ["rows", "source_files"]}), flush=True
)
print("\n".join(lines), flush=True)
