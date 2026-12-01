"""Independent point and spectroscopic diagnostics after freezing coefficients."""

import itertools

from fit import (
    BOHR,
    Baseline,
    CM,
    MASSES,
    NativeCorrectionHessianDesign,
    OUT,
    SimpleNamespace,
    json,
    np,
    pickle,
    time,
)
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input,
    solve_sonic_gvpt2,
    rectilinear_coriolis_metric_second,
)
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def main():
    started = time.time()
    p, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    result = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    data = np.load(OUT / "qm_stencil.npz")
    baseline = Baseline(p, base)
    corrections = result.corrections
    c = np.array([t.coefficient for t in corrections])
    factors = [
        tuple((v.primitive_index, v.form, v.power, v.harmonic) for v in t.factors)
        for t in corrections
    ]
    basis = NativeCorrectionHessianDesign(p, field, factors)
    ref = data["coordinates"][0]

    def evaluate(x):
        v = baseline(x)
        e, g, h = basis.value(x)
        return SimpleNamespace(
            energy_hartree=v.energy_hartree + e @ c,
            gradient_hartree_per_bohr=v.gradient_hartree_per_bohr + BOHR * (g @ c),
            hessian_hartree_per_bohr2=v.hessian_hartree_per_bohr2 + BOHR**2 * (h @ c),
        )

    e0 = evaluate(ref)
    g0 = data["qm_gradients"][0]
    errors = []
    hessians = []
    for j, x in enumerate(data["coordinates"]):
        v = evaluate(x)
        hessians.append(v.hessian_hartree_per_bohr2 / BOHR**2)
        errors.append(
            [
                (
                    (v.energy_hartree - e0.energy_hartree)
                    - (
                        data["qm_energies"][j]
                        - data["qm_energies"][0]
                        - g0 @ ((x - ref) / BOHR).ravel()
                    )
                )
                * CM,
                np.max(abs(v.gradient_hartree_per_bohr - (data["qm_gradients"][j] - g0))),
                np.max(abs(hessians[-1] - data["qm_hessians"][j])),
            ]
        )
    errors = np.array(errors)
    hessians = np.array(hessians)
    dr = hessians - data["qm_hessians"]
    odd = (dr[1::2] - dr[2::2]) / 0.32
    even = (dr[1::2] + dr[2::2] - 2 * dr[0]) / 0.16**2
    report = {
        "energy_max_cm-1": float(np.max(abs(errors[:, 0]))),
        "gradient_max_Eh_bohr": float(np.max(errors[:, 1])),
        "hessian_max_Eh_angstrom2": float(np.max(errors[:, 2])),
        "odd_max_by_mode": np.max(abs(odd), axis=(1, 2)).tolist(),
        "even_max_by_mode": np.max(abs(even), axis=(1, 2)).tolist(),
        "central_gradient_max_Eh_bohr": float(np.max(abs(e0.gradient_hartree_per_bohr))),
        "coefficient_max": float(np.max(abs(c))),
        "physical_terms": len(c),
    }
    print("POINTS", json.dumps(report), flush=True)
    direction = np.random.default_rng(5).normal(size=ref.shape)
    direction /= np.linalg.norm(direction)
    x = ref + 0.003 * direction
    step = 1e-5
    numerical = (
        evaluate(x + step * direction).gradient_hartree_per_bohr
        - evaluate(x - step * direction).gradient_hartree_per_bohr
    ) / (2 * step / BOHR)
    report["analytic_hessian_direction_max"] = float(
        np.max(abs(numerical - evaluate(x).hessian_hartree_per_bohr2 @ direction.ravel()))
    )
    w, L = _eckart_projected_cartesian_modes(e0.hessian_hartree_per_bohr2, ref / BOHR, MASSES, 3)
    ds = 0.16 / (np.sqrt(w * CM) / HESSIAN_EIGENVALUE_TO_CM)
    n = len(w)
    cart = [e0.hessian_hartree_per_bohr2]
    for k in range(n):
        for sign in (1, -1):
            cart.append(
                evaluate(
                    ref + sign * BOHR * ds[k] * L[:, k].reshape(-1, 3)
                ).hessian_hartree_per_bohr2
            )
        if k % 6 == 0:
            print("SPECTRUM Hessians", k + 1, flush=True)
    modal = np.einsum("ai,nab,bj->nij", L, np.array(cart), L, optimize=True)
    f3 = np.zeros((n,) * 3)
    f4 = np.zeros((n,) * 4)
    counts = np.zeros_like(f4)
    for k in range(n):
        plus, minus = modal[1 + 2 * k : 3 + 2 * k]
        f3[:, :, k] = (plus - minus) / (2 * ds[k])
        sec = (plus + minus - 2 * modal[0]) / ds[k] ** 2
        for i in range(n):
            for j in range(n):
                for idx in set(itertools.permutations((i, j, k, k))):
                    f4[idx] += sec[i, j]
                    counts[idx] += 1
    f3 = sum(f3.transpose(t) for t in itertools.permutations(range(3))) / 6
    np.divide(f4, counts, out=f4, where=counts > 0)
    metric = rectilinear_coriolis_metric_second(ref / BOHR, MASSES, L)
    np.savez_compressed(
        OUT / "zaff3_modal_field.npz",
        F2=modal[0],
        F3=f3,
        F4=f4,
        modes=L,
        step_s=ds,
        metric_second=metric,
    )
    # Keep the established separate LAM treatment for the softest torsion.
    for axis in range(3):
        sl = [slice(None)] * 3
        sl[axis] = 0
        f3[tuple(sl)] = 0
    for axis in range(4):
        sl = [slice(None)] * 4
        sl[axis] = 0
        f4[tuple(sl)] = 0
    spec = solve_sonic_gvpt2(
        SonicVPT2Input(
            modal[0],
            f3,
            f4,
            np.eye(n),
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
    report["harmonic_cm-1"] = spec.frequencies_cm.tolist()
    report["fundamental_cm-1"] = spec.fundamentals_cm.tolist()
    report["spectrum_scope"] = (
        "SAM diagnostic, softest torsion excluded; not a coupled LAM/SAM final spectrum"
    )
    report["elapsed_seconds"] = time.time() - started
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FINAL", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
