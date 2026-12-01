"""Analytic, independent oscillator, symmetry, hot-band and SATI completion checks."""

from dataclasses import replace
from itertools import permutations
import json
import numpy as np
import pytest
from scipy.linalg import block_diag, eigh, expm
from matrix_trinity import (
    SAMVPT2Field,
    complete_hdc_hamiltonian,
    hdc_coupling_moduli,
    solve_sam_hdcpt2,
    sam_polynomial_operator,
    hdc_transition_spectrum,
    sam_thermal_populations,
    hdc_vibronic_ti,
    HarmonicVibronicModel,
    sam_vpt2_wavefunction,
)


def field(w=(500.0,), cubic=12.0, quartic=5.0):
    n = len(w)
    c = np.zeros((n,) * 3)
    q = np.zeros((n,) * 4)
    for i in range(n):
        c[(i,) * 3] = cubic
        q[(i,) * 4] = quartic
    return SAMVPT2Field(w, c, q)


def model(wi=(500.0,), wf=(630.0,), shift=0.4):
    n = len(wi)
    return HarmonicVibronicModel(
        wi, wf, np.eye(n), np.full(n, shift), 20000.0, [1.0, 0.2j, 0.1], np.full((3, n), 0.07j)
    )


@pytest.mark.parametrize("weight", [0.0, 0.3, 1.0])
def test_pair_inversion_degenerate_limit_bounds_and_complex_phase(weight):
    for d in (0.0, 1.0e-12, 0.1, 10.0, 1000.0):
        v = 2 * np.exp(0.7j)
        u = abs(v)
        result = complete_hdc_hamiltonian(
            [d / 2, -d / 2], [[0, v], [v.conjugate(), 0]], np.zeros((2, 2)), mixing_weight=weight
        )
        g = float(hdc_coupling_moduli(d, u, mixing_weight=weight))
        assert u <= g <= 1.25 * u
        np.testing.assert_allclose(result.hamiltonian_cm[0, 1], v / u * g, atol=1.0e-14)
        np.testing.assert_allclose(
            result.energies_cm, [-np.hypot(d / 2, g), np.hypot(d / 2, g)], atol=1.0e-12
        )
        assert result.diagnostics["residual_norm_cm"] < 2.0e-12
    if weight == 0:
        np.testing.assert_array_equal(
            hdc_coupling_moduli([0.0, 0.1, 1000.0], [2.0, 2.0, 2.0], mixing_weight=0.0),
            [2.0, 2.0, 2.0],
        )


def test_degenerate_block_covariance_nonabelian_symmetry_and_rank_deficiency():
    rng = np.random.default_rng(72)

    def unitary(n):
        return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]

    e = np.array([0.0, 0.0, 3.0, 3.0, 7.0])
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    v = (a + a.conj().T) * 0.1
    q = block_diag(unitary(2), unitary(2), unitary(1))
    h = complete_hdc_hamiltonian(e, v, np.zeros((5, 5)), mixing_weight=0.5).hamiltonian_cm
    rotated = complete_hdc_hamiltonian(
        e, q.conj().T @ v @ q, np.zeros((5, 5)), mixing_weight=0.5
    ).hamiltonian_cm
    np.testing.assert_allclose(rotated, q.conj().T @ h @ q, atol=4.0e-15)
    rotation = np.array(
        [
            [np.cos(2 * np.pi / 3), -np.sin(2 * np.pi / 3)],
            [np.sin(2 * np.pi / 3), np.cos(2 * np.pi / 3)],
        ]
    )
    v = np.kron([[0.0, 0.7], [0.7, 0.0]], np.eye(2))
    h = complete_hdc_hamiltonian(
        [0, 0, 3, 3], v, np.zeros((4, 4)), mixing_weight=1.0
    ).hamiltonian_cm
    for op in (rotation, np.diag([1.0, -1.0])):
        d = np.kron(np.eye(2), op)
        np.testing.assert_allclose(h @ d, d @ h, atol=1.0e-15)


def test_native_assembly_against_independent_q_p_matrices():
    f = field((470.0, 730.0), cubic=6.0, quartic=2.0)
    c = f.cubic_cm.copy()
    q = f.quartic_cm.copy()
    for s in set(permutations((0, 0, 1))):
        c[s] = 3.0
    for s in set(permutations((0, 0, 0, 1))):
        q[s] = 4.0
    g1 = np.zeros((2,) * 3)
    g1[0, 0, 1] = 0.4
    g2 = np.zeros((2,) * 4)
    g2[0, 0, 0, 0] = 0.1
    f = replace(
        f, cubic_cm=c, quartic_cm=q, metric_first_cm=g1, metric_second_cm=g2, constant_shift_cm=0.7
    )
    result = solve_sam_hdcpt2(
        f, maximum_total_quanta=3, mixing_weight=0.0, formulation="quartic_variational", workers=1
    )
    cap = 8
    lower = np.diag(np.sqrt(np.arange(1, cap)), 1)
    qs = [
        np.kron((lower + lower.T) / np.sqrt(2), np.eye(cap)),
        np.kron(np.eye(cap), (lower + lower.T) / np.sqrt(2)),
    ]
    ps = [
        np.kron(1j * (lower.T - lower) / np.sqrt(2), np.eye(cap)),
        np.kron(np.eye(cap), 1j * (lower.T - lower) / np.sqrt(2)),
    ]
    states = np.array(list(__import__("itertools").product(range(cap), repeat=2)))
    h = np.diag((states + 0.5) @ f.frequencies_cm).astype(complex) + np.eye(cap**2) * 0.7
    from itertools import product

    for i, j, k in product(range(2), repeat=3):
        h += c[i, j, k] / 6 * (qs[i] @ qs[j] @ qs[k]) + g1[i, j, k] / 2 * (ps[i] @ qs[k] @ ps[j])
    for i, j, k, l in product(range(2), repeat=4):
        h += q[i, j, k, l] / 24 * (qs[i] @ qs[j] @ qs[k] @ qs[l]) + g2[i, j, k, l] / 4 * (
            ps[i] @ qs[k] @ qs[l] @ ps[j]
        )
    ids = np.array([int(s[0] * cap + s[1]) for s in result.basis])
    roots = eigh(h[np.ix_(ids, ids)], eigvals_only=True)
    np.testing.assert_allclose(result.energies_cm, roots, atol=5.0e-12)
    op = sam_polynomial_operator(result, [(1.0, (("p", 0), ("q", 1)))])
    np.testing.assert_allclose(op, (ps[0] @ qs[1])[np.ix_(ids, ids)], atol=1.0e-15)


def test_automatic_components_are_tensor_separable_and_budgeted():
    f = field((500.0, 500.0))
    local = solve_sam_hdcpt2(field(), maximum_total_quanta=4, mixing_weight=1.0)
    both = solve_sam_hdcpt2(f, maximum_total_quanta=4, mixing_weight=1.0)
    assert both.components == ((0,), (1,)) and len(both.basis) == 25
    np.testing.assert_allclose(
        both.energies_cm,
        np.sort((local.energies_cm[:, None] + local.energies_cm[None, :]).ravel()),
        atol=1.0e-12,
    )
    with pytest.raises(MemoryError):
        solve_sam_hdcpt2(f, maximum_total_quanta=4, maximum_states=24)
    with pytest.raises(MemoryError):
        solve_sam_hdcpt2(f, maximum_dense_bytes=100)


def test_wavefunctions_and_energies_recover_normalized_vpt2_order_two():
    f = field(cubic=30.0, quartic=8.0)
    perturbative = sam_vpt2_wavefunction(f, (0,))
    errors = []
    for lam in (0.2, 0.1, 0.05):
        solved = solve_sam_hdcpt2(
            f, maximum_total_quanta=14, mechanical_scale=lam, mixing_weight=1.0
        )
        vector = solved.eigenvectors[:, 0]
        vector *= np.sign(vector[0].real)
        approx = np.array(
            [
                sum(lam**k * perturbative.orders[k].get(tuple(s), 0) for k in range(3))
                for s in solved.basis
            ]
        )
        errors.append(np.linalg.norm(vector - approx))
        assert (
            abs(solved.energies_cm[0] - perturbative.energy_orders_cm @ [1.0, lam, lam**2]) < 1.0e-3
        )
    assert errors[0] / errors[1] > 7.8 and errors[1] / errors[2] > 7.8


def test_hot_bands_closure_detailed_balance_algebra_and_ti_td():
    solved = solve_sam_hdcpt2(field(), maximum_total_quanta=10)
    op = sam_polynomial_operator(solved, [(1.0, (("q", 0),)), (0.1, (("q", 0), ("q", 0)))])
    prob = sam_thermal_populations(solved, 500.0)
    result = hdc_transition_spectrum(
        solved, solved, op, initial_levels=np.arange(11), initial_populations=prob
    )
    strength = result["strengths"].reshape(11, 11)
    energy = solved.energies_cm
    from matrix_chem import Phy, get_physical_constants

    c = get_physical_constants()
    beta = c[Phy.PLANCK] * c[Phy.C_LIGHT] / c[Phy.BOLTZMANN] / 500.0
    np.testing.assert_allclose(
        prob[:, None] * strength,
        (prob[:, None] * strength).T * np.exp(beta * (energy[None, :] - energy[:, None])),
        atol=2.0e-16,
    )
    u = solved.eigenvectors
    np.testing.assert_allclose(
        strength.sum(axis=1), np.diag(u.conj().T @ op.conj().T @ op @ u).real, atol=3.0e-15
    )
    h = (u * energy) @ u.conj().T
    rho = (u * prob) @ u.conj().T
    t = 0.013
    c_ti = np.sum(result["weighted_strengths"] * np.exp(-1j * result["wavenumbers_cm"] * t))
    c_td = np.trace(rho @ expm(1j * h * t) @ op.conj().T @ expm(-1j * h * t) @ op)
    np.testing.assert_allclose(c_ti, c_td, atol=4.0e-15)
    with pytest.raises(ValueError, match="hot bands"):
        hdc_transition_spectrum(solved, solved, op, initial_levels=[1])
    # Explicit partial thermal populations retain their original absolute sum.
    partial = hdc_transition_spectrum(
        solved, solved, op, initial_levels=[1], initial_populations=prob[1:2]
    )
    assert partial["diagnostics"]["initial_population_retained"] == prob[1]


@pytest.mark.parametrize("kind", ["absorption", "emission"])
def test_vibronic_harmonic_limit_hot_bands_and_hermitian_reversal(kind):
    m = model()
    fi = field(cubic=0.0, quartic=0.0)
    ff = field((630.0,), 0.0, 0.0)
    actual = hdc_vibronic_ti(
        m,
        fi,
        ff,
        final_levels=[0, 1, 4],
        initial_levels=[0, 1],
        initial_populations=[0.7, 0.2],
        kind=kind,
        maximum_total_quanta=6,
        workers=2,
    )
    from matrix_trinity.vibronic_vpt2 import vpt2_vibronic_ti

    expected = vpt2_vibronic_ti(
        m,
        fi,
        ff,
        final_states=[[0], [1], [4]],
        initial_states=[[0], [1]],
        initial_populations=[0.7, 0.2],
        kind=kind,
        workers=1,
    )
    np.testing.assert_allclose(
        actual["amplitudes"], expected["amplitude_orders_au"][:, 0], atol=8.0e-16
    )
    np.testing.assert_allclose(actual["wavenumbers_cm"], expected["wavenumbers_cm"], atol=1.0e-11)
    np.testing.assert_allclose(
        actual["weighted_strengths"], expected["weighted_strengths_au2"], atol=8.0e-16
    )


def test_identical_anharmonic_surfaces_preserve_fc_orthogonality():
    f = field()
    m = model(wf=(500.0,), shift=0.0)
    # Remove HT for a true constant operator.
    actual = hdc_vibronic_ti(
        m, f, f, final_levels=list(range(9)), maximum_total_quanta=8, operator="FC"
    )
    expected = np.zeros((9, 3), complex)
    expected[0] = m.transition_dipole_au
    np.testing.assert_allclose(actual["amplitudes"], expected, atol=3.0e-15)


def test_native_workflow_and_cli(tmp_path):
    from matrix_trinity import run_esalc_hdc_workflow
    from matrix_cli.parsers.trinity import add_commands
    from matrix_cli.commands.trinity import dispatch
    import argparse
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "examples/trinity/vpt2/one_sam.json").read_text())
    config["schema"] = "matrix.sati.esalc_hdc_request.v1"
    config["controls"] = {"final_levels": [0, 1, 2], "maximum_total_quanta": 6}
    out = run_esalc_hdc_workflow(config)
    assert out["status"] == "finite_hdc_completion_evaluated"
    parser = argparse.ArgumentParser()
    add_commands(parser.add_subparsers(dest="command"), root=root)
    source = tmp_path / "request.json"
    source.write_text(json.dumps(config))
    destination = tmp_path / "result.json"
    args = parser.parse_args(["sati", "hdcpt2", str(source), "--out", str(destination)])
    assert dispatch(args, parser, root) == 0
    np.testing.assert_allclose(
        json.loads(destination.read_text())["result"]["wavenumbers_cm"],
        out["result"]["wavenumbers_cm"],
    )
    vibrational = {
        "schema": "matrix.trinity.esalc_hdc_request.v1",
        "state": config["initial"],
        "controls": {"maximum_total_quanta": 6},
        "operator_terms": [{"coefficient": [1.0, 0.0, 0.0], "operators": [["q", 0]]}],
        "spectrum": {"final_levels": [0, 1, 2]},
    }
    output = run_esalc_hdc_workflow(vibrational)
    assert len(output["result"]["spectrum"]["strengths"]) == 3


def test_extreme_gap_ratios_stay_finite_without_a_denominator_pole():
    with np.errstate(all="raise"):
        answer = hdc_coupling_moduli(
            [1.0e-300, 1.0e300, 0.0], [1.0e300, 1.0e-300, 2.0], mixing_weight=1.0
        )
    np.testing.assert_array_equal(answer, [1.0e300, 1.0e-300, 2.0])


def test_negative_quartic_is_perturbative_and_legacy_extrapolation_requires_opt_in():
    f = field(quartic=-1.0)
    normal = solve_sam_hdcpt2(f, maximum_total_quanta=4)
    assert not normal.diagnostics["quartic_globally_diagonalized"]
    assert normal.diagnostics["bare_potential_unbounded_below_proved"]
    with pytest.raises(ValueError, match="unbounded"):
        solve_sam_hdcpt2(f, formulation="quartic_variational")
    result = solve_sam_hdcpt2(
        f, maximum_total_quanta=4, formulation="quartic_variational", allow_unbounded_quartic=True
    )
    assert result.diagnostics["bare_potential_unbounded_below_proved"]
    assert not result.diagnostics["global_potential_confinement_certified"]
    assert result.diagnostics["unbounded_modal_axes"] == [0]
    assert result.diagnostics["boundary_weights"].shape == (5,)


def test_basis_audit_and_quadratic_projection_do_not_claim_global_accuracy():
    from matrix_trinity import audit_sam_hdc_convergence, sam_quadratic_energy_model

    f = field(cubic=0.0, quartic=0.0)
    coarse = solve_sam_hdcpt2(f, maximum_total_quanta=4)
    fine = solve_sam_hdcpt2(f, maximum_total_quanta=6)
    audit = audit_sam_hdc_convergence(coarse, fine, levels=[0, 1, 2])
    assert audit["passed"] and not audit["infinite_basis_convergence_certified"]
    quadratic = sam_quadratic_energy_model(fine, [[0], [1], [2], [3], [4]], [0, 1, 2, 3, 4])
    np.testing.assert_allclose(quadratic["fundamentals_cm"], [500.0], atol=2.0e-12)
    np.testing.assert_allclose(quadratic["x_matrix_cm"], [[0.0]], atol=2.0e-12)
    assert not quadratic["quadratic_exactness_certified"]
    with pytest.raises(ValueError, match="rank deficient"):
        sam_quadratic_energy_model(fine, [[0], [1]], [0, 1])
    with pytest.raises(ValueError, match="different Hamiltonians"):
        audit_sam_hdc_convergence(
            coarse, solve_sam_hdcpt2(field(), maximum_total_quanta=6), levels=[0]
        )


def test_invalid_fields_levels_populations_and_budgets_fail_closed():
    with pytest.raises(ValueError, match="Hermitian"):
        complete_hdc_hamiltonian([0.0, 1.0], [[0.0, 1.0], [0.0, 0.0]], np.zeros((2, 2)))
    with pytest.raises(ValueError):
        hdc_coupling_moduli(-1.0, 2.0)
    with pytest.raises(ValueError):
        solve_sam_hdcpt2(field(), maximum_total_quanta=True)
    solved = solve_sam_hdcpt2(field(), maximum_total_quanta=3)
    op = sam_polynomial_operator(solved, [(1.0, (("q", 0),))])
    with pytest.raises(ValueError):
        hdc_transition_spectrum(solved, solved, op, final_levels=[True])
    with pytest.raises(ValueError):
        hdc_transition_spectrum(solved, solved, op, initial_populations=[-1.0])
    with pytest.raises(ValueError):
        sam_polynomial_operator(solved, [(1.0, (("x", 0),))])
    with pytest.raises(MemoryError):
        hdc_vibronic_ti(
            model(), field(), field((630.0,)), final_levels=[0], maximum_harmonic_pairs=1
        )


@pytest.mark.parametrize("kind", ["absorption", "emission"])
def test_anharmonic_vibronic_amplitudes_against_independent_wavefunction_quadrature(kind):
    from scipy.special import eval_hermite, factorial
    from numpy.polynomial.hermite import hermgauss

    m = model()
    fi = field()
    ff = field((630.0,), cubic=-9.0, quartic=7.0)
    result = hdc_vibronic_ti(
        m,
        fi,
        ff,
        final_levels=[0, 1, 3],
        initial_levels=[0, 1],
        initial_populations=[0.7, 0.2],
        kind=kind,
        maximum_total_quanta=8,
        mixing_weight=0.0,
        formulation="quartic_variational",
    )
    oriented = m if kind == "absorption" else m.emission_model()
    if kind == "emission":
        fi, ff = ff, fi

    def independent(f):
        cap = 14
        lower = np.diag(np.sqrt(np.arange(1, cap)), 1)
        q = (lower + lower.T) / np.sqrt(2)
        h = (
            np.diag((np.arange(cap) + 0.5) * f.frequencies_cm[0])
            + f.cubic_cm[0, 0, 0] / 6 * np.linalg.matrix_power(q, 3)
            + f.quartic_cm[0, 0, 0, 0] / 24 * np.linalg.matrix_power(q, 4)
        )
        roots, u = eigh(h[:9, :9])
        u *= np.sign(u[np.argmax(abs(u), axis=0), np.arange(9)])[None, :]
        return roots, u

    _, ui = independent(fi)
    _, uf = independent(ff)
    wi = fi.frequencies_cm[0]
    wf = ff.frequencies_cm[0]
    a = wi + wf
    nodes, weights = hermgauss(70)
    center = -np.sqrt(wf) * oriented.final_shift_dimensionless[0] / a
    x = center + nodes * np.sqrt(2 / a)
    qi = np.sqrt(wi) * x
    qf = np.sqrt(wf) * x + oriented.final_shift_dimensionless[0]
    polys_i = np.column_stack(
        [eval_hermite(n, qi) / np.sqrt(2.0**n * factorial(n)) for n in range(9)]
    )
    polys_f = np.column_stack(
        [eval_hermite(n, qf) / np.sqrt(2.0**n * factorial(n)) for n in range(9)]
    )
    psi_i = polys_i @ ui
    psi_f = polys_f @ uf
    gaussian = np.exp(-0.5 * (qi**2 + qf**2) + nodes**2)
    scale = (wi * wf) ** 0.25 / np.sqrt(np.pi) * np.sqrt(2 / a)
    property_value = (
        oriented.transition_dipole_au[None, :]
        + qi[:, None] * oriented.transition_gradient_dimensionless_au[:, 0][None, :]
    )
    expected = []
    for i in [0, 1]:
        for f in [0, 1, 3]:
            expected.append(
                scale
                * np.einsum(
                    "t,tc->c", weights * gaussian * psi_i[:, i] * psi_f[:, f].conj(), property_value
                )
            )
    np.testing.assert_allclose(result["amplitudes"], expected, atol=5.0e-15)


def test_explicit_temperature_selects_absolute_hot_populations_without_renormalizing():
    f = field()
    ff = field((630.0,))
    m = model()
    result = hdc_vibronic_ti(
        m,
        f,
        ff,
        final_levels=[0, 1],
        initial_levels=[0, 1],
        temperature_K=500.0,
        maximum_total_quanta=8,
    )
    prob = sam_thermal_populations(solve_sam_hdcpt2(f), 500.0)
    np.testing.assert_allclose(result["populations"], np.repeat(prob[:2], 2), atol=1.0e-16)
    assert result["diagnostics"]["initial_population_retained"] < 1.0
    with pytest.raises(ValueError, match="not both"):
        hdc_vibronic_ti(m, f, ff, final_levels=[0], temperature_K=500.0, initial_populations=[1.0])


def test_quadratic_projection_offdiagonal_coefficient_is_not_doubled():
    from matrix_trinity import SAMHDCResult, sam_quadratic_energy_model

    states = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])
    e = (
        25
        + 500 * states[:, 0]
        + 730 * states[:, 1]
        - 2 * states[:, 0] * (states[:, 0] - 1)
        - 3 * states[:, 1] * (states[:, 1] - 1)
        + 7 * states[:, 0] * states[:, 1]
    )
    order = np.argsort(e)
    inverse = np.argsort(order)
    result = SAMHDCResult(
        states, e[order], np.eye(6)[:, order], ((0, 1),), {}, np.array([500.0, 730.0])
    )
    fitted = sam_quadratic_energy_model(result, states, inverse)
    np.testing.assert_allclose(fitted["x_matrix_cm"], [[-2.0, 7.0], [7.0, -3.0]], atol=5.0e-13)


@pytest.mark.parametrize("which", ["cubic", "quartic"])
def test_normal_form_recovers_the_exact_completed_pair_including_degeneracy(which):
    from matrix_trinity import complete_hdc_normal_form

    v = np.array([[0.0, 2 * np.exp(0.7j)], [2 * np.exp(-0.7j), 0.0]])
    for gap in [0.0, 1.0e-10, 0.1, 3.0, 100.0]:
        e = [gap / 2, -gap / 2]
        zero = np.zeros((2, 2))
        normal = complete_hdc_normal_form(
            e, v if which == "cubic" else zero, v if which == "quartic" else zero, mixing_weight=0.5
        )
        pair = complete_hdc_hamiltonian(e, v, zero, mixing_weight=0.5)
        np.testing.assert_allclose(normal.energies_cm, pair.energies_cm, atol=2.0e-14)
        np.testing.assert_allclose(normal.hamiltonian_cm, pair.hamiltonian_cm, atol=2.0e-14)
        assert not normal.diagnostics["quartic_globally_diagonalized"]


def test_normal_form_degenerate_covariance_and_negative_quartic_convergence():
    from matrix_trinity import complete_hdc_normal_form, audit_sam_hdc_convergence

    rng = np.random.default_rng(812)
    e = np.array([0.0, 0.0, 3.0, 3.0, 7.0])
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    v = (a + a.conj().T) * 0.1
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    w = (a + a.conj().T) * 0.01
    q = block_diag(
        np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0],
        np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0],
        np.eye(1),
    )
    first = complete_hdc_normal_form(e, v, w, mixing_weight=0.4)
    rotated = complete_hdc_normal_form(e, q.conj().T @ v @ q, q.conj().T @ w @ q, mixing_weight=0.4)
    np.testing.assert_allclose(
        rotated.hamiltonian_cm, q.conj().T @ first.hamiltonian_cm @ q, atol=1.0e-14
    )
    negative = field(cubic=18.0, quartic=-15.0)
    coarse = solve_sam_hdcpt2(negative, maximum_total_quanta=12)
    fine = solve_sam_hdcpt2(negative, maximum_total_quanta=14)
    audit = audit_sam_hdc_convergence(coarse, fine, levels=[0, 1, 2], energy_tolerance_cm=1.0e-8)
    assert audit["passed"]
    assert fine.diagnostics["bare_potential_unbounded_below_proved"]
    assert not fine.diagnostics["quartic_globally_diagonalized"]


def test_normal_form_negative_quartic_two_surface_amplitudes_have_vpt2_limit():
    from matrix_trinity import vpt2_vibronic_ti

    m = model()
    fi = field(quartic=-15.0)
    ff = field((630.0,), cubic=-9.0, quartic=-7.0)
    errors = []
    for lam in [0.1, 0.05]:
        actual = hdc_vibronic_ti(
            m,
            fi,
            ff,
            final_levels=[0, 1, 3],
            initial_levels=[0, 1],
            initial_populations=[0.7, 0.2],
            maximum_total_quanta=12,
            mechanical_scale=lam,
        )
        scaled_i = replace(fi, cubic_cm=lam * fi.cubic_cm, quartic_cm=lam**2 * fi.quartic_cm)
        scaled_f = replace(ff, cubic_cm=lam * ff.cubic_cm, quartic_cm=lam**2 * ff.quartic_cm)
        perturbative = vpt2_vibronic_ti(
            m,
            scaled_i,
            scaled_f,
            final_states=[[0], [1], [3]],
            initial_states=[[0], [1]],
            initial_populations=[0.7, 0.2],
        )
        errors.append(
            np.linalg.norm(actual["amplitudes"] - perturbative["amplitude_orders_au"].sum(axis=1))
        )
    assert errors[0] / errors[1] > 7.8


def test_normal_form_curvilinear_g1_g2_and_signed_quartic_vpt2_limit():
    f = field((470.0, 730.0), cubic=6.0, quartic=2.0)
    c = f.cubic_cm.copy()
    q = f.quartic_cm.copy()
    q[1, 1, 1, 1] = -5.0
    for key in set(permutations((0, 0, 1))):
        c[key] = 3.0
    g1 = np.zeros((2,) * 3)
    g1[0, 0, 1] = 0.4
    g2 = np.zeros((2,) * 4)
    g2[0, 0, 0, 0] = 0.1
    f = replace(f, cubic_cm=c, quartic_cm=q, metric_first_cm=g1, metric_second_cm=g2)
    wave = sam_vpt2_wavefunction(f, (0, 0))
    errors = []
    for lam in [0.1, 0.05]:
        solved = solve_sam_hdcpt2(f, maximum_total_quanta=8, mechanical_scale=lam)
        approx = np.array(
            [sum(lam**k * wave.orders[k].get(tuple(s), 0) for k in range(3)) for s in solved.basis]
        )
        errors.append(np.linalg.norm(solved.eigenvectors[:, 0] - approx))
    assert errors[0] / errors[1] > 7.8
