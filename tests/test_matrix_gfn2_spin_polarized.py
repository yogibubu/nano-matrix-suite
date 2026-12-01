"""Internal spGFN2 qualification, including an independent tblite reference.

Electronic cases must run on a verified remote compute host.
"""

import numpy as np
import pytest

from matrix_gfn2 import GFN2Calculator, SpinPolarizedGFN2Calculator
from matrix_gfn2.spin_polarized import spin_energy_and_potential, spin_parameter_profile


SYSTEMS = [
    (("H",), (1,), np.zeros((1, 3)), 0, 2),
    (("H", "H"), (1, 1), np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]), 0, 1),
    (("O", "H"), (8, 1), np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]), 0, 2),
    (("O", "O"), (8, 8), np.array([[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]]), 0, 3),
    (
        ("O", "H", "H"),
        (8, 1, 1),
        np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.927297, 0.0]]),
        0,
        1,
    ),
    (("O", "H"), (8, 1), np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]), -1, 1),
    (("Fe",), (26,), np.zeros((1, 3)), 2, 5),
]


def test_spin_parameters_are_pinned_and_cover_h_to_rn():
    profile, fingerprint = spin_parameter_profile()
    assert len(fingerprint) == 64
    assert profile["source_commit"] == "66175172f1e80b899fd67f79128ee27b2be8dafa"
    assert (
        profile["source_sha256"]
        == "2833e0636ae0148d6ffde82b39b7bdf83f7f8034ff08b26b6e90ffd27466e34e"
    )
    assert set(profile["constants"]) == {str(i) for i in range(1, 87)}
    assert profile["constants"]["1"][0] == -0.071625


def test_spin_shell_potential_is_the_energy_derivative_and_spin_reversal_invariant():
    m = np.array([0.8, -0.2])
    block = np.array([[-0.035075, -0.029538], [-0.029538, -0.02785]])
    blocks = ((np.array([0, 1]), block),)
    energy, potential = spin_energy_and_potential(m, blocks)
    for i in range(2):
        step = np.eye(2)[i] * 1.0e-5
        derivative = (
            spin_energy_and_potential(m + step, blocks)[0]
            - spin_energy_and_potential(m - step, blocks)[0]
        ) / 2.0e-5
        assert derivative == pytest.approx(potential[i], abs=1.0e-11)
    reversed_energy, reversed_potential = spin_energy_and_potential(-m, blocks)
    assert reversed_energy == pytest.approx(energy, abs=1.0e-15)
    np.testing.assert_allclose(reversed_potential, -potential, atol=1.0e-15)


@pytest.mark.parametrize("atoms,numbers,xyz,charge,multiplicity", SYSTEMS)
def test_internal_spgfn2_matches_independent_tblite(atoms, numbers, xyz, charge, multiplicity):
    Calculator = pytest.importorskip("tblite.interface").Calculator

    internal = SpinPolarizedGFN2Calculator(atoms, charge=charge, multiplicity=multiplicity)
    result = internal.evaluate(xyz)
    reference = Calculator(
        "GFN2-xTB", np.asarray(numbers), xyz / 0.529177210903, charge=charge, uhf=multiplicity - 1
    )
    reference.set("verbosity", 0)
    reference.set("accuracy", 0.01)
    reference.add("spin-polarization", 1.0)
    external = reference.singlepoint()
    assert result.energy_hartree == pytest.approx(float(external.get("energy")), abs=2.0e-7)
    np.testing.assert_allclose(result.charges_electron, external.get("charges"), atol=2.0e-6)
    reference_orders = external.get("bond-orders")
    if reference_orders.ndim == 3:
        # tblite's dictionary C API fills a raw Fortran (atom,atom,spin)
        # buffer; the Python binding allocates it with C strides. Decode
        # that storage order before selecting its total (not spin) channel.
        reference_orders = reference_orders.ravel(order="K").reshape(
            reference_orders.shape, order="F"
        )[:, :, 0]
    np.testing.assert_allclose(result.bond_orders, reference_orders, atol=2.0e-6)
    assert sum(result.charges_electron) == pytest.approx(charge, abs=1.0e-7)
    assert sum(result.spin_populations) == pytest.approx(multiplicity - 1, abs=1.0e-7)
    assert result.density_residual < 1.0e-8
    assert result.gradient_computed
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr, external.get("gradient"), atol=2.0e-6
    )


def test_closed_shell_limit_preserves_standard_gfn2_energy_and_populations():
    atoms, _, xyz, charge, multiplicity = SYSTEMS[4]
    spin = SpinPolarizedGFN2Calculator(atoms, charge=charge, multiplicity=multiplicity).evaluate(
        xyz
    )
    standard = GFN2Calculator(atoms).evaluate(xyz, compute_gradient=False)
    assert spin.spin_energy_hartree == pytest.approx(0.0, abs=1.0e-14)
    assert spin.energy_hartree == pytest.approx(standard.energy_hartree, abs=2.0e-7)
    np.testing.assert_allclose(spin.spin_populations, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(spin.charges_electron, standard.charges_electron, atol=2.0e-6)


def test_open_shell_has_independent_alpha_beta_orbitals_and_negative_induced_spin():
    result = SpinPolarizedGFN2Calculator(("O", "H"), multiplicity=2).evaluate(SYSTEMS[2][2])
    assert np.linalg.norm(result.density_alpha - result.density_beta) > 0.1
    assert np.max(abs(result.orbital_energies_alpha - result.orbital_energies_beta)) > 1.0e-3
    # Induced beta spin on H is absent from an occupation-only restricted picture.
    assert result.spin_populations[0] > 1.0 and result.spin_populations[1] < 0.0
    assert result.spin_energy_hartree < 0.0
    assert np.isfinite(result.gradient_hartree_per_bohr).all()


def test_spin_method_and_parameter_fingerprint_survive_oracle_cache(tmp_path):
    from matrix_oracle import create_population_workflow
    from matrix_qm.xtb_population import xtb_population_from_dict

    workflow = create_population_workflow(method="matrix-spgfn2", cache_directory=tmp_path)
    calculation = workflow.calculate("OH", ("O", "H"), SYSTEMS[2][2], multiplicity=2)
    restored = create_population_workflow(method="matrix-spgfn2", cache_directory=tmp_path)
    cached = restored.calculate("OH-restored", ("O", "H"), SYSTEMS[2][2], multiplicity=2)
    assert cached.cache_key == calculation.cache_key
    assert cached.request["method"] == "MATRIX-spGFN2"
    assert cached.observables.spin_model == "Mulliken/unrestricted-collinear"
    payload = cached.observables.to_dict(source="ORACLE/MATRIX-spGFN2")
    assert xtb_population_from_dict(payload).spin_parameter_sha256 == spin_parameter_profile()[1]
    standard = create_population_workflow().calculate(
        "OH", ("O", "H"), SYSTEMS[2][2], multiplicity=2
    )
    assert standard.cache_key != cached.cache_key
    assert standard.energy_hartree != pytest.approx(cached.energy_hartree, abs=1.0e-4)


def test_variant_rejects_cm5_and_finite_temperature_sparse_sp2():
    calc = SpinPolarizedGFN2Calculator(("H",), multiplicity=2)
    with pytest.raises(ValueError, match="CM5"):
        calc.evaluate(np.zeros((1, 3)), compute_cm5=True)
    with pytest.raises(ValueError, match="zero-temperature"):
        SpinPolarizedGFN2Calculator(("H",), multiplicity=2, density_solver="sparse-sp2").evaluate(
            np.zeros((1, 3))
        )


def test_oracle_cli_serializes_unrestricted_spin_and_provenance(tmp_path):
    from matrix_oracle.cli import main
    from matrix_qm.xtb_population import read_xtb_population_section

    source, output = tmp_path / "OH.xyz", tmp_path / "OH.xyzin"
    source.write_text("2\nOH radical\nO 0 0 0\nH .97 0 0\n")
    main(
        [
            "analyze",
            str(source),
            "-o",
            str(output),
            "--population-method",
            "matrix-spgfn2",
            "--multiplicity",
            "2",
            "--cartesian-symmetrization",
            "retain",
        ]
    )
    population, provenance = read_xtb_population_section(output)
    assert provenance == "ORACLE/MATRIX-spGFN2"
    assert population.method == "MATRIX-spGFN2"
    assert population.spin_populations[1] < 0.0
    assert population.spin_parameter_sha256 == spin_parameter_profile()[1]


def test_explicit_broken_symmetry_seed_preserves_zero_total_spin():
    xyz = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    calculator = SpinPolarizedGFN2Calculator(("H", "H"))
    broken = calculator.evaluate(
        xyz, initial_density_matrices=(np.diag([1.0, 0.0]), np.diag([0.0, 1.0]))
    )
    symmetric = SpinPolarizedGFN2Calculator(("H", "H")).evaluate(xyz)
    assert sum(broken.spin_populations) == pytest.approx(0.0, abs=1.0e-8)
    assert broken.spin_populations[0] > 0.9 and broken.spin_populations[1] < -0.9
    assert broken.energy_hartree < symmetric.energy_hartree


@pytest.mark.parametrize("solvent", [None, "water"])
def test_complete_analytic_spin_hessian_matches_gradient_response(solvent):
    from tblite.interface import Calculator

    xyz = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    options = dict(
        multiplicity=2,
        scf_wavefunction_tolerance_electron=1.0e-11,
        scf_energy_tolerance_hartree=1.0e-13,
        maximum_scf_iterations=500,
    )
    if solvent is not None:
        options["alpb_solvent"] = solvent
    calculator = SpinPolarizedGFN2Calculator(("O", "H"), **options)
    result, hessian = calculator.evaluate_hessian(xyz)
    reference = Calculator("GFN2-xTB", np.array([8, 1]), xyz / 0.529177210903, uhf=1)
    reference.set("verbosity", 0)
    reference.set("accuracy", 0.001)
    reference.add("spin-polarization", 1.0)
    if solvent is not None:
        reference.add("alpb-solvation", solvent)
    external = reference.singlepoint()
    assert result.energy_hartree == pytest.approx(float(external.get("energy")), abs=2.0e-7)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr, external.get("gradient"), atol=2.0e-6
    )
    direction = np.array([[0.13, 0.22, -0.17], [0.31, -0.11, 0.07]])
    direction /= np.linalg.norm(direction)
    step = 2.0e-4
    # A longitudinal component rules out an exact sign-reversing symmetry.
    plus = SpinPolarizedGFN2Calculator(("O", "H"), **options).evaluate(
        xyz + step * 0.529177210903 * direction
    )
    minus = SpinPolarizedGFN2Calculator(("O", "H"), **options).evaluate(
        xyz - step * 0.529177210903 * direction
    )
    numerical = (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2 * step)
    np.testing.assert_allclose(
        hessian.hessian_hartree_per_bohr2 @ direction.ravel(), numerical.ravel(), atol=3.0e-6
    )
    assert hessian.reciprocity_error_hartree_per_bohr2 < 3.0e-6
    assert hessian.translational_residual_hartree_per_bohr2 < 3.0e-6


@pytest.mark.parametrize("solvent", [None, "water"])
@pytest.mark.parametrize("solver", ["sparse-sp2", "sparse-eigsh"])
def test_sparse_two_channel_spin_gradient_and_analytic_hessian(solvent, solver, monkeypatch):
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix

    xyz = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    options = dict(charge=1, multiplicity=2, temperature_kelvin=0.0)
    if solvent is not None:
        options["alpb_solvent"] = solvent
    dense_calculator = SpinPolarizedGFN2Calculator(("H", "H"), **options)
    dense, reference_hessian = dense_calculator.evaluate_hessian(xyz)
    sparse_calculator = SpinPolarizedGFN2Calculator(("H", "H"), density_solver=solver, **options)
    # The production sparse SCF and gradient must not materialize an AO matrix.
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SparseSymmetricMatrix, "to_dense", lambda self: pytest.fail("sparse AO densification")
        )
        sparse = sparse_calculator.evaluate(xyz)
    assert sparse.density_solver == f"unrestricted-{solver}"
    assert isinstance(sparse.density_alpha, SparseSymmetricMatrix)
    np.testing.assert_allclose(
        sparse.gradient_hartree_per_bohr, dense.gradient_hartree_per_bohr, atol=2.0e-7
    )
    assert sparse.energy_hartree == pytest.approx(dense.energy_hartree, abs=2.0e-7)
    np.testing.assert_allclose(sparse.spin_populations, dense.spin_populations, atol=2.0e-7)
    # Full Cartesian curvature uses a separately certified dense AO response
    # workspace, without rerunning or replacing the sparse SCF.
    from matrix_gfn2.spin_hessian import analytic_spin_hessian

    hessian = analytic_spin_hessian(sparse_calculator, xyz, sparse)
    assert hessian.scf_density_solver == f"unrestricted-{solver}"
    assert hessian.canonicalization_error < 1.0e-7
    np.testing.assert_allclose(
        hessian.hessian_hartree_per_bohr2, reference_hessian.hessian_hartree_per_bohr2, atol=3.0e-6
    )


def test_oracle_cli_native_solvent_and_sparse_settings_are_preserved(tmp_path):
    from matrix_oracle.cli import main
    from matrix_qm.xtb_population import read_xtb_population_section

    source, output = tmp_path / "H2.xyz", tmp_path / "H2.xyzin"
    source.write_text("2\nH2+\nH 0 0 0\nH .74 0 0\n")
    main(
        [
            "analyze",
            str(source),
            "-o",
            str(output),
            "--population-method",
            "matrix-spgfn2",
            "--charge",
            "1",
            "--multiplicity",
            "2",
            "--population-solvent",
            "water",
            "--population-density-solver",
            "sparse-sp2",
            "--population-temperature",
            "0",
            "--cartesian-symmetrization",
            "retain",
        ]
    )
    population, _ = read_xtb_population_section(output)
    assert population.density_solver == "unrestricted-sparse-sp2"
    assert population.calculation_request["executor_settings"]["alpb_solvent"] == "water"
    assert population.calculation_request["executor_settings"]["temperature_kelvin"] == 0.0


@pytest.mark.parametrize("solvent", [None, "water"])
def test_polyatomic_spin_hessian_contains_complete_nuclear_and_solvent_terms(solvent):
    xyz = np.array(
        [[0.0, 0.0, 0.02], [1.08, 0.01, 0.0], [-0.54, 0.935307, -0.01], [-0.54, -0.935307, 0.0]]
    )
    options = dict(
        multiplicity=2,
        scf_wavefunction_tolerance_electron=1.0e-11,
        scf_energy_tolerance_hartree=1.0e-13,
        maximum_scf_iterations=500,
    )
    if solvent:
        options["alpb_solvent"] = solvent
    result, hessian = SpinPolarizedGFN2Calculator(("C", "H", "H", "H"), **options).evaluate_hessian(
        xyz
    )
    direction = np.random.default_rng(812).normal(size=xyz.shape)
    direction /= np.linalg.norm(direction)
    step = 2.0e-4
    plus = SpinPolarizedGFN2Calculator(("C", "H", "H", "H"), **options).evaluate(
        xyz + step * 0.529177210903 * direction
    )
    minus = SpinPolarizedGFN2Calculator(("C", "H", "H", "H"), **options).evaluate(
        xyz - step * 0.529177210903 * direction
    )
    numerical = (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2 * step)
    np.testing.assert_allclose(
        hessian.hessian_hartree_per_bohr2 @ direction.ravel(), numerical.ravel(), atol=3.0e-6
    )
    assert hessian.reciprocity_error_hartree_per_bohr2 < 3.0e-6
    assert hessian.translational_residual_hartree_per_bohr2 < 3.0e-6
    assert hessian.method.startswith("analytic-collinear-spin")
    assert result.gradient_computed


def test_sparse_polyatomic_spin_matches_dense_without_dense_ao_allocations(monkeypatch):
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix

    xyz = np.array(
        [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.935307, 0.0], [-0.54, -0.935307, 0.0]]
    )
    atoms = ("C", "H", "H", "H")
    options = dict(multiplicity=2, temperature_kelvin=0.0)
    reference = SpinPolarizedGFN2Calculator(atoms, **options).evaluate(xyz)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SparseSymmetricMatrix, "to_dense", lambda self: pytest.fail("sparse AO densification")
        )
        result = SpinPolarizedGFN2Calculator(
            atoms, density_solver="sparse-sp2", **options
        ).evaluate(xyz)
    assert result.energy_hartree == pytest.approx(reference.energy_hartree, abs=2.0e-7)
    np.testing.assert_allclose(result.charges_electron, reference.charges_electron, atol=2.0e-6)
    np.testing.assert_allclose(result.spin_populations, reference.spin_populations, atol=2.0e-6)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr, reference.gradient_hartree_per_bohr, atol=2.0e-6
    )


def test_dense_and_sparse_integral_support_share_the_explicit_cutoff(monkeypatch):
    from matrix_gfn2.locality import LocalityPolicy

    # Preparation-only regression for the large-system discrepancy: the
    # explicit scientific cutoff wins over a legacy experimental environment.
    monkeypatch.setenv("MATRIX_EXPERIMENTAL_AO_PAIR_CUTOFF_BOHR", "2.0")
    xyz = np.array([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0], [8.9, 0.1, 0.0]])
    calculator = SpinPolarizedGFN2Calculator(("H", "H", "H"), multiplicity=2)
    coordinates = xyz / 0.529177210903
    dense = calculator.base._model(coordinates)
    sparse = calculator.base._model_sparse(
        coordinates, locality_policy=LocalityPolicy(buffer_hops=2)
    )
    np.testing.assert_allclose(sparse.overlap.to_dense(), dense[1], atol=1.0e-12)
    np.testing.assert_allclose(sparse.core.to_dense(), dense[4], atol=1.0e-10)
    assert dense[1][0, 1] != 0.0
