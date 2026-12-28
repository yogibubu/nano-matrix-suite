from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from matrix_rovib import (
    ElectronSpin,
    LAMRotationSurface,
    NativeRotorParameters,
    NuclearSpin,
    NuclearSpinSpinCoupling,
    SpinHyperfineModel,
    coupled_nuclear_spin_paths,
    diagonalize_rotor,
    nuclear_coupling_transform,
    read_spin_hyperfine_model,
    read_spin_hyperfine_section,
    read_lam_rotation_surface,
    solve_spin_hyperfine_rotor,
    solve_lam_rotation,
    solve_spin_hyperfine_lam_rotation,
    spin_hyperfine_lam_transitions,
    spin_hyperfine_transitions,
    spin_hyperfine_native_available,
    write_spin_hyperfine_model,
    write_spin_hyperfine_result,
    write_spin_hyperfine_section,
    write_lam_rotation_surface,
)
from matrix_rovib.spin_hyperfine import _quadrupole_scalar_factor
from matrix_rovib.vendor.wmsrot_engine import exact_hfs_scalar_coupling_factor, W3J
from tools.validation.validate_lock_ho2 import validate_ho2


PARAMETERS = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)


def test_ho2_literature_spectrum_is_reproduced_without_refitting():
    report = validate_ho2()
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads(
        (root / "tests/fixtures/lock/ho2_chance_1995.json").read_text(encoding="utf-8")
    )
    for payload, schema_name in (
        (fixture, "matrix.lock.literature_validation.v1.json"),
        (report, "matrix.lock.literature_validation_result.v1.json"),
    ):
        schema = json.loads((root / "docs/schemas" / schema_name).read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(payload)

    assert report["passed"] is True
    assert report["metrics"]["line_count"] == 6
    assert report["metrics"]["rms_residual_MHz"] == pytest.approx(
        0.072878, abs=1.0e-6
    )
    assert report["metrics"]["maximum_absolute_residual_MHz"] < 0.20


def test_three_nuclear_spin_coupling_transform_is_complete_and_unitary():
    product, coupled, transform = nuclear_coupling_transform((2, 2, 1))

    assert len(product) == 18
    assert len(coupled) == 18
    assert transform.T @ transform == pytest.approx(np.eye(18), abs=4.0e-15)
    assert coupled_nuclear_spin_paths((2, 2, 1)) == (
        (2, 0, 1),
        (2, 2, 1),
        (2, 2, 3),
        (2, 4, 3),
        (2, 4, 5),
    )


@pytest.mark.parametrize(
    ("N", "Np", "two_I", "two_F"),
    ((1, 1, 2, 0), (1, 1, 2, 2), (1, 1, 2, 4), (1, 2, 2, 2), (1, 2, 2, 4)),
)
def test_native_one_nucleus_quadrupole_recoupling_matches_reference_engine(
    N, Np, two_I, two_F
):
    native = _quadrupole_scalar_factor(
        N,
        Np,
        0,
        2 * N,
        2 * Np,
        (two_I,),
        (two_I,),
        two_F,
        (two_I,),
        0,
    )
    reference = exact_hfs_scalar_coupling_factor(
        N,
        Np,
        0.5 * two_I,
        0.5 * two_I,
        0.5 * two_F,
        [{"I": 0.5 * two_I}],
        1,
    )

    # The reference recouples a unit-reduced nuclear tensor. The current
    # owner reports spectroscopic Cartesian chi, fixed independently by the
    # stretched-state expectation chi/4. Use the reference Wigner evaluator
    # to convert units before comparing the recoupling coefficients.
    normalization = 1.0 / (6.0 * W3J(two_I, 4, two_I, -two_I, 0, two_I))
    assert native == pytest.approx(reference * normalization, abs=5.0e-15)


@pytest.mark.parametrize("active_index", (0, 1))
def test_native_two_nucleus_recoupling_matches_reference_engine(active_index):
    spins = (2, 3)
    nuclei = [{"I": 1.0}, {"I": 1.5}]
    native = _quadrupole_scalar_factor(
        1,
        1,
        0,
        2,
        2,
        (2, 3),
        (2, 1),
        3,
        spins,
        active_index,
    )
    reference = exact_hfs_scalar_coupling_factor(
        1,
        1,
        1.5,
        0.5,
        1.5,
        nuclei,
        active_index + 1,
    )

    two_I = spins[active_index]
    normalization = 1.0 / (6.0 * W3J(two_I, 4, two_I, -two_I, 0, two_I))
    assert native == pytest.approx(reference * normalization, abs=5.0e-15)


def test_zero_spin_model_reproduces_native_rotor_blocks():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(),
        n_values=(0, 1, 2),
        diagonalizer_backend="numpy",
    )

    assert tuple(block.two_F for block in result.blocks) == (0, 2, 4)
    for block in result.blocks:
        N = block.two_F // 2
        assert block.energies_MHz == pytest.approx(
            diagonalize_rotor(PARAMETERS, N).energies_MHz,
            abs=2.0e-11,
        )


def test_electron_spin_rotation_has_exact_case_b_doublet_shifts():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=100.0)
        ),
        n_values=(1,),
        diagonalizer_backend="numpy",
    )
    by_f = {block.two_F: block for block in result.blocks}
    parent = diagonalize_rotor(PARAMETERS, 1).energies_MHz

    assert by_f[1].energies_MHz == pytest.approx(parent - 100.0, abs=2.0e-11)
    assert by_f[3].energies_MHz == pytest.approx(parent + 50.0, abs=2.0e-11)


def test_fermi_contact_has_exact_s_half_i_half_singlet_triplet_limit():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            nuclei=(NuclearSpin("H", 1, fermi_contact_MHz=100.0),),
            electron=ElectronSpin(two_S=1),
        ),
        n_values=(0,),
        diagonalizer_backend="numpy",
    )
    by_f = {block.two_F: block for block in result.blocks}

    assert by_f[0].energies_MHz == pytest.approx([-75.0], abs=2.0e-12)
    assert by_f[2].energies_MHz == pytest.approx([25.0], abs=2.0e-12)


def test_isotropic_nuclear_spin_rotation_has_exact_vector_coupling_limit():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            nuclei=(NuclearSpin("14N", 2, isotropic_nuclear_spin_rotation_MHz=10.0),)
        ),
        n_values=(1,),
        diagonalizer_backend="numpy",
    )
    parent = diagonalize_rotor(PARAMETERS, 1).energies_MHz
    shifts = {0: -20.0, 2: -10.0, 4: 10.0}

    for block in result.blocks:
        assert block.energies_MHz == pytest.approx(parent + shifts[block.two_F], abs=2.0e-11)


def test_isotropic_nuclear_spin_spin_has_exact_singlet_triplet_limit():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            nuclei=(NuclearSpin("H-a", 1), NuclearSpin("H-b", 1)),
            nuclear_spin_spin=(NuclearSpinSpinCoupling("H-a", "H-b", 100.0),),
        ),
        n_values=(0,),
        diagonalizer_backend="numpy",
    )
    by_f = {block.two_F: block for block in result.blocks}

    assert by_f[0].energies_MHz == pytest.approx([-75.0], abs=2.0e-12)
    assert by_f[2].energies_MHz == pytest.approx([25.0], abs=2.0e-12)


def test_all_anisotropic_spin_terms_form_qualified_hermitian_blocks():
    model = SpinHyperfineModel(
        nuclei=(
            NuclearSpin(
                "14N",
                2,
                quadrupole_tensor_MHz=(2.0, -1.0, -1.0, 0.2, 0.1, -0.1),
                electron_nuclear_dipolar_tensor_MHz=(-1.0, -1.0, 2.0, 0.1, 0.2, 0.3),
            ),
            NuclearSpin("H", 1),
        ),
        electron=ElectronSpin(
            two_S=2,
            anisotropic_spin_rotation_tensor_MHz=(10.0, -5.0, -5.0, 1.0, 2.0, 3.0),
            zero_field_splitting_tensor_MHz=(-10.0, -10.0, 20.0, 0.5, 0.3, 0.2),
        ),
        nuclear_spin_spin=(
            NuclearSpinSpinCoupling(
                "14N", "H", 0.2, (-0.1, -0.1, 0.2, 0.01, 0.02, 0.03)
            ),
        ),
    )

    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        model,
        n_values=(0, 1, 2),
        levels_per_f=12,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )

    assert result.maximum_hermiticity_error_MHz < 1.0e-10
    assert result.maximum_scaled_residual < 1.0e-11
    assert max(block.orthogonality_error for block in result.blocks) < 1.0e-10


def test_hyperfine_intensities_obey_f_selection_rule_and_are_normalized():
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            nuclei=(NuclearSpin("H", 1, fermi_contact_MHz=25.0),),
            electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=80.0),
        ),
        n_values=(0, 1),
        diagonalizer_backend="numpy",
    )
    lines = spin_hyperfine_transitions(result, (1.0, 0.0, 0.0), temperature_K=5.0)

    assert lines
    assert max(line.relative_intensity for line in lines) == pytest.approx(100.0)
    assert all(abs(line.upper_two_F - line.lower_two_F) <= 2 for line in lines)
    assert all(not (line.upper_two_F == line.lower_two_F == 0) for line in lines)


def test_lam_contraction_matches_constant_rigid_rotor_limit_and_contracts_dipole(tmp_path):
    q = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    spin_surface = np.broadcast_to(
        (10.0, -5.0, -5.0, 1.0, 2.0, 3.0), (8, 6)
    )
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(8),
        F_MHz=np.full((8, 1, 1), 100.0),
        rho=np.zeros((8, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (8, 3, 3)),
        periodic=(True,),
        dipole_au=np.broadcast_to((1.0, 0.0, 0.0), (8, 3)),
        spin_tensor_surfaces_MHz={
            "electron.anisotropic_spin_rotation_tensor_MHz": spin_surface,
            "electron.isotropic_spin_rotation_MHz": np.full(8, 20.0),
        },
    )
    restored_surface = read_lam_rotation_surface(
        write_lam_rotation_surface(tmp_path / "spin-surface.npz", surface)
    )
    assert restored_surface.spin_tensor_surfaces_MHz is not None
    assert restored_surface.spin_tensor_surfaces_MHz[
        "electron.anisotropic_spin_rotation_tensor_MHz"
    ] == pytest.approx(spin_surface)
    surface = restored_surface
    lam = solve_lam_rotation(
        surface, j_values=(0, 1, 2), lam_state_count=1, diagonalizer_backend="numpy"
    )
    model = SpinHyperfineModel(electron=ElectronSpin(two_S=1))
    contracted = solve_spin_hyperfine_lam_rotation(
        surface,
        lam,
        model,
        levels_per_f=12,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    rigid = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            electron=ElectronSpin(
                two_S=1,
                isotropic_spin_rotation_MHz=20.0,
                anisotropic_spin_rotation_tensor_MHz=(10.0, -5.0, -5.0, 1.0, 2.0, 3.0),
            )
        ),
        n_values=(0, 1, 2),
        levels_per_f=12,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )

    for expected, observed in zip(rigid.blocks, contracted.blocks, strict=True):
        assert observed.energies_MHz == pytest.approx(expected.energies_MHz, abs=8.0e-11)
    lines = spin_hyperfine_lam_transitions(surface, lam, contracted, temperature_K=5.0)
    assert lines
    assert max(line.relative_intensity for line in lines) == pytest.approx(100.0)


def test_spin_lam_momentum_coupling_is_hermitian_and_active_in_production_solver():
    q = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=1_000.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((12, 1, 1), 290_000.0),
        rho=np.zeros((12, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([84_000.0, 10_100.0, 9_400.0]), (12, 3, 3)),
        periodic=(True,),
    )
    lam = solve_lam_rotation(
        surface, j_values=(0, 1), lam_state_count=4, diagonalizer_backend="numpy"
    )
    reference = solve_spin_hyperfine_lam_rotation(
        surface,
        lam,
        SpinHyperfineModel(electron=ElectronSpin(two_S=1)),
        levels_per_f=16,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    coupled = solve_spin_hyperfine_lam_rotation(
        surface,
        lam,
        SpinHyperfineModel(
            electron=ElectronSpin(
                two_S=1,
                spin_lam_momentum_vectors_MHz=((0.0, 0.0, -2_038.0),),
            )
        ),
        levels_per_f=16,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )

    assert coupled.maximum_hermiticity_error_MHz < 1.0e-9
    assert coupled.maximum_scaled_residual < 1.0e-10
    assert any(
        not np.allclose(observed.energies_MHz, expected.energies_MHz)
        for expected, observed in zip(reference.blocks, coupled.blocks, strict=True)
    )


def test_matrix_free_parallel_f_blocks_match_dense_contracted_solver():
    q = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=400.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((12, 1, 1), 1_200.0),
        rho=np.zeros((12, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (12, 3, 3)),
        periodic=(True,),
    )
    lam = solve_lam_rotation(
        surface, j_values=(0, 1, 2), lam_state_count=4, diagonalizer_backend="numpy"
    )
    model = SpinHyperfineModel(
        electron=ElectronSpin(
            two_S=1,
            isotropic_spin_rotation_MHz=37.0,
            anisotropic_spin_rotation_tensor_MHz=(8.0, -3.0, -5.0, 0.4, 0.7, -0.2),
        )
    )
    dense = solve_spin_hyperfine_lam_rotation(
        surface, lam, model, levels_per_f=3, matrix_free=False,
        assembly_backend="python", diagonalizer_backend="numpy",
    )
    iterative = solve_spin_hyperfine_lam_rotation(
        surface, lam, model, levels_per_f=3, matrix_free=True, workers=2,
    )

    for expected, observed in zip(dense.blocks, iterative.blocks, strict=True):
        assert observed.assembly_backend == "matrix-free"
        assert observed.diagonalizer_backend == "scipy-arpack-matrix-free"
        assert observed.energies_MHz == pytest.approx(expected.energies_MHz, abs=2.0e-7)
        assert observed.maximum_scaled_residual < 2.0e-10


def test_three_quadrupolar_nuclei_produce_qualified_hermitian_blocks():
    model = SpinHyperfineModel(
        nuclei=(
            NuclearSpin("14N-a", 2, (2.0, -1.0, -1.0, 0.2, 0.1, -0.1)),
            NuclearSpin("14N-b", 2, (1.5, -0.5, -1.0, 0.1, 0.0, 0.05)),
            NuclearSpin("D", 2, (0.3, -0.1, -0.2, 0.0, 0.02, 0.01)),
        )
    )

    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        model,
        n_values=(0, 1, 2),
        f_max=2,
        levels_per_f=12,
        diagonalizer_backend="numpy",
    )

    assert {block.two_F for block in result.blocks} == {0, 2, 4}
    assert result.maximum_hermiticity_error_MHz < 1.0e-12
    assert result.maximum_scaled_residual < 1.0e-11
    assert max(block.orthogonality_error for block in result.blocks) < 1.0e-10


@pytest.mark.skipif(
    not spin_hyperfine_native_available(), reason="compiled LOCK spin kernel is unavailable"
)
def test_compiled_multinuclear_assembly_matches_python_reference():
    model = SpinHyperfineModel(
        nuclei=(
            NuclearSpin(
                "14N-a",
                2,
                (2.0, -1.0, -1.0, 0.2, 0.1, -0.1),
                electron_nuclear_dipolar_tensor_MHz=(-1.0, -1.0, 2.0, 0.1, 0.2, 0.3),
            ),
            NuclearSpin("14N-b", 2, (1.5, -0.5, -1.0, 0.1, 0.0, 0.05)),
            NuclearSpin("D", 2, (0.3, -0.1, -0.2, 0.0, 0.02, 0.01)),
        ),
        electron=ElectronSpin(
            two_S=2,
            isotropic_spin_rotation_MHz=80.0,
            anisotropic_spin_rotation_tensor_MHz=(10.0, -5.0, -5.0, 1.0, 2.0, 3.0),
            zero_field_splitting_tensor_MHz=(-10.0, -10.0, 20.0, 0.5, 0.3, 0.2),
        ),
        nuclear_spin_spin=(
            NuclearSpinSpinCoupling(
                "14N-a", "14N-b", 0.2, (-0.1, -0.1, 0.2, 0.01, 0.02, 0.03)
            ),
        ),
    )
    arguments = dict(
        n_values=(0, 1, 2),
        f_max=2,
        levels_per_f=12,
        diagonalizer_backend="numpy",
    )

    reference = solve_spin_hyperfine_rotor(
        PARAMETERS, model, assembly_backend="python", **arguments
    )
    compiled = solve_spin_hyperfine_rotor(
        PARAMETERS, model, assembly_backend="compiled", **arguments
    )
    parallel = solve_spin_hyperfine_rotor(
        PARAMETERS, model, assembly_backend="compiled", workers=3, **arguments
    )

    assert tuple(block.two_F for block in compiled.blocks) == tuple(
        block.two_F for block in reference.blocks
    )
    for expected, observed, concurrent in zip(
        reference.blocks, compiled.blocks, parallel.blocks, strict=True
    ):
        assert observed.assembly_backend == "lock-cpp-spin"
        assert observed.energies_MHz == pytest.approx(expected.energies_MHz, abs=2.0e-11)
        assert concurrent.energies_MHz == pytest.approx(observed.energies_MHz, abs=2.0e-11)
        assert observed.maximum_scaled_residual < 1.0e-11


def test_spin_hyperfine_model_and_result_match_public_schemas(tmp_path):
    schema_dir = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    model = SpinHyperfineModel(
        nuclei=(NuclearSpin("14N", 2, (2.0, -1.0, -1.0, 0.0, 0.0, 0.0)),),
        electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=80.0),
    )
    model_path = write_spin_hyperfine_model(tmp_path / "model.json", model)
    restored = read_spin_hyperfine_model(model_path)
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        restored,
        n_values=(0, 1),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    result_path = write_spin_hyperfine_result(
        tmp_path / "levels.json",
        result,
        model_path=model_path,
        rotational_path="molecule.xyzin",
    )

    assert restored == model
    xyzin = tmp_path / "embedded.xyzin"
    xyzin.write_text("1\nembedded model\nH 0 0 0\n", encoding="utf-8")
    write_spin_hyperfine_section(xyzin, model)
    assert read_spin_hyperfine_section(xyzin) == model
    for artifact, schema_name in (
        (model_path, "matrix.lock.spin_hyperfine.v1.json"),
        (result_path, "matrix.lock.spin_hyperfine_result.v1.json"),
    ):
        schema = json.loads((schema_dir / schema_name).read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(json.loads(artifact.read_text(encoding="utf-8")))


def test_matrix_lock_spin_hyperfine_cli_writes_qualified_levels(tmp_path, capsys):
    from matrix_cli import main as matrix_main

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "\n".join(
            (
                "1",
                "LOCK spin test",
                "H 0 0 0",
                "",
                "#ROTATIONAL",
                "rotor_type = asymmetric",
                "representation = Ir",
                "A_MHz = 10000.0",
                "B_MHz = 6000.0",
                "C_MHz = 4000.0",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    model_path = write_spin_hyperfine_model(
        tmp_path / "model.json",
        SpinHyperfineModel(
            nuclei=(NuclearSpin("14N", 2, (2.0, -1.0, -1.0, 0.0, 0.0, 0.0)),),
            electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=80.0),
        ),
    )
    output = tmp_path / "levels.json"

    status = matrix_main(
        [
            "lock",
            "spin-hyperfine",
            str(xyzin),
            str(model_path),
            "--out",
            str(output),
            "--n-max",
            "1",
            "--dipole-debye",
            "1.0",
            "0.0",
            "0.0",
            "--assembly-backend",
            "python",
            "--diagonalizer-backend",
            "numpy",
        ],
        repo_root=Path(__file__).resolve().parents[1],
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert status == 0
    assert payload["schema"] == "matrix.lock.spin_hyperfine_result.v1"
    assert payload["maximum_scaled_residual"] < 1.0e-11
    assert payload["transitions"]
    assert any(
        line["lower_N"] == 0 and line["upper_N"] == 1
        for line in payload["transitions"]
    )
    assert "Wrote LOCK spin/hyperfine levels" in capsys.readouterr().out


@pytest.mark.parametrize('two_F,shift',[(0,-.5),(2,.25),(4,-.05)])
def test_axial_n1_i1_quadrupole_has_absolute_spectroscopic_scale(two_F,shift):
    # Closed first-order diatomic result for chi_aa=1 MHz, N=I=1,
    # C=F(F+1)-I(I+1)-N(N+1):
    # E_Q=-[3 C(C+1)/4-I(I+1)N(N+1)]/[2 I(2I-1)(2N-1)(2N+3)].
    rotor=NativeRotorParameters(A_MHz=1e6,B_MHz=1000.,C_MHz=1000.)
    model=SpinHyperfineModel(nuclei=(NuclearSpin('N',2,
        quadrupole_tensor_MHz=(1.,-.5,-.5,0.,0.,0.)),))
    result=solve_spin_hyperfine_rotor(rotor,model,n_values=(1,),diagonalizer_backend='numpy')
    block=next(b for b in result.blocks if b.two_F==two_F)
    assert block.energies_MHz[0]-2000.==pytest.approx(shift,abs=1e-8)
