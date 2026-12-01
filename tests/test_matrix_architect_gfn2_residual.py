from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_architect.gfn2_residual import (
    Gfn2ResidualFitRequest, _aligned_hessian, _morse_alpha_from_derivatives,
    fit_gfn2_residual_zaff,
)
from matrix_architect.model import evaluate_force_field, load_force_field, validate_force_field_derivatives
from matrix_chem import read_xyzin_geometry
from matrix_chem.topology.elements import atomic_symbol
from matrix_core import load_keymaker_protocol_library, toolchain_artifact
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
from matrix_link.gfn2_zaff_composite import Gfn2ZaffCompositeSession
from matrix_oracle.keymaker_handoff import analyze_and_freeze
from matrix_qm import hessian_input_from_engine
from matrix_smith.definition import write_gicforge_build_sections
from matrix_switch.keymaker_handoff import normalize_source


def test_hessian_alignment_preserves_a_rotated_cartesian_field() -> None:
    source = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    rotation = np.array(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    target = source @ rotation
    hessian = np.diag(np.arange(1.0, 10.0))
    aligned, rmsd = _aligned_hessian(source, target, hessian)
    transform = np.kron(np.eye(3), rotation.T)
    np.testing.assert_allclose(aligned, transform @ hessian @ transform.T, atol=1.0e-12)
    assert rmsd < 1.0e-12


def test_gfn2_morse_alpha_uses_its_own_third_derivative() -> None:
    gradient, curvature, alpha = 0.013, 1.42, 2.5
    cubic = -3.0 * alpha * curvature - 2.0 * alpha**2 * gradient
    assert np.isclose(_morse_alpha_from_derivatives(gradient, curvature, cubic), alpha)


def test_gfn2_energy_only_matches_full_energy_without_gradient(monkeypatch) -> None:
    from matrix_gfn2 import GFN2Calculator
    import matrix_gfn2.calculator as calculator_module

    reference = hessian_input_from_engine("gaussian", Path(__file__).parent / "fixtures/gf/h2o.fchk")
    coordinates = np.asarray(reference.cartesian_coordinates_bohr) * 0.529177210903
    full = GFN2Calculator(("O", "H", "H")).evaluate(coordinates, compute_bond_orders=False)

    def forbidden_gradient(**_kwargs):
        raise AssertionError("energy-only route evaluated the analytic gradient")

    monkeypatch.setattr(calculator_module, "_analytic_gradient_pair_packed", forbidden_gradient)
    energy = GFN2Calculator(("O", "H", "H")).evaluate_energy(coordinates)
    assert energy == pytest.approx(full.energy_hartree, abs=1.0e-9)


def test_gfn2_residual_rejects_forged_protocol_before_reading_inputs(tmp_path: Path) -> None:
    protocol = load_keymaker_protocol_library().resolve("zaff-gfn2-residual-fit.v3")
    forged = protocol.to_dict()
    forged["backend_policy"] = "altered"
    request = Gfn2ResidualFitRequest(
        geometry_path=tmp_path / "missing.xyzin",
        qm_hessian_path=tmp_path / "missing.log",
        output_path=tmp_path / "fit.json",
        protocol_manifest=forged,
        protocol_sha256=protocol.sha256,
    )
    with pytest.raises(ValueError, match="unchanged installed"):
        fit_gfn2_residual_zaff(request)


def test_keymaker_gfn2_residual_fit_reconstructs_water_without_zaff_nonbonded(tmp_path: Path) -> None:
    reference_path = Path(__file__).parent / "fixtures/gf/h2o.fchk"
    reference = hessian_input_from_engine("gaussian", reference_path)
    geometry_path = tmp_path / "water.xyz"
    geometry_path.write_text(
        f"{len(reference.atomic_numbers)}\nwater\n" + "".join(
            f"{atomic_symbol(int(number))} "
            f"{coordinates[0] * 0.529177210903:.12f} "
            f"{coordinates[1] * 0.529177210903:.12f} "
            f"{coordinates[2] * 0.529177210903:.12f}\n"
            for number, coordinates in zip(
                reference.atomic_numbers, reference.cartesian_coordinates_bohr, strict=True
            )
        )
    )
    seed = normalize_source(geometry_path, tmp_path / "seed.xyz")
    oracle = analyze_and_freeze(seed, tmp_path / "oracle.xyzin")
    smith = tmp_path / "smith.xyzin"
    smith.write_bytes(oracle.read_bytes())
    write_gicforge_build_sections(smith, symmetrize=True)
    protocol = load_keymaker_protocol_library().resolve("zaff-gfn2-residual-fit.v2")
    fit = fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
        geometry_path=smith,
        qm_hessian_path=reference_path,
        output_path=tmp_path / "fit.json",
        protocol_manifest=protocol.to_dict(),
        protocol_sha256=protocol.sha256,
    ))

    assert fit["accepted"] is True
    assert fit["subtraction"] == "QM_MINUS_COMPLETE_RESIDENT_GFN2_ONLY"
    baseline = json.loads(Path(fit["gfn2_baseline"]).read_text())
    field = json.loads(Path(fit["fitted_field"]).read_text())
    assert field["metadata"]["zaff_atomic_charges_e"] == [0.0] * 3
    assert field["metadata"]["zaff_vdw_terms"] == []
    assert field["metadata"]["primitive_residual_model"]["schema"] == "matrix.zaff.primitive_residual.v1"
    assert field["energy_reference_hartree"] == 0.0
    assert evaluate_force_field(
        load_force_field(fit["fitted_field"]),
        np.asarray(read_xyzin_geometry(smith).coordinates_angstrom),
    ).energy_hartree == 0.0
    assert "diagonal_seed_model" not in field["metadata"]
    probe = np.asarray(read_xyzin_geometry(smith).coordinates_angstrom, dtype=float)
    probe[0, 0] += 0.003
    derivative_check = validate_force_field_derivatives(
        load_force_field(fit["fitted_field"]), coordinates_angstrom=probe,
        gradient_tolerance=1.0e-6, hessian_tolerance=1.0e-4,
    )
    assert derivative_check.passed
    composite = Gfn2ZaffCompositeSession(
        field["atoms"], force_field=fit["fitted_field"],
    )
    with pytest.raises(ValueError, match="required fit protocol"):
        Gfn2ZaffCompositeSession(
            field["atoms"], force_field=fit["fitted_field"],
            required_fit_protocol_id="zaff-gfn2-residual-fit.v3",
        )
    combined = composite.evaluate(probe, hessian=True)
    from matrix_gfn2 import GFN2Calculator

    native_calculator = GFN2Calculator(field["atoms"])
    native = native_calculator.evaluate(
        probe, compute_cm5=False, compute_bond_orders=False, retain_orbitals=True,
    )
    assert native.orbital_state is not None
    native_hessian = native_calculator.ground_state_hessian(native.orbital_state)
    delta = evaluate_force_field(load_force_field(fit["fitted_field"]), probe)
    np.testing.assert_allclose(
        combined.energy_hartree, native.energy_hartree + delta.energy_hartree,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        combined.gradient_hartree_per_bohr,
        np.asarray(native.gradient_hartree_per_bohr).reshape(-1)
        + delta.gradient_hartree_per_bohr,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        combined.hessian_hartree_per_bohr2,
        native_hessian.hessian_hartree_per_bohr2 + delta.hessian_hartree_per_bohr2,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(baseline["gradient_hartree_per_bohr"]).reshape(-1)
        + np.asarray(field["gradient_reference_hartree_per_bohr"]),
        0.0, atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(baseline["hessian_hartree_per_bohr2"])
        + np.asarray(field["hessian_hartree_per_bohr2"]),
        _aligned_hessian(
            reference.cartesian_coordinates_bohr,
            np.asarray(read_xyzin_geometry(smith).coordinates_angstrom) / 0.529177210903,
            reference.cartesian_hessian,
        )[0], atol=2.0e-4,
    )

    pipeline = KeymakerPipeline(tmp_path / "canonical")
    plan = pipeline.prepare_canonical_toolchain(
        molecular_source=geometry_path,
        external_artifacts=[toolchain_artifact(
            reference_path, schema="matrix.qm.hessian.v1", owner="QM",
        )],
        include_architect="gfn2_residual",
    )
    assert "apoc-electronic-analysis.v1" not in [
        stage["protocol_id"] for stage in plan["stages"]
    ]
    pipeline.run_canonical_foundation()
    assert pipeline.run_canonical_link_minimum()["next_protocol"] == "zaff-gfn2-residual-fit.v4"
    assert pipeline.run_canonical_architect()["next_protocol"] == "trinity-harmonic-field.v1"
    assert pipeline.run_canonical_trinity_harmonic()["next_protocol"] == "trinity-selective-anharmonic-field.v1"

    from matrix_link import OptimizerSettings, coordinate_model_from_xyzin
    from matrix_link.optimizer import _optimizer_cache_contract
    from matrix_link.scan import QMScanBackend

    field_copy = tmp_path / "cache-field.json"
    field_copy.write_bytes(Path(fit["fitted_field"]).read_bytes())
    backend = QMScanBackend(name="gfn2_zaff_composite", force_field=field_copy)
    def cache_identity() -> dict[str, object]:
        return _optimizer_cache_contract(
            xyzin_path=smith, model=coordinate_model_from_xyzin(smith, kind="sonic"),
            backend=backend, engine_command="", settings=OptimizerSettings(),
            protocol_sha256="fixed-link-protocol", initial_hessian=None,
            dynamic_chart_lifecycle=False,
        )

    original_cache = cache_identity()
    field_copy.write_bytes(field_copy.read_bytes() + b"\n")
    changed_cache = cache_identity()
    assert original_cache["composite_force_field_sha256"] != changed_cache["composite_force_field_sha256"]


def test_two_morse_residual_uses_independent_zaff_and_gfn2_alphas(tmp_path: Path) -> None:
    reference_path = Path(__file__).parent / "fixtures/gf/h2o.fchk"
    reference = hessian_input_from_engine("gaussian", reference_path)
    geometry_path = tmp_path / "water.xyz"
    geometry_path.write_text(
        f"{len(reference.atomic_numbers)}\nwater\n" + "".join(
            f"{atomic_symbol(int(number))} "
            f"{coordinates[0] * 0.529177210903:.12f} "
            f"{coordinates[1] * 0.529177210903:.12f} "
            f"{coordinates[2] * 0.529177210903:.12f}\n"
            for number, coordinates in zip(
                reference.atomic_numbers, reference.cartesian_coordinates_bohr, strict=True
            )
        )
    )
    seed = normalize_source(geometry_path, tmp_path / "seed.xyz")
    oracle = analyze_and_freeze(seed, tmp_path / "oracle.xyzin")
    smith = tmp_path / "smith.xyzin"
    smith.write_bytes(oracle.read_bytes())
    write_gicforge_build_sections(smith, symmetrize=True)
    protocol = load_keymaker_protocol_library().resolve("zaff-gfn2-residual-fit.v3")
    fit = fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
        geometry_path=smith, qm_hessian_path=reference_path,
        output_path=tmp_path / "fit.json", protocol_manifest=protocol.to_dict(),
        protocol_sha256=protocol.sha256,
    ))
    assert fit["accepted"] is True
    field = load_force_field(fit["fitted_field"])
    model = field.metadata["primitive_residual_model"]
    assert model["schema"] == "matrix.zaff.primitive_residual.v2"
    assert model["stretch_form"] == "QM_ZAFF_MORSE_MINUS_GFN2_DERIVED_MORSE"
    assert model["gfn2_morse_alpha_source"] == "PROJECTED_GFN2_PRIMITIVE_THIRD_DERIVATIVE"
    assert not np.allclose(
        model["morse_alpha_per_angstrom"][:2], model["gfn2_morse_alpha_per_angstrom"][:2],
    )
    index = 0
    alpha_qm = model["morse_alpha_per_angstrom"][index]
    alpha_gfn2 = model["gfn2_morse_alpha_per_angstrom"][index]
    qm_c = model["qm_primitive_gradient"][index]
    qm_k = model["qm_primitive_hessian"][index][index]
    gfn2_c = model["gfn2_primitive_gradient"][index]
    gfn2_k = model["gfn2_primitive_hessian"][index][index]
    two_morse_cubic = (
        -3.0 * alpha_qm * qm_k - 2.0 * alpha_qm**2 * qm_c
        + 3.0 * alpha_gfn2 * gfn2_k + 2.0 * alpha_gfn2**2 * gfn2_c
    )
    old_residual_cubic = (
        -3.0 * alpha_qm * (qm_k - gfn2_k)
        - 2.0 * alpha_qm**2 * (qm_c - gfn2_c)
    )
    assert abs(two_morse_cubic - old_residual_cubic) > 0.1
    assert all(row["relative_stencil_difference"] < 0.01 for row in model["gfn2_cubic_stencil"])
    probe = np.asarray(read_xyzin_geometry(smith).coordinates_angstrom, dtype=float)
    probe[0, 0] += 0.003
    assert validate_force_field_derivatives(
        field, coordinates_angstrom=probe,
        gradient_tolerance=1.0e-6, hessian_tolerance=1.0e-4,
    ).passed
    composite = Gfn2ZaffCompositeSession(
        field.atoms, force_field=fit["fitted_field"],
        required_fit_protocol_id="zaff-gfn2-residual-fit.v3",
    )
    from matrix_link.scan import _normalized_backend_name

    assert _normalized_backend_name("gfn2_zaff_composite_two_morse") == "gfn2_zaff_composite"
    at_reference = composite.evaluate(
        np.asarray(read_xyzin_geometry(smith).coordinates_angstrom), hessian=True,
    )
    np.testing.assert_allclose(at_reference.gradient_hartree_per_bohr, 0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        at_reference.hessian_hartree_per_bohr2,
        _aligned_hessian(
            reference.cartesian_coordinates_bohr,
            np.asarray(read_xyzin_geometry(smith).coordinates_angstrom) / 0.529177210903,
            reference.cartesian_hessian,
        )[0], atol=2.0e-4,
    )

    energy_protocol = load_keymaker_protocol_library().resolve("zaff-gfn2-residual-fit.v4")
    energy_fit = fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
        geometry_path=smith, qm_hessian_path=reference_path,
        output_path=tmp_path / "energy_fit.json",
        protocol_manifest=energy_protocol.to_dict(),
        protocol_sha256=energy_protocol.sha256,
    ))
    assert energy_fit["accepted"] is True
    energy_field = load_force_field(energy_fit["fitted_field"])
    energy_model = energy_field.metadata["primitive_residual_model"]
    assert len([row for row in energy_model["gfn2_cubic_stencil"]
                if row.get("method") == "TWO_XH_PRIMITIVE_TANGENT_ENERGIES"]) == 2
    Gfn2ZaffCompositeSession(
        energy_field.atoms, force_field=energy_fit["fitted_field"],
        required_fit_protocol_id="zaff-gfn2-residual-fit.v4",
    )
    with pytest.raises(ValueError, match="required fit protocol"):
        Gfn2ZaffCompositeSession(
            field.atoms, force_field=fit["fitted_field"],
            required_fit_protocol_id="zaff-gfn2-residual-fit.v4",
        )
