from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    ZaffForceField,
    build_zaff_seed_force_field,
    evaluate_force_field,
    save_force_field,
)
from matrix_engines import DerivativeOrder, PotentialSystem, evaluate_session
from matrix_link.scan import QMScanBackend, ScanPoint, _run_zaff_scan_batch
from matrix_zaff import ZaffBackend


def _field() -> ZaffForceField:
    hessian = np.diag(np.linspace(0.1, 0.6, 6))
    hessian[0, 3] = hessian[3, 0] = -0.025
    return ZaffForceField(
        atoms=("H", "H"),
        reference_coordinates_angstrom=np.asarray(
            ((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0))
        ),
        energy_reference_hartree=-1.1,
        gradient_reference_hartree_per_bohr=np.linspace(-0.003, 0.003, 6),
        hessian_hartree_per_bohr2=hessian,
        metadata={"charge": 0, "multiplicity": 1},
    )


def test_resident_harmonic_backend_matches_legacy_architect_runtime(tmp_path):
    field = _field()
    path = save_force_field(tmp_path / "h2.zaff.json", field)
    session = ZaffBackend().prepare(
        PotentialSystem(("H", "H")),
        model=str(path),
    )
    geometry = field.reference_coordinates_angstrom + np.asarray(
        ((0.012, -0.003, 0.002), (-0.008, 0.004, -0.001))
    )
    legacy = evaluate_force_field(
        field,
        geometry,
        properties=("energy", "gradient", "hessian"),
    )
    resident = evaluate_session(
        session,
        geometry,
        derivative_order=DerivativeOrder.HESSIAN,
    )
    assert resident.energy_hartree == legacy.energy_hartree
    np.testing.assert_array_equal(
        resident.gradient_hartree_per_bohr,
        legacy.gradient_hartree_per_bohr,
    )
    np.testing.assert_array_equal(
        resident.hessian_hartree_per_bohr2,
        legacy.hessian_hartree_per_bohr2,
    )
    assert resident.execution["artifact_loaded_once"] is True


def test_resident_batch_preserves_derivative_tiers(tmp_path):
    field = _field()
    path = save_force_field(tmp_path / "h2.zaff.json", field)
    session = ZaffBackend().prepare(PotentialSystem(("H", "H")), model=str(path))
    geometries = np.stack(
        (
            field.reference_coordinates_angstrom,
            field.reference_coordinates_angstrom + 0.01,
        )
    )
    energy = session.evaluate_batch(
        geometries,
        derivative_order=DerivativeOrder.ENERGY,
    )
    gradient = session.evaluate_batch(
        geometries,
        derivative_order=DerivativeOrder.GRADIENT,
    )
    hessian = session.evaluate_batch(
        geometries,
        derivative_order=DerivativeOrder.HESSIAN,
    )
    assert all(item.gradient_hartree_per_bohr is None for item in energy)
    assert all(item.hessian_hartree_per_bohr2 is None for item in gradient)
    assert all(item.hessian_hartree_per_bohr2 is not None for item in hessian)


def test_artifact_runs_transferable_seed_through_all_derivative_tiers(tmp_path):
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))
    )
    field = build_zaff_seed_force_field(
        atoms,
        coordinates,
        (-0.8, 0.4, 0.4),
    )
    path = save_force_field(tmp_path / "water-seed.zaff.json", field)
    session = ZaffBackend().prepare(PotentialSystem(atoms), model=str(path))
    trial = coordinates + np.asarray(
        ((0.002, -0.001, 0.0), (-0.001, 0.001, 0.0), (0.0, -0.001, 0.001))
    )
    energy = session.energy(trial)
    gradient = session.energy_gradient(trial)
    hessian = session.energy_gradient_hessian(trial)
    assert energy.energy_hartree == pytest.approx(
        gradient.energy_hartree, abs=2.0e-12
    )
    assert gradient.energy_hartree == pytest.approx(
        hessian.energy_hartree, abs=2.0e-12
    )
    assert energy.gradient_hartree_per_bohr is None
    assert gradient.hessian_hartree_per_bohr2 is None
    assert hessian.hessian_hartree_per_bohr2.shape == (9, 9)
    assert hessian.execution["hessian_runtime"] == (
        "persistent_analytic_dense_plus_hvp"
    )
    assert hessian.execution["hessian_operator_compilations"] == 1
    assert hessian.execution["hessian_vector_products"] == 9
    assert hessian.execution["hessian_geometry_pair_builds"] == 1
    assert energy.execution["coordinate_transform_backend"] == "NONE_ENERGY_ONLY"


def test_persistent_gaussian_energy_path_does_not_call_gradient_kernel(monkeypatch):
    import matrix_zaff.nonbonded as nonbonded

    operator = nonbonded.PersistentGaussianElectrostaticOperator(
        np.asarray((0.3, -0.2, -0.1)),
        (8, 1, 1),
        backend="direct",
    )
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (-0.4, 1.7, 0.0))
    )
    reference = operator.evaluate(coordinates).energy_hartree

    def forbidden(*_args, **_kwargs):
        raise AssertionError("energy-only path evaluated Cartesian forces")

    monkeypatch.setattr(nonbonded, "_direct_coulomb", forbidden)
    monkeypatch.setattr(nonbonded, "_apply_gaussian_penetration_gradient", forbidden)
    assert operator.energy(coordinates) == pytest.approx(reference, abs=1.0e-14)


def test_link_can_use_zaff_as_a_first_class_backend(tmp_path):
    field = _field()
    path = save_force_field(tmp_path / "h2.zaff.json", field)
    point = ScanPoint(
        index=7,
        displacement=0.2,
        coordinates_angstrom=field.reference_coordinates_angstrom + 0.005,
    )
    result = _run_zaff_scan_batch(
        QMScanBackend(
            name="zaff",
            force_field=path,
            properties=("energy", "gradient", "hessian"),
        ),
        field.atoms,
        (point,),
    )[0]
    legacy = evaluate_force_field(
        field,
        point.coordinates_angstrom,
        properties=("energy", "gradient", "hessian"),
    )
    assert result.source == f"ZAFF {path}"
    assert result.energy_hartree == legacy.energy_hartree
    np.testing.assert_array_equal(
        result.gradient_hartree_per_bohr,
        legacy.gradient_hartree_per_bohr,
    )
    np.testing.assert_array_equal(
        result.hessian_hartree_per_bohr2,
        legacy.hessian_hartree_per_bohr2,
    )


def test_link_uses_resident_zaff_seed_without_architect_runtime(tmp_path):
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))
    )
    field = build_zaff_seed_force_field(
        atoms,
        coordinates,
        (-0.8, 0.4, 0.4),
    )
    path = save_force_field(tmp_path / "water-seed.zaff.json", field)
    point = ScanPoint(0, 0.0, coordinates + 0.001)
    result = _run_zaff_scan_batch(
        QMScanBackend(
            name="zaff",
            force_field=path,
            properties=("energy",),
        ),
        atoms,
        (point,),
    )[0]
    assert result.gradient_hartree_per_bohr is None
    assert result.execution["coordinate_transform_backend"] == "NONE_ENERGY_ONLY"
    assert result.execution["artifact_loaded_once"] is True
