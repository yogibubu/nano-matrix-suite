from __future__ import annotations

from math import pi
from pathlib import Path

import numpy as np
import pytest

from matrix_chem.physical_constants import Phy, get_physical_constants
from matrix_gaussian import (
    GaussianSemiDiagonalCubicRovibData,
    compute_deltabvib_from_semidiagonal_cubic_data,
)
from matrix_chem.isotopologues import (
    XyzinIsotopologueRecord,
    read_xyzin_isotopologue_records,
    write_xyzin_isotopologue_records,
)
from matrix_morpheus import (
    SemiexperimentalFitRequest,
    fit_semiexperimental_with_trinity,
    resolve_xyzin_deltabvib,
)
from matrix_rovib import rovibrational_kinematics_from_modes
from matrix_trinity import (
    CARTESIAN_GRADIENT_DELTABVIB_METHOD,
    CallableDeltaBVibJob,
    CurvilinearDeltaBVibJob,
    CurvilinearIsotopologueDefinition,
    NonredundantInternalCubicField,
    SONIC_HESSIAN_DELTABVIB_METHOD,
    TrinityDeltaBVibService,
    curvilinear_deltabvib_from_definitions,
    curvilinear_deltabvib_from_semidiagonal_cubic,
    curvilinear_isotopologue_state_from_internal_field,
    normal_cubic_from_internal_field,
    read_curvilinear_deltabvib_results,
    write_curvilinear_deltabvib_results,
)


def _water_internal_problem():
    coordinates = np.asarray(
        (
            (0.000000, 0.000000, 0.000000),
            (0.957200, 0.000000, 0.000000),
            (-0.239987, 0.926627, 0.000000),
        )
    )
    # Three independent, translation-free internal-coordinate gradients.  The
    # test exercises the isotope/GF plumbing; B-prime curvature is tested by
    # the dedicated internal-QFF round-trip tests.
    b_matrix = np.asarray(
        (
            (-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.2507, -0.9681, 0.0, 0.0, 0.0, 0.0, -0.2507, 0.9681, 0.0),
            (0.72, 0.91, 0.0, 0.0, -1.05, 0.0, -0.72, 0.14, 0.0),
        )
    )
    harmonic = np.asarray(
        ((0.55, 0.025, -0.018), (0.025, 0.58, -0.022), (-0.018, -0.022, 0.20))
    )
    cubic = np.zeros((3, 3, 3))
    cubic[0, 0, 0] = -0.12
    cubic[1, 1, 1] = -0.10
    cubic[2, 2, 2] = 0.035
    cubic[0, 1, 2] = cubic[0, 2, 1] = 0.014
    cubic[1, 0, 2] = cubic[1, 2, 0] = 0.014
    cubic[2, 0, 1] = cubic[2, 1, 0] = 0.014
    field = NonredundantInternalCubicField(harmonic, cubic, 1.0, 3)
    return coordinates, b_matrix, np.zeros((3, 9, 9)), field


def _gaussian_reference(state, coordinates, field, b_matrix, b_prime):
    cartesian_per_q = state.modes_mw.reshape((3, -1)).T / np.sqrt(
        np.repeat(state.masses_amu, 3)
    )[:, None]
    _harmonic, cubic = normal_cubic_from_internal_field(
        field, b_matrix, b_prime, cartesian_per_q
    )
    kinematics = rovibrational_kinematics_from_modes(
        coordinates, state.masses_amu, state.modes_mw
    )
    didq = kinematics.inertia_derivatives_amu_sqrt_ang
    derivatives = np.zeros((3, 3, 3))
    derivatives[0, 0], derivatives[1, 1], derivatives[2, 2] = didq[:3]
    derivatives[0, 1] = derivatives[1, 0] = didq[3]
    derivatives[0, 2] = derivatives[2, 0] = didq[4]
    derivatives[1, 2] = derivatives[2, 1] = didq[5]
    constants = get_physical_constants()
    planck_au = constants[Phy.PLANCK] / (
        constants[Phy.TO_KG] * constants[Phy.M_PER_B] ** 2
    )
    inertia = kinematics.inertia_principal_amu_bohr2
    beq = tuple(planck_au / (8.0 * pi**2 * inertia[i, i]) * 1.0e-6 for i in range(3))
    semidiagonal = np.asarray(
        [[cubic[j, i, i] for i in range(3)] for j in range(3)]
    )
    data = GaussianSemiDiagonalCubicRovibData(
        natoms=3,
        nvib=3,
        linear=False,
        frequencies_cm1=tuple(state.frequencies_cm1),
        frequency_order=(1, 2, 3),
        inertia_tensor_au=tuple(tuple(float(value) for value in row) for row in inertia),
        beq_MHz=beq,
        inertia_derivatives_amu_sqrt_ang=tuple(
            tuple(tuple(float(value) for value in row) for row in plane)
            for plane in derivatives
        ),
        coriolis={
            axis: tuple(tuple(float(value) for value in row) for row in values)
            for axis, values in kinematics.coriolis.items()
        },
        cubic_f3ijj_mw=tuple(tuple(float(value) for value in row) for row in semidiagonal),
    )
    return compute_deltabvib_from_semidiagonal_cubic_data(data)


def test_trinity_calculates_isotope_specific_curvilinear_deltabvib(tmp_path: Path):
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    definitions = (
        CurvilinearIsotopologueDefinition("H2O", {}),
        CurvilinearIsotopologueDefinition("HDO", {2: 2}),
    )

    results = curvilinear_deltabvib_from_definitions(
        field, b_matrix, b_prime, ("O", "H", "H"), coordinates, definitions
    )

    assert [row.label for row in results] == ["H2O", "HDO"]
    assert all(row.alpha.total_MHz.shape == (3, 3) for row in results)
    assert all(np.all(np.isfinite(row.delta_MHz)) for row in results)
    assert all(
        np.allclose(row.delta_MHz, 0.5 * np.sum(row.alpha.total_MHz, axis=0))
        for row in results
    )
    assert not np.allclose(results[0].frequencies_cm1, results[1].frequencies_cm1)
    assert not np.allclose(results[0].delta_MHz, results[1].delta_MHz)

    artifact = write_curvilinear_deltabvib_results(tmp_path / "trinity-deltabvib.json", results)
    restored = read_curvilinear_deltabvib_results(artifact)
    assert [row.delta_MHz for row in restored] == [row.delta_MHz for row in results]


def test_trinity_mode_resolved_components_match_independent_cartesian_kernel():
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    definition = CurvilinearIsotopologueDefinition("HDO", {2: 2})
    from matrix_rovib import isotopic_masses_amu

    state = curvilinear_isotopologue_state_from_internal_field(
        field,
        b_matrix,
        isotopic_masses_amu(("O", "H", "H"), {2: 2}),
        definition,
    )
    result = curvilinear_deltabvib_from_definitions(
        field, b_matrix, b_prime, ("O", "H", "H"), coordinates, (definition,)
    )[0]
    reference = _gaussian_reference(state, coordinates, field, b_matrix, b_prime)

    assert np.allclose(0.5 * np.sum(result.alpha.metric_MHz, axis=0), reference.harmonic_MHz)
    assert np.allclose(0.5 * np.sum(result.alpha.coriolis_MHz, axis=0), reference.coriolis_MHz)
    assert np.allclose(0.5 * np.sum(result.alpha.potential_MHz, axis=0), reference.anharmonic_MHz)
    assert np.allclose(result.delta_MHz, reference.total_MHz)


def test_isotope_semidiagonal_cubic_is_sufficient_for_deltabvib():
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    definition = CurvilinearIsotopologueDefinition("HDO", {2: 2})
    from matrix_rovib import isotopic_masses_amu

    state = curvilinear_isotopologue_state_from_internal_field(
        field, b_matrix, isotopic_masses_amu(("O", "H", "H"), {2: 2}), definition
    )
    cartesian_per_q = state.modes_mw.reshape((3, -1)).T / np.sqrt(
        np.repeat(state.masses_amu, 3)
    )[:, None]
    _, full_cubic = normal_cubic_from_internal_field(
        field, b_matrix, b_prime, cartesian_per_q
    )
    semidiagonal = np.einsum("jkk->jk", full_cubic)
    from matrix_trinity import curvilinear_deltabvib_from_internal_field

    full = curvilinear_deltabvib_from_internal_field(
        field, b_matrix, b_prime, coordinates, state
    )
    reduced = curvilinear_deltabvib_from_semidiagonal_cubic(
        coordinates, state, semidiagonal
    )
    np.testing.assert_allclose(reduced.alpha.total_MHz, full.alpha.total_MHz)
    np.testing.assert_allclose(reduced.delta_MHz, full.delta_MHz)
    with pytest.raises(ValueError, match="semidiagonal"):
        curvilinear_deltabvib_from_semidiagonal_cubic(
            coordinates, state, np.zeros((3, 3, 3))
        )


def test_curvilinear_artifact_rejects_tampered_contraction(tmp_path: Path):
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    result = curvilinear_deltabvib_from_definitions(
        field,
        b_matrix,
        b_prime,
        ("O", "H", "H"),
        coordinates,
        (CurvilinearIsotopologueDefinition("H2O", {}),),
    )
    artifact = write_curvilinear_deltabvib_results(tmp_path / "trinity.json", result)
    payload = artifact.read_text(encoding="utf-8").replace(
        '"delta_MHz": [', '"delta_MHz": [999.0,'
    )
    artifact.write_text(payload, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        read_curvilinear_deltabvib_results(artifact)


def test_morpheus_reuses_xyzin_deltavib_or_calls_trinity_when_missing(tmp_path: Path):
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0\n",
        encoding="utf-8",
    )
    write_xyzin_isotopologue_records(
        xyzin,
        (
            XyzinIsotopologueRecord("H2O", rotational_MHz=(1000.0, 500.0, 400.0)),
            XyzinIsotopologueRecord(
                "HDO", {2: 2}, rotational_MHz=(900.0, 450.0, 360.0)
            ),
        ),
    )
    job = CurvilinearDeltaBVibJob(
        field,
        b_matrix,
        b_prime,
        ("O", "H", "H"),
        coordinates,
    )

    calculated = resolve_xyzin_deltabvib(xyzin, trinity_job=job)
    assert calculated.trinity_invoked
    assert calculated.calculated_labels == ("H2O", "HDO")
    records = read_xyzin_isotopologue_records(xyzin)
    assert all(record.deltavib_MHz is not None for record in records)
    assert all("TRINITY" in record.deltavib_source for record in records)

    cached = resolve_xyzin_deltabvib(xyzin)
    assert not cached.trinity_invoked
    assert cached.calculated_labels == ()
    assert [row.correction.as_tuple() for row in cached.observations] == [
        record.deltavib_MHz for record in records
    ]
    recomputed = resolve_xyzin_deltabvib(
        xyzin, trinity_job=job, recalculate_all=True
    )
    assert recomputed.trinity_invoked
    assert recomputed.calculated_labels == ("H2O", "HDO")
    with pytest.raises(ValueError, match="requires a TRINITY provider"):
        resolve_xyzin_deltabvib(xyzin, recalculate_all=True)


def test_trinity_assisted_entry_resolves_delta_before_se_fit(tmp_path: Path, monkeypatch):
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0\n",
        encoding="utf-8",
    )
    write_xyzin_isotopologue_records(
        xyzin,
        (
            XyzinIsotopologueRecord("H2O", rotational_MHz=(1000.0, 500.0, 400.0)),
            XyzinIsotopologueRecord(
                "HDO", {2: 2}, rotational_MHz=(900.0, 450.0, 360.0)
            ),
        ),
    )
    initial = resolve_xyzin_deltabvib(
        xyzin,
        trinity_job=CurvilinearDeltaBVibJob(
            field, b_matrix, b_prime, ("O", "H", "H"), coordinates
        ),
    )
    records = read_xyzin_isotopologue_records(xyzin)
    write_xyzin_isotopologue_records(
        xyzin,
        tuple(
            XyzinIsotopologueRecord(
                record.label,
                dict(record.substitutions),
                rotational_MHz=record.rotational_MHz,
            )
            for record in records
        ),
    )
    captured = {}

    def fake_fit(request, **options):
        captured["request"] = request
        captured["options"] = options
        return "fitted"

    monkeypatch.setattr(
        "matrix_morpheus.integrated_workflow.fit_semiexperimental_geometry", fake_fit
    )
    assisted = fit_semiexperimental_with_trinity(
        SemiexperimentalFitRequest(xyzin, initial.observations),
        xyzin=xyzin,
        trinity_job=CurvilinearDeltaBVibJob(
            field, b_matrix, b_prime, ("O", "H", "H"), coordinates
        ),
        max_iter=3,
    )

    assert assisted.fit == "fitted"
    assert assisted.deltabvib.trinity_invoked
    assert captured["options"] == {"max_iter": 3}
    assert all(
        "TRINITY" in row.correction.source
        for row in captured["request"].observations
    )


def test_trinity_selects_method_from_downstream_purpose():
    coordinates, b_matrix, b_prime, field = _water_internal_problem()
    definition = CurvilinearIsotopologueDefinition("H2O", {})
    base = curvilinear_deltabvib_from_definitions(
        field, b_matrix, b_prime, ("O", "H", "H"), coordinates, (definition,)
    )
    calls = []

    def calculator(name):
        def run(_definitions):
            calls.append(name)
            return base

        return run

    service = TrinityDeltaBVibService(
        (
            CallableDeltaBVibJob(
                CARTESIAN_GRADIENT_DELTABVIB_METHOD, calculator("cartesian")
            ),
            CallableDeltaBVibJob(SONIC_HESSIAN_DELTABVIB_METHOD, calculator("sonic")),
        )
    )

    structural = service.calculate((definition,), purpose="semiexperimental-structure")
    validation = service.calculate((definition,), purpose="independent-validation")
    assert calls == ["sonic", "cartesian"]
    assert "modes=sonic-gf" in structural[0].source
    assert "modes=cartesian-normal-modes" in validation[0].source
