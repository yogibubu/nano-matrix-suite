from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

from matrix_gaussian import (
    read_gaussian_log_cartesian_hessian,
    read_gaussian_cartesian_cubic_force_field,
    semidiagonal_data_from_cartesian_cubic,
    write_gaussian_cartesian_cubic_input,
)
from matrix_rovib import (
    cartesian_cubic_from_normal_modes,
    isotopic_masses_amu,
    preferred_asymmetric_top_representation,
    transform_cartesian_cubic_for_isotopologue,
)
from matrix_link import prepare_modal_gradient_batch
from matrix_link import cartesian_vibrational_hessian_index_from_engine
from matrix_trinity import (
    CartesianSpectroscopicChannel,
    CurvilinearSonicChannel,
    DualRepresentationVibrationalField,
    NonredundantInternalCubicField,
    internal_cubic_from_parent_normal_field,
    normal_cubic_from_internal_field,
    semidiagonal_cubic_from_modal_gradient_stencil,
)
from matrix_morpheus import (
    IsotopologueObservation,
    RotationalConstants,
    corrections_from_gaussian_cartesian_cubic,
    fit_ground_state_r0_geometry,
    SemiexperimentalFitRequest,
    read_microwave_literature_dataset,
)


def _archive_log(dimension: int = 9) -> str:
    matrix = np.eye(dimension, dtype=float) * 0.2
    hessian = matrix[np.tril_indices(dimension)]
    gradient = np.arange(dimension, dtype=float) / 1000.0
    cubic = np.arange(
        dimension * (dimension + 1) * (dimension + 2) // 6, dtype=float
    ) / 10000.0
    values = lambda array: ",".join(f"{value:.8g}" for value in array)
    return (
        " Gaussian test\n"
        r" 1\1\GINC-TEST\Freq\RHF\STO-3G\H2O1\TEST\20-Jul-2026\0"
        r"\\#p hf/sto-3g freq=cubic\\title\\0,1"
        r"\O,0.,0.,0.1\H,0.,0.7,-0.4\H,0.,-0.7,-0.4"
        r"\\Version=GDV\\State=1-A1\NImag=0\\"
        + values(hessian)
        + r"\\"
        + values(gradient)
        + r"\\"
        + values(cubic)
        + r"\\@"
        + "\n Normal termination of Gaussian\n"
    )


def test_reads_full_cartesian_cubic_archive(tmp_path: Path):
    log = tmp_path / "water.log"
    log.write_text(_archive_log(), encoding="utf-8")
    field = read_gaussian_cartesian_cubic_force_field(log)
    assert field.geometry.atoms == ("O", "H", "H")
    assert field.hessian_hartree_per_bohr2.shape == (9, 9)
    assert field.cubic_hartree_per_bohr3.shape == (9, 9, 9)
    assert field.hessian_hartree_per_bohr2[8, 8] == pytest.approx(0.2)
    assert field.hessian_hartree_per_bohr2[8, 0] == pytest.approx(0.0)
    assert np.allclose(field.cubic_hartree_per_bohr3, field.cubic_hartree_per_bohr3.T)
    assert field.cubic_hartree_per_bohr3[2, 1, 0] == field.cubic_hartree_per_bohr3[0, 2, 1]


def test_harmonic_hessian_falls_back_to_archive_when_matrix_is_not_printed(tmp_path: Path):
    log = tmp_path / "water.log"
    harmonic = _archive_log().replace("freq=cubic", "freq")
    marker = harmonic.index(r"\NImag=0\\") + len(r"\NImag=0\\")
    groups_end = harmonic.index(r"\\@", marker)
    groups = harmonic[marker:groups_end].split(r"\\")
    harmonic = harmonic[:marker] + r"\\".join(groups[:2]) + harmonic[groups_end:]
    log.write_text(harmonic, encoding="utf-8")

    hessian = read_gaussian_log_cartesian_hessian(log)

    assert hessian.shape == (9, 9)
    assert np.allclose(hessian, np.eye(9) * 0.2)


def test_cartesian_vibrational_hessian_index_uses_archive_hessian(tmp_path: Path):
    log = tmp_path / "water.log"
    harmonic = _archive_log().replace("freq=cubic", "freq")
    marker = harmonic.index(r"\NImag=0\\") + len(r"\NImag=0\\")
    groups_end = harmonic.index(r"\\@", marker)
    groups = harmonic[marker:groups_end].split(r"\\")
    harmonic = harmonic[:marker] + r"\\".join(groups[:2]) + harmonic[groups_end:]
    log.write_text(harmonic, encoding="utf-8")

    assert cartesian_vibrational_hessian_index_from_engine("gaussian", log) == 0


def test_rejects_archive_without_full_cubic_tensor(tmp_path: Path):
    log = tmp_path / "harmonic.log"
    text = re.sub(
        r"(\\NImag=0\\\\.*?\\\\.*?\\\\).*?(\\\\@)",
        r"\g<1>0.0\2",
        _archive_log(),
        flags=re.DOTALL,
    )
    log.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="does not contain|not a full"):
        read_gaussian_cartesian_cubic_force_field(log)


def test_isotope_specific_modes_reuse_same_cartesian_field(monkeypatch):
    monkeypatch.setenv("MATRIX_CUBIC_ALGORITHM", "sparse")
    symbols = ("O", "H", "H")
    coords = np.asarray(((0.0, 0.0, 0.1), (0.0, 0.7, -0.4), (0.0, -0.7, -0.4)))
    hessian = np.eye(9) * 0.2
    cubic = np.zeros((9, 9, 9))
    parent = semidiagonal_data_from_cartesian_cubic(symbols, coords, hessian, cubic)
    hdo = semidiagonal_data_from_cartesian_cubic(
        symbols, coords, hessian, cubic, substitutions={2: 2}
    )
    assert parent.nvib == hdo.nvib == 3
    assert not np.allclose(parent.frequencies_cm1, hdo.frequencies_cm1)
    assert not np.allclose(parent.beq_MHz, hdo.beq_MHz)
    assert np.allclose(parent.cubic_f3ijj_mw, 0.0)
    assert isotopic_masses_amu(symbols, {2: 2})[1] == pytest.approx(2.014101787)
    transformed = transform_cartesian_cubic_for_isotopologue(
        symbols, coords, hessian, cubic, substitutions={2: 2}
    )
    assert transformed.transform_diagnostics.algorithm == "symmetric-coo-sparse"
    assert transformed.transform_diagnostics.unique_terms == 0


def test_cartesian_cubic_writer_requires_explicit_keyword(tmp_path: Path):
    output = write_gaussian_cartesian_cubic_input(
        tmp_path / "water.gjf",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.1), (0.0, 0.7, -0.4), (0.0, -0.7, -0.4)),
        route="#p HF/STO-3G Freq=Cubic",
    )
    assert "Freq=Cubic" in output.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="requires Freq=Cubic"):
        write_gaussian_cartesian_cubic_input(
            tmp_path / "bad.gjf",
            ("H",),
            ((0.0, 0.0, 0.0),),
            route="#p HF/STO-3G Freq",
        )


def test_sparse_semidiagonal_matches_full_normal_tensor():
    symbols = ("O", "H", "H")
    coords = np.asarray(((0.0, 0.0, 0.1), (0.0, 0.7, -0.4), (0.0, -0.7, -0.4)))
    hessian = np.eye(9) * 0.2
    cubic = np.zeros((9, 9, 9))
    for index, value in (((2, 2, 2), 0.5), ((5, 2, 1), -0.2), ((8, 8, 3), 0.1)):
        for permuted in set(__import__("itertools").permutations(index)):
            cubic[permuted] = value
    transformed = transform_cartesian_cubic_for_isotopologue(
        symbols, coords, hessian, cubic, full_tensor=True
    )
    assert transformed.cubic_mw is not None
    expected = np.asarray(
        [
            [transformed.cubic_mw[i, j, j] for j in range(transformed.frequencies_cm1.size)]
            for i in range(transformed.frequencies_cm1.size)
        ]
    )
    assert np.allclose(transformed.semidiagonal_f3ijj_mw, expected, atol=1.0e-12)


def test_normal_to_cartesian_cubic_is_exact_for_complete_vibrational_basis():
    masses = np.ones(2)
    modes = np.eye(6)[:3]
    reduced = np.ones(3)
    phi = np.zeros((3, 3, 3))
    phi[0, 0, 0] = 0.4
    for permuted in set(__import__("itertools").permutations((0, 1, 2))):
        phi[permuted] = -0.2
    indices, values = cartesian_cubic_from_normal_modes(
        phi, modes, masses, reduced
    )
    rebuilt = np.zeros((6, 6, 6))
    for index, value in zip(indices, values, strict=True):
        for permuted in set(__import__("itertools").permutations(tuple(index))):
            rebuilt[permuted] = value
    assert np.allclose(rebuilt[:3, :3, :3], phi)
    assert np.allclose(rebuilt[3:, :, :], 0.0)


def test_gradient_only_fallback_recovers_semidiagonal_cubic():
    masses = np.ones(1)
    modes = np.eye(3).reshape((3, 1, 3))
    steps = np.asarray((0.02, 0.03, 0.04))
    batch = prepare_modal_gradient_batch(
        np.zeros((1, 3)), modes, masses, steps
    )
    assert batch.plus_bohr.shape == batch.minus_bohr.shape == (3, 1, 3)
    target = np.asarray(((1.0, 2.0, 3.0), (0.5, -1.0, 0.2), (4.0, 0.3, -0.7)))
    g0 = np.asarray((0.1, -0.2, 0.3))
    gp = np.stack([g0 + 0.5 * target[:, k] * steps[k] ** 2 for k in range(3)])
    gm = gp.copy()
    recovered = semidiagonal_cubic_from_modal_gradient_stencil(
        g0, gp, gm, modes, masses, steps
    )
    assert np.allclose(recovered.cubic_fjkk_qmw, target)


def test_morpheus_representation_follows_ray_asymmetry_parameter():
    assert preferred_asymmetric_top_representation(-0.8) == "Ir"
    assert preferred_asymmetric_top_representation(0.0) == "Ir"
    assert preferred_asymmetric_top_representation(0.8) == "IIIr"
    with pytest.raises(ValueError, match="kappa"):
        preferred_asymmetric_top_representation(1.2)


def test_nonredundant_b_bprime_isotope_transform_roundtrip():
    b = np.asarray(((1.0, 0.2, 0.0), (0.1, 0.8, 0.3)))
    bp = np.zeros((2, 3, 3))
    bp[0] = np.asarray(((0.2, 0.1, 0.0), (0.1, -0.1, 0.0), (0.0, 0.0, 0.05)))
    bp[1] = np.asarray(((0.0, -0.04, 0.02), (-0.04, 0.1, 0.0), (0.02, 0.0, -0.03)))
    parent_c = np.asarray(((0.8, 0.1), (0.0, 0.9), (0.3, -0.2)))
    target_c = np.asarray(((0.7, -0.2), (0.2, 0.8), (0.4, 0.1)))
    force2 = np.asarray(((2.0, 0.3), (0.3, 1.2)))
    force3 = np.asarray((((0.8, 0.2), (0.2, -0.1)), ((0.2, -0.1), (-0.1, 0.4))))
    source = NonredundantInternalCubicField(force2, force3, 1.0, 2)
    phi2_parent, phi3_parent = normal_cubic_from_internal_field(
        source, b, bp, parent_c
    )
    recovered = internal_cubic_from_parent_normal_field(
        phi2_parent, phi3_parent, b, bp, parent_c
    )
    assert np.allclose(recovered.harmonic_internal, force2, atol=1.0e-11)
    assert np.allclose(recovered.cubic_internal, force3, atol=1.0e-11)
    expected2, expected3 = normal_cubic_from_internal_field(source, b, bp, target_c)
    actual2, actual3 = normal_cubic_from_internal_field(recovered, b, bp, target_c)
    assert np.allclose(actual2, expected2, atol=1.0e-11)
    assert np.allclose(actual3, expected3, atol=1.0e-11)


def test_nonredundant_transform_refuses_rank_deficiency():
    b = np.asarray(((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    c = np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)))
    with pytest.raises(ValueError, match="pseudoinverse transformation is forbidden"):
        internal_cubic_from_parent_normal_field(
            np.eye(2), np.zeros((2, 2, 2)), b, np.zeros((2, 3, 3)), c
        )


def test_dual_representation_keeps_cartesian_intensities_and_sonic_vpt2():
    cartesian = CartesianSpectroscopicChannel(
        harmonic_hessian=np.eye(3),
        cubic_force_field=np.zeros((3, 3, 3)),
        dipole_derivatives=np.asarray(((1.0, 0.0, 0.0),) * 3),
    )
    curvilinear = CurvilinearSonicChannel(
        harmonic_force_field=np.eye(2),
        cubic_force_field=np.zeros((2, 2, 2)),
        gf_modes=np.eye(2),
        kinetic_metric=np.eye(2),
        kinetic_metric_first=np.zeros((2, 2, 2)),
        kinetic_metric_second_diagonal=np.zeros((2, 2, 2)),
    )
    result = DualRepresentationVibrationalField(cartesian, curvilinear)
    assert result.cartesian.carries_intensity_information
    assert result.select("IR") == "cartesian"
    assert result.select("VPT2") == "curvilinear"
    assert result.select("validation") == "both"


def test_morpheus_populates_all_isotopologue_corrections(tmp_path: Path):
    log = tmp_path / "water.log"
    log.write_text(_archive_log(), encoding="utf-8")
    observations = (
        IsotopologueObservation("parent", RotationalConstants(1.0, 2.0, 3.0)),
        IsotopologueObservation(
            "HDO", RotationalConstants(1.0, 2.0, 3.0), substitutions={2: 2}
        ),
    )
    output = tmp_path / "corrected.csv"
    result = corrections_from_gaussian_cartesian_cubic(
        log, observations, output_csv=output
    )
    assert len(result.corrections) == 2
    assert result.observations[0].correction.source.startswith("Gaussian Freq=Cubic")
    assert result.observations[0].correction.as_tuple() != result.observations[1].correction.as_tuple()
    assert output.is_file()


def test_r0_preflight_removes_deltavib_and_reports_rank(monkeypatch, tmp_path: Path):
    from types import SimpleNamespace
    import matrix_morpheus.integrated_workflow as workflow
    from matrix_morpheus import VibrationalCorrection

    geometry = tmp_path / "water.xyz"
    geometry.write_text("3\nwater\nO 0 0 0\nH 0 1 0\nH 0 -1 0\n", encoding="utf-8")
    observation = IsotopologueObservation(
        "parent",
        RotationalConstants(1.0, 2.0, 3.0),
        correction=VibrationalCorrection(4.0, 5.0, 6.0, source="computed"),
    )
    request = SemiexperimentalFitRequest(geometry, (observation,))
    captured = {}

    def fake_fit(raw_request, **options):
        captured["request"] = raw_request
        return SimpleNamespace(
            diagnostics=SimpleNamespace(
                rank=2,
                n_optimized_parameters=3,
                condition_number=2.0e9,
                robust_downweighted_isotopologues=1,
            )
        )

    monkeypatch.setattr(workflow, "fit_semiexperimental_geometry", fake_fit)
    result = fit_ground_state_r0_geometry(request)
    assert captured["request"].observations[0].correction.as_tuple() == (0.0, 0.0, 0.0)
    assert len(result.warnings) == 3


def test_microwave_literature_requires_human_confirmation(tmp_path: Path):
    import json

    path = tmp_path / "paper.json"
    payload = {
        "schema": "matrix.morpheus.microwave_observations.v1",
        "literature": {
            "citation": "A. Author, Journal 1, 1 (2026)",
            "doi": "10.0000/example",
            "source": "paper.pdf",
            "locator": "Table 2, page 4",
            "extracted_by": "Keymaker deterministic extraction",
        },
        "confirmation": {"confirmed": False, "actor": ""},
        "isotopologues": [
            {
                "label": "parent",
                "substitutions": "",
                "constants": {"A_MHz": 1.0, "B_MHz": 2.0, "C_MHz": 3.0},
                "sigma_MHz": {"A_MHz": 0.1, "B_MHz": 0.1, "C_MHz": 0.1},
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PermissionError, match="not confirmed"):
        read_microwave_literature_dataset(path)
    payload["confirmation"] = {"confirmed": True, "actor": "V. Barone"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    dataset = read_microwave_literature_dataset(path)
    assert dataset.observations[0].weights is not None
    assert dataset.provenance.locator == "Table 2, page 4"
