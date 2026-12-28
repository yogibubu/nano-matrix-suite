from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
import time
from types import SimpleNamespace

import numpy as np
import pytest

import matrix_link.scan as scan
from matrix_link import (
    COMPOSITE_PROTOCOL_SELECTORS,
    FAST_MOLPRO_FORMULA,
    FAST_MOLPRO_SCHEMA,
    FPA_HAQ5_HAT_CV_MOLPRO_SCHEMA,
    FPA_Q5_T_CV_MOLPRO_SCHEMA,
    CHEAP_LITE_MOLPRO_SCHEMA,
    L2FPA_LITE_MOLPRO_SCHEMA,
    JUNCHS_GDV_FORMULA,
    JUNCHS_GDV_SCHEMA,
    JUNCHS_CFOUR_FORMULA,
    JUNCHS_CFOUR_SCHEMA,
    JUNCHS_MOLPRO_FORMULA,
    JUNCHS_MOLPRO_SCHEMA,
    L2_MOLPRO_FORMULA,
    L2_MOLPRO_SCHEMA,
    PCS2_MRCC_FORMULA,
    PCS2_MRCC_SCHEMA,
    PL2_ORCA_FORMULA,
    PL2_ORCA_SCHEMA,
    PL2_F12_MOLPRO_FORMULA,
    PL2_F12_MOLPRO_SCHEMA,
    PL2_F12_ORCA_FORMULA,
    PL2_F12_ORCA_SCHEMA,
    PL2_MP2_ORCA_FORMULA,
    PL2_MP2_ORCA_SCHEMA,
    PointEvaluationResult,
    QMBackendTerm,
    QMScanBackend,
    ScanPoint,
    junchs_gdv_backend,
    junchs_cfour_backend,
    junchs_molpro_backend,
    fpa_molpro_backend,
    fast_molpro_backend,
    l2_molpro_backend,
    pcs_mrcc_backend,
    pcs_orca_backend,
    pl2_orca_backend,
    pl2_mp2_orca_backend,
    ppcs2_molpro_backend,
    ppcs2_mrcc_backend,
    load_composite_protocol,
    resolve_composite_protocol_selector,
    composite_protocol_backend,
    composite_protocol_gradient_contract,
    PPCS2_MRCC_FORMULA,
    qm_scan_backend_from_dict,
    read_optimization_input,
)


def test_frozen_composite_protocols_are_content_addressed() -> None:
    assert set(COMPOSITE_PROTOCOL_SELECTORS) == {
        "fpa-q5-t-cv-molpro",
        "fpa-haq5-hat-cv-molpro",
        "sherrill-tq-dz-cv-molpro",
        "l2fpa-lite-molpro",
        "cheap-lite-molpro",
        "l2-mp2-g16",
        "pl2-mp2-orca",
        "pl2-f12-orca",
        "pl2-f12-molpro",
        "pcs2-orca",
        "ppcs2-orca",
        "pcs2-molpro",
        "l2f12-may-molpro",
        "ppcs2-molpro",
        "pcs2-mrcc",
        "ppcs2-mrcc",
        "junchs-gdv",
        "junchs-cfour",
        "junchs-molpro",
        "l2-molpro",
        "pl2-orca",
        "fast-molpro",
        "pl2-lite-f12-molpro",
        "pl2-lite-mp2-molpro",
        "pl2-lite-db-molpro",
        "l2-lite-db-molpro",
        "l2-lite-f12-molpro",
        "l2f12-lite-hybrid-molpro",
        "pl2f12-lite-hybrid-molpro",
        "pl2f12-may-lite-molpro",
        "pfpa-lite-molpro",
        "l2fpa-molpro",
        "l2f12-may-lite-molpro",
    }
    for selector in COMPOSITE_PROTOCOL_SELECTORS:
        protocol = load_composite_protocol(selector)
        gradient_contract = composite_protocol_gradient_contract(protocol)
        assert protocol.payload["frozen"] is True
        assert len(protocol.sha256) == 64
        expected_derivative = (
            "analytic"
            if protocol.selector
            in {
                "junchs-cfour",
                "junchs-molpro",
                "l2-molpro",
                "fast-molpro",
                "fpa-q5-t-cv-molpro",
                "fpa-haq5-hat-cv-molpro",
                "sherrill-tq-dz-cv-molpro",
                "l2fpa-lite-molpro",
                "l2fpa-molpro",
                "cheap-lite-molpro",
            }
            else "one_sided_totally_symmetric_sonic_numerical"
        )
        assert protocol.payload["high_level"]["derivative"] == expected_derivative
        if protocol.selector == "fpa-q5-t-cv-molpro":
            expected_orbital = "cc-pV(T+d)Z"
        elif protocol.selector == "fpa-haq5-hat-cv-molpro":
            expected_orbital = "heavy-aug-cc-pV(T+d)Z"
        elif protocol.selector in {"l2-molpro", "pl2-orca", "pl2-mp2-orca"}:
            expected_orbital = "def2-TZVPP"
        elif protocol.selector == "fast-molpro":
            expected_orbital = "def2-SVP"
        elif protocol.selector in {
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "pcs2-molpro",
        }:
            expected_orbital = "cc-pV(T+d)Z"
        elif protocol.selector in {
            "sherrill-tq-dz-cv-molpro",
            "l2fpa-lite-molpro",
            "l2fpa-molpro",
        }:
            expected_orbital = "cc-pV(D+d)Z"
        elif protocol.selector in {
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
        }:
            expected_orbital = "cc-pVDZ-F12_may-cc-pVTZ"
        elif protocol.selector == "pfpa-lite-molpro":
            expected_orbital = "cc-pV(D+d)Z"
        elif protocol.selector == "cheap-lite-molpro":
            expected_orbital = "cc-pV(T+d)Z"
        else:
            expected_orbital = (
                "jun-cc-pVTZ"
                if protocol.selector
                in {
                    "ppcs2-mrcc",
                    "junchs-gdv",
                    "junchs-cfour",
                    "junchs-molpro",
                    "l2-mp2-g16",
                }
                else "may-cc-pVTZ"
            )
        assert protocol.payload["orbital_basis"]["name"] == expected_orbital
        assert protocol.payload["high_level"]["basis"] == expected_orbital
        if protocol.selector in {
            "pl2-f12-orca",
            "pl2-f12-molpro",
            "pl2-lite-f12-molpro",
            "ppcs2-orca",
            "ppcs2-molpro",
        }:
            assert gradient_contract.numerical_step_bohr == pytest.approx(3.0e-3)
        if protocol.selector in {
            "fast-molpro",
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "l2fpa-lite-molpro",
            "cheap-lite-molpro",
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
            "pl2f12-may-lite-molpro",
            "l2f12-may-lite-molpro",
            "pfpa-lite-molpro",
        }:
            assert protocol.payload["core_valence"]["type"] == "oracle_cv_exponential_field"
        else:
            assert protocol.payload["core_valence"]["basis"] == "cc-pwCVTZ"
            assert protocol.payload["core_valence"]["hydrogen_basis"] == "cc-pVTZ"
        assert protocol.payload["core_valence"]["derivative"] == "analytic"
        if protocol.selector == "ppcs2-mrcc":
            assert protocol.payload["f12_correction"]["explicitly_correlated"][
                "derivative"
            ] == "one_sided_totally_symmetric_sonic_numerical"
            assert protocol.payload["f12_correction"]["conventional"][
                "derivative"
            ] == "analytic"


def test_composite_selector_requires_an_explicit_supported_backend() -> None:
    assert resolve_composite_protocol_selector("PCS2", "ORCA") == "pcs2-orca"
    assert resolve_composite_protocol_selector("PCS2", "MRCC") == "pcs2-mrcc"
    assert resolve_composite_protocol_selector("PPCS2", "MRCC") == "ppcs2-mrcc"
    assert resolve_composite_protocol_selector("jun-ChS", "GDV") == "junchs-gdv"
    assert resolve_composite_protocol_selector("jun-ChS", "CFOUR") == "junchs-cfour"
    assert resolve_composite_protocol_selector("jun-ChS", "MOLPRO") == "junchs-molpro"
    assert resolve_composite_protocol_selector("jun-ChS", "auto") == "junchs-gdv"
    assert resolve_composite_protocol_selector("jun-cheap", "GDV") == "junchs-gdv"
    assert resolve_composite_protocol_selector("L2", "MOLPRO") == "l2-molpro"
    assert resolve_composite_protocol_selector("PL2", "ORCA") == "pl2-orca"
    assert resolve_composite_protocol_selector("FAST", "auto") == "fast-molpro"
    assert resolve_composite_protocol_selector("PL2-MP2", "auto") == "pl2-mp2-orca"
    assert resolve_composite_protocol_selector("PL2-F12", "ORCA") == "pl2-f12-orca"
    assert resolve_composite_protocol_selector("PL2-F12", "MOLPRO") == "pl2-f12-molpro"
    assert (
        resolve_composite_protocol_selector("L2-MP2", "l2-mp2-g16")
        == "l2-mp2-g16"
    )
    assert (
        resolve_composite_protocol_selector("PL2-MP2", "pl2-mp2-orca")
        == "pl2-mp2-orca"
    )
    with pytest.raises(ValueError, match="requires model"):
        resolve_composite_protocol_selector("PL2-MP2", "l2-mp2-g16")
    assert (
        resolve_composite_protocol_selector("FPA-Q5/T+CV", "auto")
        == "fpa-q5-t-cv-molpro"
    )
    assert (
        resolve_composite_protocol_selector("FPA-haQ5/haT+CV", "MOLPRO")
        == "fpa-haq5-hat-cv-molpro"
    )
    assert (
        resolve_composite_protocol_selector("L2FPA_lite", "MOLPRO")
        == "l2fpa-lite-molpro"
    )
    with pytest.raises(ValueError, match="backend-specific"):
        resolve_composite_protocol_selector("PPCS2", "auto")


def test_junchs_cfour_uses_five_analytic_gradients_and_packaged_genbas() -> None:
    backend = junchs_cfour_backend(executable="/opt/cfour/bin/xcfour")

    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == JUNCHS_CFOUR_SCHEMA
    assert backend.resolution["formula"] == JUNCHS_CFOUR_FORMULA
    assert len(backend.composite_terms) == 5
    assert all(term.backend.name == "cfour" for term in backend.composite_terms)
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)
    assert all(term.backend.basis_file.name == "junchs-cfour.GENBAS" for term in backend.composite_terms)
    routes = {term.label: term.backend.route for term in backend.composite_terms}
    assert routes["fc-CCSD(T)/jun-cc-pVTZ"] == "FROZEN_CORE=ON"
    assert routes["ae-MP2/wC3"] == "FROZEN_CORE=OFF"
    assert routes["fc-MP2/wC3"] == "FROZEN_CORE=ON"


@pytest.mark.parametrize(
    ("selector", "schema", "high_label"),
    (
        ("fpa-q5-t-cv-molpro", FPA_Q5_T_CV_MOLPRO_SCHEMA, "fc-CCSD(T)/TZ"),
        (
            "fpa-haq5-hat-cv-molpro",
            FPA_HAQ5_HAT_CV_MOLPRO_SCHEMA,
            "fc-CCSD(T)/haTZ",
        ),
    ),
)
def test_warden_sherrill_fpa_uses_correlation_only_cbs_and_universal_cv(
    selector: str, schema: str, high_label: str
) -> None:
    backend = fpa_molpro_backend(selector, executable="/opt/molpro/bin/molpro")

    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == schema
    assert backend.resolution["cbs_scf_source"] == "upper_cardinal_basis"
    assert backend.resolution["core_valence"] == (
        "MP2_all_electron_minus_frozen_core_cc-pwCVTZ"
    )
    assert len(backend.composite_terms) == 8
    terms = {term.label: term for term in backend.composite_terms}
    assert terms[high_label].coefficient == 1.0
    assert terms["ae-MP2/wC3"].coefficient == 1.0
    assert terms["ae-MP2/wC3"].backend.method == "MP2;core"
    assert terms["fc-MP2/wC3"].coefficient == -1.0
    assert terms["fc-MP2/wC3"].backend.method == "MP2"


def test_l2fpa_lite_preserves_sherrill_tq_dz_and_uses_empirical_cv() -> None:
    protocol = load_composite_protocol("l2fpa-lite-molpro")
    backend = fpa_molpro_backend(
        "l2fpa-lite-molpro", executable="/opt/molpro/bin/molpro"
    )

    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == L2FPA_LITE_MOLPRO_SCHEMA
    assert backend.resolution["cbs_cardinals"] == [3, 4]
    assert backend.resolution["cbs_exponent"] == 3
    assert backend.resolution["cbs_scf_source"] == "coextrapolated_with_total_mp2_energy"
    assert backend.resolution["core_valence"] == "ORACLE_CV_radial_exponential"
    assert protocol.payload["focal_point"]["notation"] == "CCSD(T)/[TQZ;delta:DZ]"
    assert protocol.payload["core_valence"]["type"] == "oracle_cv_exponential_field"
    assert len(backend.composite_terms) == 4
    assert tuple(term.coefficient for term in backend.composite_terms) == pytest.approx(
        (1.0, -1.0, -27.0 / 37.0, 64.0 / 37.0)
    )
    assert "HF/TZ" not in {term.label for term in backend.composite_terms}
    assert "HF/QZ" not in {term.label for term in backend.composite_terms}
    assert "ae-MP2/wC3" not in {term.label for term in backend.composite_terms}
    assert "fc-MP2/wC3" not in {term.label for term in backend.composite_terms}
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)


def test_cheap_lite_uses_triple_zeta_ccsd_t_and_total_mp2_tq_completion() -> None:
    protocol = load_composite_protocol("cheap-lite-molpro")
    backend = fpa_molpro_backend(
        "cheap-lite-molpro", executable="/opt/molpro/bin/molpro"
    )

    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == CHEAP_LITE_MOLPRO_SCHEMA
    assert backend.resolution["cbs_cardinals"] == [3, 4]
    assert backend.resolution["cbs_scf_source"] == "coextrapolated_with_total_mp2_energy"
    assert protocol.payload["high_level"]["basis"] == "cc-pV(T+d)Z"
    assert protocol.payload["focal_point"]["notation"] == "CCSD(T)/[TQZ;delta:TZ]"
    assert protocol.payload["core_valence"]["type"] == "oracle_cv_exponential_field"
    assert tuple(term.label for term in backend.composite_terms) == (
        "fc-CCSD(T)/TZ", "fc-MP2/TZ", "fc-MP2/QZ"
    )
    assert tuple(term.coefficient for term in backend.composite_terms) == pytest.approx(
        (1.0, -64.0 / 37.0, 64.0 / 37.0)
    )
    assert all(term.backend.name == "molpro" for term in backend.composite_terms)
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)
    assert all(term.backend.name == "molpro" for term in backend.composite_terms)
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)


def test_linear_composite_assembles_signed_terms_and_provenance(
    monkeypatch, tmp_path: Path
) -> None:
    energies = {"high": -10.0, "ae": -2.0, "fc": -1.5}

    def fake_runner(name, spec, atoms, point, point_dir):
        del name, atoms, point_dir
        gradient = None if spec.method == "high" else np.full(6, energies[spec.method])
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=energies[spec.method],
            gradient_hartree_per_bohr=gradient,
            source=spec.method,
            execution={"energy_evaluations": 1, "gradient_evaluations": int(gradient is not None)},
        )

    monkeypatch.setattr(scan, "_run_qm_scan_point", fake_runner)
    backend = QMScanBackend(
        name="linear_composite",
        composite_terms=(
            QMBackendTerm("high", 1.0, QMScanBackend(name="orca", method="high")),
            QMBackendTerm("ae", 1.0, QMScanBackend(name="orca", method="ae")),
            QMBackendTerm("fc", -1.0, QMScanBackend(name="orca", method="fc")),
        ),
    )
    point = ScanPoint(index=4, displacement=0.0, coordinates_angstrom=np.zeros((2, 3)))

    result = scan._run_linear_composite_scan_point(backend, ("H", "H"), point, tmp_path)

    assert result.energy_hartree == -10.5
    assert result.gradient_hartree_per_bohr is None
    assert result.execution["energy_evaluations"] == 3
    assert result.execution["gradient_evaluations"] == 2
    assert [item["coefficient"] for item in result.execution["composite_terms"]] == [
        1.0,
        1.0,
        -1.0,
    ]


def test_linear_composite_partitions_resources_across_parallel_terms(
    monkeypatch, tmp_path: Path
) -> None:
    lock = Lock()
    active = 0
    maximum_active = 0
    allocations: list[tuple[int, int | None]] = []

    def fake_runner(name, spec, atoms, point, point_dir):
        nonlocal active, maximum_active
        del name, atoms, point_dir
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
            allocations.append((spec.processors, spec.memory_gb))
        time.sleep(0.03)
        with lock:
            active -= 1
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=-1.0,
            source=spec.method,
        )

    monkeypatch.setattr(scan, "_run_qm_scan_point", fake_runner)
    backend = QMScanBackend(
        name="linear_composite",
        composite_parallel_workers=2,
        composite_terms=tuple(
            QMBackendTerm(
                label,
                1.0,
                QMScanBackend(
                    name="orca",
                    method=label,
                    processors=8,
                    memory_gb=16,
                ),
            )
            for label in ("one", "two")
        ),
    )
    point = ScanPoint(index=0, displacement=0.0, coordinates_angstrom=np.zeros((1, 3)))

    result = scan._run_linear_composite_scan_point(backend, ("H",), point, tmp_path)

    assert maximum_active == 2
    assert sorted(allocations) == [(4, 8), (4, 8)]
    assert result.execution["composite_parallel_workers"] == 2
    assert result.execution["composite_parallel_worker_allocation"] == {
        "requested": 2,
        "available_processors_per_point": 8,
        "available_memory_gb_per_point": 16.0,
        "processors_per_term": 4,
        "memory_gb_per_term": 8,
        "source": "backend-specification",
    }


def test_linear_composite_restart_reuses_terms_completed_before_interruption(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    interrupt_second_term = True

    def fake_runner(name, spec, atoms, point, point_dir):
        nonlocal interrupt_second_term
        del name, atoms, point_dir
        calls.append(spec.method)
        if spec.method == "second" and interrupt_second_term:
            interrupt_second_term = False
            raise RuntimeError("simulated interruption")
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=-1.0 if spec.method == "first" else -2.0,
            source=spec.method,
            execution={"process_launches": 1, "energy_evaluations": 1},
        )

    monkeypatch.setattr(scan, "_run_qm_scan_point", fake_runner)
    backend = QMScanBackend(
        name="linear_composite",
        composite_terms=(
            QMBackendTerm("first", 1.0, QMScanBackend(name="orca", method="first")),
            QMBackendTerm("second", 1.0, QMScanBackend(name="orca", method="second")),
        ),
    )
    point = ScanPoint(index=7, displacement=0.001, coordinates_angstrom=np.zeros((1, 3)))

    with pytest.raises(RuntimeError, match="simulated interruption"):
        scan._run_linear_composite_scan_point(backend, ("H",), point, tmp_path)
    resumed = scan._run_linear_composite_scan_point(
        replace(backend, resume_completed_composite_terms=True),
        ("H",),
        point,
        tmp_path,
    )

    assert calls == ["first", "second", "second"]
    assert resumed.energy_hartree == -3.0
    assert [
        item["restart_reused"] for item in resumed.execution["composite_terms"]
    ] == [True, False]


def test_linear_composite_assembles_gradient_when_every_term_has_one(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_runner(name, spec, atoms, point, point_dir):
        del name, atoms, point_dir
        value = float(spec.method)
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=value,
            gradient_hartree_per_bohr=np.full(3, value),
            source=spec.method,
        )

    monkeypatch.setattr(scan, "_run_qm_scan_point", fake_runner)
    backend = QMScanBackend(
        name="linear_composite",
        composite_terms=(
            QMBackendTerm("one", 2.0, QMScanBackend(name="orca", method="1")),
            QMBackendTerm("two", -0.5, QMScanBackend(name="orca", method="2")),
        ),
    )
    point = ScanPoint(index=0, displacement=0.0, coordinates_angstrom=np.zeros((1, 3)))

    result = scan._run_linear_composite_scan_point(backend, ("H",), point, tmp_path)

    assert result.energy_hartree == 1.0
    assert np.array_equal(result.gradient_hartree_per_bohr, np.ones(3))


def test_linear_composite_defers_missing_term_and_retains_analytic_partial_gradient(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_runner(name, spec, atoms, point, point_dir):
        del name, atoms, point_dir
        if spec.method == "high":
            energy = float(np.sum(point.coordinates_angstrom) / scan.BOHR_TO_ANGSTROM)
            gradient = None
        else:
            energy = 3.0
            gradient = np.full(point.coordinates_angstrom.size, 2.0)
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=energy,
            gradient_hartree_per_bohr=gradient,
            source=spec.method,
            execution={"energy_evaluations": 1, "gradient_evaluations": int(gradient is not None)},
        )

    monkeypatch.setattr(scan, "_run_qm_scan_point", fake_runner)
    backend = QMScanBackend(
        name="linear_composite",
        properties=("energy", "gradient"),
        composite_terms=(
            QMBackendTerm("high", 1.0, QMScanBackend(name="orca", method="high")),
            QMBackendTerm("mp2", 0.5, QMScanBackend(name="orca", method="mp2")),
        ),
    )
    point = ScanPoint(index=0, displacement=0.0, coordinates_angstrom=np.zeros((1, 3)))

    result = scan._run_linear_composite_scan_point(backend, ("H",), point, tmp_path)

    assert result.gradient_hartree_per_bohr is None
    assert result.execution["numerical_gradient_terms"] == ["high"]
    assert result.execution["fd_displacements"] == 0
    np.testing.assert_allclose(
        result.execution["composite_partial_analytic_gradient_hartree_per_bohr"],
        np.ones(3),
    )


def test_frozen_composite_uses_one_plus_dynamic_totally_symmetric_sonic_count() -> None:
    from matrix_link.optimizer import (
        OptimizerSettings,
        _frozen_composite_sonic_gradient,
    )

    backend = QMScanBackend(
        name="linear_composite",
        gradient_mode="sonic_one_sided_hybrid",
        composite_terms=(
            QMBackendTerm(
                "high",
                1.0,
                QMScanBackend(
                    name="orca",
                    method="high",
                    gradient_mode="energy",
                    numerical_gradient_step_bohr=1.0e-3,
                ),
            ),
            QMBackendTerm(
                "mp2",
                1.0,
                QMScanBackend(name="orca", method="mp2", gradient_mode="analytic"),
            ),
        ),
    )
    calls: list[tuple[np.ndarray, QMScanBackend]] = []

    class Service:
        coordinate_model = SimpleNamespace(kind="sonic")
        _sonic_definition = SimpleNamespace(
            point_group="C2V",
            gics=(
                SimpleNamespace(irrep="A1"),
                SimpleNamespace(irrep="A1"),
                SimpleNamespace(irrep="B2"),
            ),
        )
        _sonic_coordinate_indices = (0, 1, 2)

        def __init__(self) -> None:
            self.backend = backend

        @staticmethod
        def optimizer_covector_from_cartesian(_gradient, _coordinates):
            return np.asarray([0.5, 0.7, 99.0])

        @staticmethod
        def evaluate(q, *, backend_override, **_kwargs):
            vector = np.asarray(q, dtype=float)
            calls.append((vector.copy(), backend_override))
            energy = 5.0 + 2.0 * vector[0] + 3.0 * vector[1]
            return SimpleNamespace(
                energy_hartree=energy,
                execution={"composite_numerical_energy_hartree": energy},
            )

    current = SimpleNamespace(
        coordinates_angstrom=np.zeros((1, 3)),
        result=SimpleNamespace(
            execution={
                "composite_numerical_energy_hartree": 5.0,
                "composite_partial_analytic_gradient_hartree_per_bohr": [1.0, 1.0, 1.0],
            }
        ),
    )
    gradient, info = _frozen_composite_sonic_gradient(
        Service(),
        current,
        np.zeros(3),
        OptimizerSettings(fd_totally_symmetric_only=True, fd_parallel_workers=1),
    )

    assert len(calls) == 2
    assert all(len(item.composite_terms) == 1 for _, item in calls)
    assert all(item.composite_terms[0].label == "high" for _, item in calls)
    assert [vector.tolist() for vector, _ in calls] == [
        [1.0e-3, 0.0, 0.0],
        [0.0, 1.0e-3, 0.0],
    ]
    assert gradient == pytest.approx([2.5, 3.7, 0.0])
    assert info["totally_symmetric_sonic_coordinate_count"] == 2
    assert info["numerical_term_evaluations_per_gradient"] == 3


def test_frozen_composite_switches_to_two_sided_only_for_stall_recovery() -> None:
    from matrix_link.optimizer import OptimizerSettings, _frozen_composite_sonic_gradient

    backend = QMScanBackend(
        name="linear_composite",
        gradient_mode="sonic_one_sided_hybrid",
        composite_terms=(
            QMBackendTerm(
                "pno-f12",
                1.0,
                QMScanBackend(
                    name="molpro",
                    method="PNO-LCCSD(T)-F12",
                    gradient_mode="energy",
                    numerical_gradient_step_bohr=3.0e-3,
                ),
            ),
        ),
    )
    calls: list[np.ndarray] = []

    class Service:
        coordinate_model = SimpleNamespace(kind="sonic")
        _sonic_definition = SimpleNamespace(
            point_group="C1", gics=(SimpleNamespace(irrep="A"),)
        )
        _sonic_coordinate_indices = (0,)

        def __init__(self) -> None:
            self.backend = backend

        @staticmethod
        def optimizer_covector_from_cartesian(_gradient, _coordinates):
            return np.zeros(1)

        @staticmethod
        def evaluate(q, **_kwargs):
            vector = np.asarray(q, dtype=float)
            calls.append(vector.copy())
            energy = 4.0 + 2.0 * vector[0] + 5.0 * vector[0] ** 2
            return SimpleNamespace(
                energy_hartree=energy,
                execution={"composite_numerical_energy_hartree": energy},
            )

    current = SimpleNamespace(
        coordinates_angstrom=np.zeros((1, 3)),
        result=SimpleNamespace(
            execution={
                "composite_numerical_energy_hartree": 4.0,
                "composite_partial_analytic_gradient_hartree_per_bohr": None,
            }
        ),
    )
    settings = OptimizerSettings(
        fd_totally_symmetric_only=True,
        fd_parallel_workers=1,
        fd_stencil_policy="stalled_two_sided",
    )

    forward, forward_info = _frozen_composite_sonic_gradient(
        Service(), current, np.zeros(1), settings
    )
    central, central_info = _frozen_composite_sonic_gradient(
        Service(), current, np.zeros(1), settings, force_two_sided=True
    )

    assert forward == pytest.approx([2.015])
    assert forward_info["mode"] == "one-sided"
    assert forward_info["numerical_term_evaluations_per_gradient"] == 2
    assert central == pytest.approx([2.0])
    assert central_info["mode"] == "two-sided"
    assert central_info["numerical_term_evaluations_per_gradient"] == 3
    assert [value.tolist() for value in calls] == [[0.003], [0.003], [-0.003]]


def test_frozen_composite_reuses_capability_gated_central_restart(tmp_path: Path) -> None:
    from matrix_link.optimizer import OptimizerSettings, _frozen_composite_sonic_gradient

    restart = tmp_path / "central.gbw"
    restart.write_bytes(b"ORCA restart")
    backend = QMScanBackend(
        name="linear_composite",
        gradient_mode="sonic_one_sided_hybrid",
        composite_terms=(
            QMBackendTerm(
                "high",
                1.0,
                QMScanBackend(
                    name="orca",
                    method="high",
                    gradient_mode="energy",
                    numerical_gradient_step_bohr=1.0e-3,
                    restart_reuse_for_displacements=True,
                ),
            ),
        ),
    )
    displaced_backends: list[QMScanBackend] = []

    class Service:
        coordinate_model = SimpleNamespace(kind="sonic")
        _sonic_definition = SimpleNamespace(
            point_group="C1",
            gics=(SimpleNamespace(irrep="A"),),
        )
        _sonic_coordinate_indices = (0,)

        def __init__(self) -> None:
            self.backend = backend

        @staticmethod
        def optimizer_covector_from_cartesian(_gradient, _coordinates):
            return np.zeros(1)

        @staticmethod
        def evaluate(q, *, backend_override, **_kwargs):
            displaced_backends.append(backend_override)
            energy = 2.0 + float(np.asarray(q)[0])
            return SimpleNamespace(
                energy_hartree=energy,
                execution={"composite_numerical_energy_hartree": energy},
            )

    current = SimpleNamespace(
        coordinates_angstrom=np.zeros((1, 3)),
        result=SimpleNamespace(
            execution={
                "composite_numerical_energy_hartree": 2.0,
                "composite_partial_analytic_gradient_hartree_per_bohr": None,
                "composite_terms": [
                    {
                        "label": "high",
                        "restart_artifact": str(restart),
                        "restart_projection": "FMatrix",
                        "restart_reuse_for_displacements": True,
                    }
                ],
            }
        ),
    )

    gradient, info = _frozen_composite_sonic_gradient(
        Service(),
        current,
        np.zeros(1),
        OptimizerSettings(fd_totally_symmetric_only=True, fd_parallel_workers=1),
    )

    assert gradient == pytest.approx([1.0])
    displaced_term = displaced_backends[0].composite_terms[0].backend
    assert displaced_term.restart_artifact == restart
    assert displaced_term.restart_projection == "FMatrix"
    assert info["restart_reused_numerical_term_labels"] == ["high"]


def test_frozen_composite_does_not_numerically_redifferentiate_empirical_cv() -> None:
    from matrix_link.optimizer import OptimizerSettings, _frozen_composite_sonic_gradient

    backend = QMScanBackend(
        name="linear_composite",
        gradient_mode="sonic_one_sided_hybrid",
        composite_terms=(
            QMBackendTerm(
                "f12",
                1.0,
                QMScanBackend(
                    name="molpro",
                    method="CCSD(T)-F12b,SCALE_TRIP=1",
                    gradient_mode="energy",
                    numerical_gradient_step_bohr=1.0e-3,
                ),
            ),
        ),
    )

    class Service:
        coordinate_model = SimpleNamespace(kind="sonic")
        _sonic_definition = SimpleNamespace(
            point_group="C1", gics=(SimpleNamespace(irrep="A"),)
        )
        _sonic_coordinate_indices = (0,)

        def __init__(self) -> None:
            self.backend = backend

        @staticmethod
        def optimizer_covector_from_cartesian(_gradient, _coordinates):
            return np.asarray([0.4])

        @staticmethod
        def evaluate(q, **_kwargs):
            coordinate = float(np.asarray(q)[0])
            numerical = 3.0 + 2.0 * coordinate
            empirical_cv = 7.0 + 11.0 * coordinate
            return SimpleNamespace(
                energy_hartree=numerical + empirical_cv,
                execution={"composite_numerical_energy_hartree": numerical},
            )

    current = SimpleNamespace(
        coordinates_angstrom=np.zeros((1, 3)),
        result=SimpleNamespace(
            execution={
                "composite_numerical_energy_hartree": 3.0,
                "composite_partial_analytic_gradient_hartree_per_bohr": [0.4, 0.0, 0.0],
            }
        ),
    )
    gradient, _ = _frozen_composite_sonic_gradient(
        Service(),
        current,
        np.zeros(1),
        OptimizerSettings(fd_totally_symmetric_only=True, fd_parallel_workers=1),
    )

    assert gradient == pytest.approx([2.4])


def test_composite_backend_json_round_trip() -> None:
    backend = pcs_orca_backend(processors=3, memory_gb=8)

    restored = qm_scan_backend_from_dict(asdict(backend))

    assert restored == backend
    assert len(restored.composite_terms) == 3


def test_ppcs2_orca_uses_f12_only_for_coupled_cluster_term() -> None:
    backend = pcs_orca_backend(tight_pno=True)
    high, all_electron, frozen_core = backend.composite_terms

    assert high.backend.method == "F12-CCSD(T)"
    assert high.backend.basis == "may-cc-pVTZ"
    assert "PNO" not in high.backend.route
    assert "cc-pVDZ-F12-CABS" in high.backend.route
    assert all_electron.backend.method == frozen_core.backend.method == "MP2"
    assert all_electron.backend.basis == frozen_core.backend.basis == "cc-pwCVTZ"
    assert "NoFrozenCore" in all_electron.backend.route
    assert "FrozenCore" in frozen_core.backend.route
    assert "F12" not in all_electron.backend.route
    assert "F12" not in frozen_core.backend.route
    assert high.backend.basis_file is not None
    assert high.backend.basis_file.name == "may-cc-pVTZ.orca"
    assert backend.resolution["gradient_coordinates"] == "totally_symmetric_SONIC"


def test_pcs_mrcc_composite_has_the_same_three_term_contract() -> None:
    backend = pcs_mrcc_backend(processors=2, memory_gb=4)
    high, all_electron, frozen_core = backend.composite_terms
    assert high.backend.name == all_electron.backend.name == frozen_core.backend.name == "mrcc"
    assert high.label == "CCSD(F12*)(T+)/may-cc-pVTZ"
    assert high.backend.method == "CCSD(F12*)(T+)"
    assert high.backend.basis_file is not None
    assert high.backend.basis_file.name == "may-cc-pVTZ.GENBAS"
    assert all_electron.backend.method == frozen_core.backend.method == "DF-MP2"
    assert "core=corr" in all_electron.backend.route
    assert frozen_core.backend.route == ""
    assert backend.resolution["gradient_coordinates"] == "totally_symmetric_SONIC"
    assert backend.resolution["schema"] == PCS2_MRCC_SCHEMA
    assert backend.resolution["formula"] == PCS2_MRCC_FORMULA
    assert backend.resolution["protocol_selector"] == "pcs2-mrcc"
    assert backend.resolution["triples"] == "T+"
    assert backend.resolution["F12_ansatz"] == "F12*"


def test_ppcs2_mrcc_is_lno_plus_delta_f12_plus_core_valence() -> None:
    backend = ppcs2_mrcc_backend(processors=4, memory_gb=8)
    assert len(backend.composite_terms) == 5
    high, mp2_f12, mp2, all_electron, frozen_core = backend.composite_terms
    assert (high.coefficient, high.backend.method, high.backend.basis) == (
        1.0,
        "LNO-CCSD(T)",
        "jun-cc-pVTZ",
    )
    assert high.backend.basis_file is not None
    assert high.backend.basis_file.name == "jun-cc-pVTZ.GENBAS"
    assert (mp2_f12.coefficient, mp2_f12.backend.method) == (1.0, "MP2-F12")
    assert (mp2.coefficient, mp2.backend.method, mp2.backend.gradient_mode) == (
        -1.0,
        "DF-MP2",
        "analytic",
    )
    assert (all_electron.coefficient, all_electron.backend.basis) == (1.0, "cc-pwCVTZ")
    assert "core=corr" in all_electron.backend.route
    assert (frozen_core.coefficient, frozen_core.backend.basis) == (-1.0, "cc-pwCVTZ")
    assert backend.resolution["formula"] == PPCS2_MRCC_FORMULA


def test_junchs_gdv_has_cbs_and_core_valence_terms_with_frozen_derivatives() -> None:
    backend = junchs_gdv_backend(processors=4, memory_gb=8)
    assert len(backend.composite_terms) == 5
    high, mp2_qz, mp2_tz, all_electron, frozen_core = backend.composite_terms
    coefficient = 64.0 / 37.0
    assert (high.coefficient, high.backend.name, high.backend.method) == (
        1.0,
        "gdv",
        "CCSD(T)",
    )
    assert high.backend.basis == "jun-cc-pVTZ"
    assert high.backend.gradient_mode == "energy"
    assert backend.restart_reuse_for_displacements is True
    assert high.backend.restart_reuse_for_displacements is True
    assert high.backend.gaussian_native_checkpoint_restart is True
    assert "Force" not in scan._gaussian_route(high.backend)
    assert mp2_qz.coefficient == pytest.approx(coefficient)
    assert mp2_qz.backend.basis == "jun-cc-pVQZ"
    assert mp2_tz.coefficient == pytest.approx(-coefficient)
    assert mp2_tz.backend.basis == "jun-cc-pVTZ"
    assert mp2_qz.backend.gradient_mode == mp2_tz.backend.gradient_mode == "analytic"
    assert "MP2/jun-cc-pVQZ" in mp2_qz.backend.route
    assert "MP2/jun-cc-pVTZ" in mp2_tz.backend.route
    assert all_electron.coefficient == 1.0
    assert frozen_core.coefficient == -1.0
    assert all_electron.backend.basis == frozen_core.backend.basis == "cc-pwCVTZ"
    assert "MP2=FULL/Gen" in all_electron.backend.route
    assert "MP2/Gen" in frozen_core.backend.route
    assert all_electron.backend.basis_file is not None
    assert frozen_core.backend.basis_file == all_electron.backend.basis_file
    assert all_electron.backend.basis_file.name == "cc-pwCVTZ.g94"
    assert backend.resolution["schema"] == JUNCHS_GDV_SCHEMA
    assert backend.resolution["formula"] == JUNCHS_GDV_FORMULA
    assert backend.resolution["protocol_selector"] == "junchs-gdv"
    assert backend.resolution["cbs_exponent"] == 3
    assert backend.resolution["cbs_cardinals"] == [3, 4]


def test_junchs_gdv_routes_are_authorized_only_by_the_pinned_protocol(tmp_path) -> None:
    from matrix_gaussian import write_gaussian_point_input

    backend = junchs_gdv_backend(processors=4, memory_gb=8)
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    for index, term in enumerate(backend.composite_terms):
        route = scan._gaussian_route(term.backend)
        if term.backend.gradient_mode == "analytic":
            route = f"{route} Force"
        override = scan._gaussian_route_override(term.backend, route)
        path = write_gaussian_point_input(
            tmp_path / f"term-{index}.gjf",
            atoms,
            coordinates,
            route=route,
            ensure_force=term.backend.gradient_mode == "analytic",
            route_override=override,
        )
        text = path.read_text(encoding="utf-8")
        assert "SCF=" not in text
        assert "XQC" not in text
        assert "NoSymm" not in text
        assert "jun-ChS" not in text
    unbound = backend.composite_terms[0].backend
    unbound = type(unbound)(**{**asdict(unbound), "resolution": {}})
    route = scan._gaussian_route(unbound)
    assert scan._gaussian_route_override(unbound, route) is None


def test_junchs_initial_hessian_route_is_bound_to_the_pinned_protocol() -> None:
    from matrix_gaussian import validate_gaussian_route_policy
    from matrix_link.optimizer import _frozen_composite_initial_hessian_route_override

    protocol = load_composite_protocol("junchs-gdv")
    route = str(protocol.payload["initialization"]["route"])
    assert "SCF=" not in route
    assert "XQC" not in route
    assert "NoSymm" not in route
    override = _frozen_composite_initial_hessian_route_override(
        selector=protocol.selector,
        protocol_id=protocol.protocol_id,
        protocol_sha256=protocol.sha256,
        engine="gdv",
        route=route,
    )
    assert validate_gaussian_route_policy(route, override=override) == frozenset()
    with pytest.raises(RuntimeError, match="route differs"):
        _frozen_composite_initial_hessian_route_override(
            selector=protocol.selector,
            protocol_id=protocol.protocol_id,
            protocol_sha256=protocol.sha256,
            engine="gdv",
            route="#p B3LYP/6-31G* Freq",
        )


def test_frozen_molpro_l2_f12_accepts_its_exact_g16_hessian_route() -> None:
    from matrix_link.optimizer import _frozen_composite_initial_hessian_route_override

    protocol = load_composite_protocol("pcs2-molpro")
    route = protocol.payload["initialization"]["route"]
    assert (
        _frozen_composite_initial_hessian_route_override(
            selector=protocol.selector,
            protocol_id=protocol.protocol_id,
            protocol_sha256=protocol.sha256,
            engine="g16",
            route=route,
        )
        is None
    )
    with pytest.raises(RuntimeError, match="route differs"):
        _frozen_composite_initial_hessian_route_override(
            selector=protocol.selector,
            protocol_id=protocol.protocol_id,
            protocol_sha256=protocol.sha256,
            engine="g16",
            route=route + " Grid7",
        )


def test_molpro_l2_f12_uses_standard_tz_scaled_triples_cabs_and_explicit_cv() -> None:
    from matrix_link import pcs2_molpro_backend

    high, all_electron, frozen_core = pcs2_molpro_backend().composite_terms
    assert high.label == "CCSD(T*)-F12b+CABS/cc-pV(T+d)Z"
    assert high.backend.basis == "cc-pV(T+d)Z"
    assert high.backend.basis_file is not None
    assert high.backend.basis_file.name == "cc-pV(T+d)Z.molpro"
    assert "SCALE_TRIP=1" in high.backend.method
    assert "F12b" in high.backend.method
    assert "CABS_SINGLES=1" in high.backend.method
    assert high.backend.restart_reuse_for_displacements is True
    assert all_electron.backend.method == "MP2;core"
    assert frozen_core.backend.method == "MP2"


def test_molpro_canonical_f12_uses_cabs_ri_for_standard_tz_basis(tmp_path: Path) -> None:
    from matrix_link import pcs2_molpro_backend
    from matrix_molpro import write_molpro_point_input

    high = pcs2_molpro_backend().composite_terms[0].backend
    path = write_molpro_point_input(
        tmp_path / "canonical.com",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        method=high.method,
        basis=high.basis,
        gradient=False,
        basis_definition=high.basis_file,
    )

    text = path.read_text(encoding="utf-8")
    assert "s, H , 3.387000E+01" in text
    assert "s, O ," in text
    assert "s, HE ," not in text
    assert "s, NA ," not in text
    assert "explicit,ri_basis=ri,df_basis=df,df_basis_exch=jk" in text
    assert "default=vtz-f12/cabs" in text
    assert "\nhf\n" in text
    assert "df-hf,basis=jk" not in text


def test_junchs_molpro_uses_five_conventional_analytic_gradients(tmp_path: Path) -> None:
    from matrix_molpro import write_molpro_point_input

    backend = junchs_molpro_backend()
    high, upper, lower, all_electron, frozen_core = backend.composite_terms
    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == JUNCHS_MOLPRO_SCHEMA
    assert backend.resolution["formula"] == JUNCHS_MOLPRO_FORMULA
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)
    assert high.backend.method == "CCSD(T)"
    assert high.backend.basis_file.name == "jun-cc-pVTZ.molpro"
    assert lower.backend.basis_file.name == "jun-cc-pVTZ.molpro"
    assert upper.backend.basis_file.name == "jun-cc-pVQZ.molpro"
    assert all_electron.backend.method == "MP2;core"
    assert frozen_core.backend.method == "MP2"

    path = write_molpro_point_input(
        tmp_path / "junchs.com",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        method=high.backend.method,
        basis=high.backend.basis,
        gradient=True,
        basis_definition=high.backend.basis_file,
    )

    text = path.read_text(encoding="utf-8")
    assert "F12" not in text
    assert "explicit," not in text
    assert "df-hf" not in text
    assert "\nhf\n" in text
    assert "{CCSD(T)}" in text
    assert text.rstrip().endswith("forces")


def test_molpro_pno_f12_uses_jkfit_context_ri_basis(tmp_path: Path) -> None:
    from matrix_molpro import write_molpro_point_input

    high = ppcs2_molpro_backend().composite_terms[0].backend
    path = write_molpro_point_input(
        tmp_path / "pno.com",
        ("S", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        method=high.method,
        basis=high.basis,
        gradient=False,
        basis_definition=high.basis_file,
    )

    text = path.read_text(encoding="utf-8")
    assert "set,pnori,context=jkfit" in text
    assert "explicit,ri_basis=pnori,df_basis=df,df_basis_exch=jk" in text
    assert "RIERR" not in text


def test_l2_molpro_is_canonical_tz_plus_explicit_core_valence() -> None:
    backend = l2_molpro_backend(processors=4, memory_gb=8)
    high, all_electron, frozen_core = backend.composite_terms

    assert backend.gradient_mode == "analytic"
    assert backend.resolution["schema"] == L2_MOLPRO_SCHEMA
    assert backend.resolution["formula"] == L2_MOLPRO_FORMULA
    assert high.label == "fc-CCSD(T)/def2-TZVPP"
    assert high.backend.method == "CCSD(T)"
    assert high.backend.basis == "def2-TZVPP"
    assert high.backend.basis_file.name == "def2-TZVPP.molpro"
    assert all_electron.backend.method == "MP2;core"
    assert frozen_core.backend.method == "MP2"
    assert all_electron.backend.basis == frozen_core.backend.basis == "cc-pwCVTZ"
    assert all(term.backend.gradient_mode == "analytic" for term in backend.composite_terms)


def test_pl2_orca_is_dlpno_tz_plus_explicit_core_valence() -> None:
    backend = pl2_orca_backend(processors=4, memory_gb=8)
    high, all_electron, frozen_core = backend.composite_terms

    assert backend.gradient_mode == "sonic_one_sided_hybrid"
    assert backend.resolution["schema"] == PL2_ORCA_SCHEMA
    assert backend.resolution["formula"] == PL2_ORCA_FORMULA
    assert high.label == "DLPNO-CCSD(T)/def2-TZVPP"
    assert high.backend.method == "DLPNO-CCSD(T)"
    assert high.backend.basis == "def2-TZVPP"
    assert high.backend.basis_file.name == "def2-TZVPP.orca"
    assert "TightPNO" in high.backend.route
    assert "def2-TZVPP/C" in high.backend.route
    assert "def2/J" in high.backend.route
    assert high.backend.gradient_mode == "energy"
    assert all_electron.backend.gradient_mode == frozen_core.backend.gradient_mode == "analytic"


def test_pl2_mp2_has_local_recovery_conventional_cbs_and_cv() -> None:
    backend = pl2_mp2_orca_backend(processors=8, memory_gb=16)
    high, local_mp2, conventional_tz, conventional_qz, all_electron, frozen_core = (
        backend.composite_terms
    )

    assert backend.resolution["schema"] == PL2_MP2_ORCA_SCHEMA
    assert backend.resolution["formula"] == PL2_MP2_ORCA_FORMULA
    assert (high.coefficient, high.backend.method) == (1.0, "DLPNO-CCSD(T)")
    assert (local_mp2.coefficient, local_mp2.backend.method) == (-1.0, "DLPNO-MP2")
    assert conventional_tz.coefficient == pytest.approx(1.0 - 64.0 / 37.0)
    assert conventional_qz.coefficient == pytest.approx(64.0 / 37.0)
    assert conventional_tz.backend.method == conventional_qz.backend.method == "RI-MP2"
    assert conventional_tz.backend.basis == "def2-TZVPP"
    assert conventional_qz.backend.basis == "def2-QZVPP"
    assert (all_electron.coefficient, frozen_core.coefficient) == (1.0, -1.0)


@pytest.mark.parametrize(
    ("selector", "schema", "formula", "expected_methods"),
    (
        (
            "pl2-f12-orca",
            PL2_F12_ORCA_SCHEMA,
            PL2_F12_ORCA_FORMULA,
            ("DLPNO-CCSD(T)-F12", "F12-RI-MP2", "DLPNO-MP2-F12/D"),
        ),
        (
            "pl2-f12-molpro",
            PL2_F12_MOLPRO_SCHEMA,
            PL2_F12_MOLPRO_FORMULA,
            ("PNO-LCCSD(T)-F12,SCALE_TRIP=1", "MP2-F12", "PNO-LMP2-F12"),
        ),
    ),
)
def test_pl2_f12_has_conventional_minus_local_mp2_f12_recovery_without_cbs(
    selector: str,
    schema: str,
    formula: str,
    expected_methods: tuple[str, str, str],
) -> None:
    protocol = load_composite_protocol(selector)
    backend = composite_protocol_backend(selector, processors=8, memory_gb=16)
    high, conventional_f12, local_f12, all_electron, frozen_core = backend.composite_terms

    assert protocol.payload.get("cbs_correction") is None
    assert backend.resolution["schema"] == schema
    assert backend.resolution["formula"] == formula
    assert tuple(
        term.backend.method for term in (high, conventional_f12, local_f12)
    ) == expected_methods
    assert tuple(
        term.coefficient for term in (high, conventional_f12, local_f12)
    ) == (1.0, 1.0, -1.0)
    assert all(
        term.backend.basis == "may-cc-pVTZ"
        for term in (high, conventional_f12, local_f12)
    )
    assert all(
        term.backend.gradient_mode == "energy"
        for term in (high, conventional_f12, local_f12)
    )
    assert (all_electron.coefficient, frozen_core.coefficient) == (1.0, -1.0)
    assert all_electron.backend.basis == frozen_core.backend.basis == "cc-pwCVTZ"
    assert all_electron.backend.gradient_mode == frozen_core.backend.gradient_mode == "analytic"


def test_fast_is_modified_sherrill_fastest_model_with_zero_cost_empirical_cv() -> None:
    backend = fast_molpro_backend(processors=4, memory_gb=8)
    high, density_based = backend.composite_terms

    assert backend.gradient_mode == "sonic_one_sided_hybrid"
    assert backend.resolution["schema"] == FAST_MOLPRO_SCHEMA
    assert backend.resolution["formula"] == FAST_MOLPRO_FORMULA
    assert "CCSD(T)/[TQZ;delta:DZ]" in backend.resolution["source_focal_point"]
    assert "cancel exactly" in backend.resolution["algebraic_reduction"]
    assert high.label == "fc-CCSD(T)/def2-SVP"
    assert high.backend.method == "CCSD(T)"
    assert high.backend.basis == "def2-SVP"
    assert high.backend.gradient_mode == "analytic"
    assert density_based.label == "density-based BSIE(PBEC)/def2-SVP"
    assert density_based.backend.method == "DF-BASCORR(PBEC)"
    assert density_based.backend.gradient_mode == "energy"
    assert density_based.backend.numerical_gradient_step_bohr == pytest.approx(1.0e-3)
    assert len(backend.composite_terms) == 2
    protocol = load_composite_protocol("fast-molpro")
    assert protocol.payload["core_valence"]["type"] == "oracle_cv_exponential_field"
    assert backend.resolution["term_derivative_sources"]["ORACLE CV exponential field"] == (
        "analytic_LINK"
    )


@pytest.mark.parametrize(
    ("selector", "expected_methods"),
    [
        (
            "pl2-lite-f12-molpro",
            ("PNO-LCCSD(T)-F12,SCALE_TRIP=1,CABS_SINGLES=1",),
        ),
        (
            "pl2-lite-mp2-molpro",
            ("DELTA-PNO-LCCSD(T)-MP2", "MP2"),
        ),
        (
            "pl2-lite-db-molpro",
            ("DELTA-PNO-LCCSD(T)-HF,DOMOPT=TIGHT", "HF", "DF-BASCORR(PBEC)"),
        ),
        (
            "l2-lite-db-molpro",
            ("DELTA-CCSD(T)-HF", "HF", "DF-BASCORR(PBEC)"),
        ),
        (
            "l2-lite-f12-molpro",
            ("CCSD(T)-F12b,SCALE_TRIP=1,CABS_SINGLES=1",),
        ),
    ],
)
def test_lite_molpro_protocols_match_the_five_approved_equations(
    selector: str, expected_methods: tuple[str, ...]
) -> None:
    protocol = load_composite_protocol(selector)
    backend = composite_protocol_backend(selector, processors=8, memory_gb=16)

    assert backend.gradient_mode == "sonic_one_sided_hybrid"
    assert tuple(term.backend.method for term in backend.composite_terms) == expected_methods
    assert protocol.payload["core_valence"]["type"] == "oracle_cv_exponential_field"
    assert backend.resolution["term_derivative_sources"]["ORACLE CV exponential field"] == (
        "analytic_LINK"
    )
    if selector.endswith("f12-molpro"):
        assert protocol.payload["high_level"]["cabs_singles"] == (
            "included_in_molpro_total_energy"
        )
        assert "HF/cc-pV(Q+d)Z" not in protocol.payload["formula"]
    elif selector == "pl2-lite-mp2-molpro":
        assert protocol.payload["mp2_reference"]["basis"] == "cc-pV(Q+d)Z"
    else:
        assert protocol.payload["hf_reference"]["basis"] == "cc-pV(Q+d)Z"
    if selector == "pl2-lite-db-molpro":
        assert protocol.payload["high_level"]["domain_optimization"] == "TIGHT"


def test_pl2_lite_db_molpro_uses_tight_pno_domains(tmp_path: Path) -> None:
    from matrix_molpro import write_molpro_point_input

    high = composite_protocol_backend("pl2-lite-db-molpro").composite_terms[0].backend
    path = write_molpro_point_input(
        tmp_path / "pl2-lite-db.com",
        ("N", "N", "O"),
        ((1.1, 0.0, 0.0), (0.0, 0.0, 0.0), (-1.2, 0.0, 0.0)),
        method=high.method,
        basis=high.basis,
        gradient=False,
        basis_definition=high.basis_file,
    )

    assert "{pno-lccsd(t),domopt=tight}" in path.read_text(encoding="utf-8").casefold()


def test_l2_lite_db_canonical_delta_is_energy_only_for_numerical_gradient(
    tmp_path: Path,
) -> None:
    from matrix_molpro import write_molpro_point_input

    high = composite_protocol_backend("l2-lite-db-molpro").composite_terms[0].backend
    path = write_molpro_point_input(
        tmp_path / "l2-lite-db.com",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58)),
        method=high.method,
        basis=high.basis,
        gradient=False,
        basis_definition=high.basis_file,
    )
    text = path.read_text(encoding="utf-8")
    assert "{CCSD(T)}" in text
    assert "edelta_dz=ecc_dz-ehf_dz" in text
    assert "forces" not in text.casefold()


def test_lite_molpro_custom_tz_inputs_define_pno_fitting_and_cabs_sets(
    tmp_path: Path,
) -> None:
    from matrix_molpro import write_molpro_point_input

    for selector in ("pl2-lite-f12-molpro", "pl2-lite-mp2-molpro"):
        high = composite_protocol_backend(selector).composite_terms[0].backend
        path = write_molpro_point_input(
            tmp_path / f"{selector}.com",
            ("O", "H", "H"),
            ((0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58)),
            method=high.method,
            basis=high.basis,
            gradient=False,
            basis_definition=high.basis_file,
        )
        text = path.read_text(encoding="utf-8")
        if selector == "pl2-lite-f12-molpro":
            assert "df-hf,basis=jk" in text
            assert "CABS_SINGLES=1" in text
            assert "set,pnori,context=jkfit" in text
        else:
            assert "basis={\ndefault=cc-pVTZ\n}" in text
            assert "\ndf-hf\n" in text
            assert "{pno-lccsd(t)}" in text
            assert "{df-mp2}" not in text
            assert "ehf_dz=energy" not in text


def test_cv_field_is_preserved_in_frozen_composite_analytic_partial() -> None:
    from matrix_link.cv_layer import add_cv_exponential_field
    from matrix_chem import evaluate_cv_exponential_field

    base_gradient = np.zeros(9)
    result = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        backend_coordinates_angstrom=np.asarray(
            ((0.0, 0.0, 0.0), (0.0, 0.96, 0.0), (0.0, -0.96, 0.0))
        ),
        energy_hartree=-76.0,
        gradient_hartree_per_bohr=base_gradient.copy(),
        hessian_hartree_per_bohr2=None,
        status="completed",
        message="",
        source="test",
        execution={
            "composite_partial_analytic_gradient_hartree_per_bohr": base_gradient.tolist(),
            "composite_numerical_energy_hartree": -0.1,
        },
    )

    updated = add_cv_exponential_field(
        result,
        (8, 1, 1),
        result.backend_coordinates_angstrom,
        ((0, 1), (0, 2)),
    )
    field = evaluate_cv_exponential_field(
        (8, 1, 1), result.backend_coordinates_angstrom, ((0, 1), (0, 2))
    )

    assert np.allclose(
        updated.execution["composite_partial_analytic_gradient_hartree_per_bohr"],
        field.gradient_hartree_per_bohr,
    )
    assert updated.execution["composite_numerical_energy_hartree"] == pytest.approx(-0.1)


def test_molpro_density_based_correction_is_energy_only_and_uses_pbec(
    tmp_path: Path,
) -> None:
    from matrix_molpro import write_molpro_point_input

    correction = fast_molpro_backend().composite_terms[1].backend
    path = write_molpro_point_input(
        tmp_path / "bascorr.com",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        method=correction.method,
        basis=correction.basis,
        gradient=False,
        basis_definition=correction.basis_file,
    )

    text = path.read_text(encoding="utf-8")
    assert "symmetry,nosym" in text
    assert "df-hf,basis=jk" in text
    assert "{cfit,basis=df}" in text
    assert "{df-bascorr,core=1,cfun=PBEC}" in text
    assert "energy=ecmd" in text
    assert "forces" not in text
    with pytest.raises(ValueError, match="energy-only"):
        write_molpro_point_input(
            tmp_path / "invalid-gradient.com",
            ("O", "H", "H"),
            ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
            method=correction.method,
            basis=correction.basis,
            gradient=True,
            basis_definition=correction.basis_file,
        )


def test_ppcs2_input_deck_exposes_parallel_resource_controls(tmp_path: Path) -> None:
    path = tmp_path / "ppcs2.inp"
    path.write_text(
        "%Backend=ppcs2-orca\n%Processors=2\n%MemoryGB=8\n"
        "%FDWorkers=3\n%CompositeWorkers=1\n# MATRIX Opt=SONIC\n\n"
        "acetylene\n\n0 1\nC 0 0 -0.6\nC 0 0 0.6\nH 0 0 -1.66\nH 0 0 1.66\n\n",
        encoding="utf-8",
    )

    deck = read_optimization_input(path)

    assert deck.model == "PL2-F12"
    assert deck.processors == 2
    assert deck.memory_gb == 8
    assert deck.fd_parallel_workers == 3
    assert deck.composite_parallel_workers == 1


def test_ppcs2_mrcc_input_deck_selects_the_mrcc_factory(tmp_path: Path) -> None:
    path = tmp_path / "ppcs2-mrcc.inp"
    path.write_text(
        "%Backend=ppcs2-mrcc\n%Processors=2\n%MemoryGB=8\n"
        "%CompositeWorkers=1\n# MATRIX Opt=SONIC\n\n"
        "acetylene\n\n0 1\nC 0 0 -0.6\nC 0 0 0.6\nH 0 0 -1.66\nH 0 0 1.66\n\n",
        encoding="utf-8",
    )

    deck = read_optimization_input(path)

    assert deck.backend == "ppcs2-mrcc"
    assert deck.model == "PL2-F12"


def test_junchs_input_deck_selects_the_frozen_gdv_protocol(tmp_path: Path) -> None:
    path = tmp_path / "junchs-gdv.inp"
    path.write_text(
        "%Backend=junchs-gdv\n%Processors=2\n%MemoryGB=8\n"
        "%CompositeWorkers=4\n# MATRIX Opt=SONIC\n\n"
        "water\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\n",
        encoding="utf-8",
    )

    deck = read_optimization_input(path)

    assert deck.backend == "junchs-gdv"
    assert deck.model == "L2-MP2"
    assert deck.composite_parallel_workers == 4


def test_fast_input_deck_activates_the_frozen_empirical_cv_field(tmp_path: Path) -> None:
    path = tmp_path / "fast-molpro.inp"
    path.write_text(
        "%Backend=fast-molpro\n%Processors=4\n%MemoryGB=8\n"
        "%FDWorkers=3\n%CompositeWorkers=1\n# MATRIX Opt=SONIC\n\n"
        "water\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\n",
        encoding="utf-8",
    )

    deck = read_optimization_input(path)

    assert deck.backend == "fast-molpro"
    assert deck.model == "FL2"
    assert deck.include_cv_exponential_field is True
    assert deck.fd_parallel_workers == 3
