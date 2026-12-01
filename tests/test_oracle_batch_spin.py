"""Lightweight batch, report and cache checks for the native spin workflow."""

from dataclasses import replace
import json

import numpy as np
import pytest


def test_batch_profile_precedence_report_and_resume(tmp_path):
    from matrix_oracle.api import ORACLE_BATCH_SCHEMA
    from matrix_oracle.batch import pending_requests
    from matrix_oracle.cli import _batch_requests, main

    source = tmp_path / "molecule.xyz"
    source.write_text("2\nH2\nH 0 0 0\nH .74 0 0\n")
    config = tmp_path / "oracle.toml"
    config.write_text('[population]\nmethod = "matrix-spgfn2"\nspin_profile = "fe-pbe0-tzvp"\n')
    manifest = tmp_path / "batch.json"
    record = dict(source=source.name, output="result.xyzin", config=config.name,
                  report="report.json", human_report="report.txt",
                  population_temperature=0, cartesian_symmetrization="retain")
    payload = dict(schema=ORACLE_BATCH_SCHEMA, requests=[record])
    manifest.write_text(json.dumps(payload))
    job, = _batch_requests(manifest)
    assert main(["batch", str(manifest), "--workers", "1"]) == 0
    report = json.loads((tmp_path / "report.json").read_text())["electronic_population"]
    assert report["spin_profile"] == "MATRIX-Fe-spin-PBE0-TZVP-20261126"
    assert report["temperature_kelvin"] == 0
    assert report["scf_convergence"]["density_fixed_point_residual_electron"] < 1e-8
    assert "Density fixed-point residual" in (tmp_path / "report.txt").read_text()
    assert not pending_requests([job])
    assert pending_requests([replace(job, population_temperature=300)])
    config.write_text(config.read_text() + "temperature_kelvin = 100\n")
    assert pending_requests([job])
    record["population_spin_profile"] = "fe-pbe0-tzvp"
    manifest.write_text(json.dumps(payload))
    assert _batch_requests(manifest)[0].population_spin_profile == "fe-pbe0-tzvp"
    record["population_spin_profil"] = "misspelled"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="population_spin_profil"):
        _batch_requests(manifest)


def test_profile_alias_and_json_share_cache_but_changed_backend_does_not(tmp_path, monkeypatch):
    from matrix_gfn2.spin_profile import resolve_spin_profile
    from matrix_oracle import electronic_population as ep
    from matrix_qm.xtb_population import XTBPopulationObservables

    profile = resolve_spin_profile("fe-pbe0-tzvp")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile.to_dict()))
    calls = []

    def calculate(self, atoms, xyz, *, charge, multiplicity, request):
        calls.append(request)
        observables = XTBPopulationObservables(
            np.zeros(2), {(0, 1): 1.0}, np.zeros(2), 2, charge, multiplicity,
            method=self.name, spin_model=request["spin_model"],
            spin_parameter_sha256=profile.fingerprint,
        )
        return observables, -1.0, True

    monkeypatch.setattr(ep.MatrixGFN2OraclePopulationBackend, "calculate", calculate)
    monkeypatch.setattr(ep, "_native_executor_identity", lambda: {"source_sha256": "v1"})
    def run(selector):
        workflow = ep.create_population_workflow(
            method="matrix-spgfn2", cache_directory=tmp_path / "cache",
            calculator_options={"spin_profile": selector},
        )
        return workflow.calculate("H2", ("H", "H"), np.array([[0., 0., 0.], [.74, 0., 0.]]))

    first = run("fe-pbe0-tzvp")
    assert first.cache_key == run(path).cache_key and len(calls) == 1
    monkeypatch.setattr(ep, "_native_executor_identity", lambda: {"source_sha256": "v2"})
    assert first.cache_key != run(path).cache_key and len(calls) == 2


def test_saved_orbital_recovery_report_labels_density_step(tmp_path):
    from matrix_oracle.api import _native_population_report
    from matrix_qm.xtb_population import XTBPopulationObservables, write_xtb_population_section

    path = tmp_path / "stored.xyzin"
    path.write_text("2\nH2\nH 0 0 0\nH .74 0 0\n")
    quality = {
        "schema": "matrix.spin.quality.v1",
        "density_residual": 2e-5, "temperature_kelvin": 0,
        "stability": {"status": "not_checked"},
        "scf_recovery": {"attempts": [{
            "strategy": "orbital-minimization", "converged": True,
            "diagnostics": {"physical_orbital_gradient_hartree": 3e-7},
        }]},
    }
    population = XTBPopulationObservables(
        np.zeros(2), {(0, 1): 1.0}, np.zeros(2), 2, 0, 1,
        density_solver="unrestricted-orbital-minimization",
        method="MATRIX-spGFN2", spin_model="Mulliken/unrestricted-collinear",
        spin_parameter_sha256="a" * 64, electronic_quality=quality,
    )
    write_xtb_population_section(path, population, source="test")
    report = _native_population_report(path)
    assert report["stability"]["status"] == "not_checked"
    assert report["scf_convergence"]["density_step_electron"] == 2e-5
    assert report["scf_convergence"]["orbital_gradient_maximum_hartree"] == 3e-7
    assert "density_fixed_point_residual_electron" not in report["scf_convergence"]
