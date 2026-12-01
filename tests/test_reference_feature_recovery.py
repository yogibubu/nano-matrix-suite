"""Regression gates for functionality recovered from the two source branches."""
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_both_source_public_apis_and_relocated_modules_resolve():
    from tools.audit.audit_feature_recovery import audit_feature_recovery
    report = audit_feature_recovery()
    assert report["source_packages"] == 44
    assert report["public_namespaces"] == 45
    assert report["compatibility_modules"] == 37
    assert not report["issues"], report["issues"]


@pytest.mark.parametrize("owner", ["lock", "rovib"])
@pytest.mark.parametrize("legacy,canonical", [
    ("wmsrot-input", "rotor-input"), ("wmsrot-run", "rotor-spectrum"),
])
def test_legacy_rotor_commands_keep_canonical_options(owner, legacy, canonical):
    from matrix_cli.parser import build_parser
    parser = build_parser(repo_root=ROOT)
    tail = ["sample.xyzin"] + (["--out", "spectrum.csv"] if canonical == "rotor-spectrum" else [])
    old = vars(parser.parse_args([owner, legacy, *tail]))
    new = vars(parser.parse_args([owner, canonical, *tail]))
    old.pop("rovib_command"); new.pop("rovib_command")
    assert old == new


def test_legacy_sonic_scan_keeps_esalc_coordinate_destination():
    from matrix_cli.parser import build_parser
    parser = build_parser(repo_root=ROOT)
    args = parser.parse_args([
        "lock", "tunneling", "sonic-scan", "--oracle-xyzin", "sample.xyzin",
        "--sonic-coordinate", "1", "--outdir", "scan",
    ])
    assert args.esalc_coordinate == ["1"]


@pytest.mark.parametrize("mode,params", [
    ("poly", {}), ("rational", {"shift": 1.2}),
    ("rational2", {"shift": 1.2}), ("trig", {}), ("trig_cos", {}),
    ("legendre", {}), ("legendre", {"m": 1}),
    ("legendre_cos", {"m": 1}), ("exp", {"a": .7}), ("morse", {"a": .7}),
])
def test_recovered_fitting_basis_has_consistent_derivatives(mode, params):
    old = import_module("matrix_trinity.survibfit.basis")
    canonical = import_module("matrix_trinity.fitting_kernel.basis")
    assert old.basis_value is canonical.basis_value
    x, h = .31, 1e-6
    numerical = (old.basis_value(mode, x+h, 3, params)-old.basis_value(mode, x-h, 3, params))/(2*h)
    assert old.basis_derivative(mode, x, 3, params) == pytest.approx(numerical, abs=1e-8)


def test_recovered_robust_fit_and_terms():
    from matrix_trinity.survibfit.fit import robust_fit
    from matrix_trinity.survibfit.terms import generate_terms, eval_terms
    terms = generate_terms(2)
    values, derivatives = eval_terms(np.array([.2, -.3]), terms, {})
    assert values.shape == (len(terms),)
    assert derivatives.shape == (2, len(terms))
    design = np.column_stack([np.ones(8), np.arange(8)])
    coefficients = robust_fit(design, design @ np.array([2., -.5]), ridge=0.)
    np.testing.assert_allclose(coefficients, [2., -.5], atol=1e-10)


def test_link_hessian_and_dipole_survive_cache_upgrade(monkeypatch):
    import matrix_gfn2
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session
    calls = []
    state = SimpleNamespace(alpha_occupations=np.ones(1), beta_occupations=np.ones(1))

    class Calculator:
        def __init__(self, *args, **kwargs):
            self._valence = np.ones(2)

        def evaluate(self, xyz, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(energy_hartree=-1., gradient_hartree_per_bohr=np.zeros(6),
                                   iterations=2, charges_electron=np.zeros(2), orbital_state=state)

        def ground_state_hessian(self, orbital_state):
            assert orbital_state is state
            return SimpleNamespace(hessian_hartree_per_bohr2=np.eye(6))

    monkeypatch.setattr(matrix_gfn2, "GFN2Calculator", Calculator)
    monkeypatch.setattr(matrix_gfn2, "qualification_status", lambda: SimpleNamespace(require_production_ready=lambda: None))
    monkeypatch.setattr(matrix_gfn2, "molecular_dipole_mo", lambda state: np.zeros((3, 1, 1)))
    session = MatrixGFN2Session(("H", "H"), population_analysis="never")
    xyz = np.array([[0., 0., 0.], [0., 0., .74]])
    first = session.evaluate(xyz)
    exact = session.evaluate(xyz, compute_hessian=True)
    assert exact.hessian_hartree_per_bohr2 is not None
    np.testing.assert_array_equal(first.dipole_au, exact.dipole_au)
    exact.dipole_au[:] = 99
    exact.hessian_hartree_per_bohr2[:] = 99
    cached = session.evaluate(xyz, compute_hessian=True)
    np.testing.assert_array_equal(cached.hessian_hartree_per_bohr2, np.eye(6))
    np.testing.assert_array_equal(cached.dipole_au, first.dipole_au)
    assert cached.cache_hit and len(calls) == 2


def test_native_pes_request_schema_rejects_invalid_control_budgets():
    import jsonschema
    schema = json.loads((ROOT / "docs/schemas/matrix.trinity.native_pes_variational_request.v1.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    request = dict(schema="matrix.trinity.native_pes_variational_request.v1", required_host="host",
                   memory_gib=128, cases=[dict(grid="grid.npz", maximum_total_quanta=2)]*4,
                   output_directory="out", field_identifier="native", electronic_state="S0",
                   scope="LOCAL_INITIAL_STATE", native_field_certificate="certificate.json")
    jsonschema.validate(request, schema)
    for changes in [{"workers": True}, {"workers": 129}, {"memory_gib": 64},
                    {"scope": "GLOBAL"}, {"cases": []}, {"unexpected": 1}]:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**request, **changes}, schema)


def test_legacy_smith_entrypoint_and_package_resources():
    from importlib.resources import files
    import subprocess
    import sys
    result = subprocess.run([
        sys.executable, "-m", "matrix_smith.survibfit", "--help",
    ], capture_output=True, text=True, check=True)
    assert "auto-report" in result.stdout
    assert "fragments" in result.stdout
    assert (files("matrix_smith.survibfit") / "bdpcs3_pair_scales.json").is_file()


def test_schema_registry_classification_has_valid_source_evidence():
    import subprocess
    import sys
    result = subprocess.run([
        sys.executable, str(ROOT / "tools/audit/check_schema_registry.py"),
    ], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    registry = json.loads((ROOT / "docs/schemas/matrix.schema-registry.v1.json").read_text())
    contracts = registry["classified_contracts"]
    assert report["classified_contracts"] == len(contracts)
    assert report["producer_only_contracts"] == sum(
        row["validation_status"] == "producer-only" for row in contracts
    )
    assert not report["missing"] and not report["errors"]


def test_source_inventory_includes_annotated_and_generated_lazy_exports():
    from tools.audit.inventory_reference_sources import declared_exports
    source = '''
_EXPORTS: dict = {**_exports("owner", "GeneratedType generated_function")}
_LAZY_EXPORT_GROUPS: tuple = (("owner", ("GroupedType", "grouped_function")),)
__all__ = sorted(_EXPORTS)
__all__.append("ExplicitType")
'''
    assert declared_exports(source) == sorted([
        "GeneratedType", "generated_function", "GroupedType", "grouped_function", "ExplicitType",
    ])
    inventory = json.loads((ROOT / "docs/audit/reference/public-api-source-inventory.json").read_text())
    for ref in ("refs/reference-sources/main", "refs/reference-sources/lock"):
        core = next(row for row in inventory if row["ref"] == ref and row["module"] == "matrix_core")
        assert len(core["exports"]) == 377
        assert {"load_runtime_environment", "write_manifest"} <= set(core["exports"])
