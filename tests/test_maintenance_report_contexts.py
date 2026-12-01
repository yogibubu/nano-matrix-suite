"""Historical report helpers require explicit context and retain failure gates."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_report(directory, filename):
    path = ROOT / "docs/reports" / directory / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coulomb_comparison_restores_backend_and_alternates_timing(tmp_path):
    module = load_report("sparks_streamed_coulomb_sparse_reuse_20261107",
                         "benchmark_streamed_coulomb.py")
    backend = object()
    order = []

    class Operator:
        density = np.eye(2)
        _direct_contraction = backend

        def __call__(self, points):
            assert self._direct_contraction is None
            order.append("old")
            return np.ones(len(points))

    operator = Operator()
    molecule = SimpleNamespace(nao_nr=lambda: 2)

    def factory(mol):
        assert mol is molecule

        def contraction(points, density):
            assert density is operator.density
            order.append("new")
            return np.ones(len(points))
        return contraction

    clock = iter(range(12))
    output = tmp_path / "comparison.json"
    report = module.benchmark_streamed_coulomb(
        molecule, operator, np.zeros((3, 3)), output=output, repetitions=3,
        contraction_factory=factory, clock=lambda: next(clock), host="synthetic-host",
    )
    assert order == ["old", "new", "new", "old", "old", "new", "new", "old"]
    assert report["speedup"] == 1.
    assert report["max_absolute_error"] == 0.
    assert json.loads(output.read_text())["host"] == "synthetic-host"
    assert operator._direct_contraction is backend


def test_coulomb_mismatch_restores_backend_without_writing_report(tmp_path):
    module = load_report("sparks_streamed_coulomb_sparse_reuse_20261107",
                         "benchmark_streamed_coulomb.py")

    class Operator:
        density = np.eye(1)
        _direct_contraction = "original"

        def __call__(self, points):
            return np.ones(len(points))

    operator = Operator()
    output = tmp_path / "failed.json"
    with pytest.raises(AssertionError):
        module.benchmark_streamed_coulomb(
            SimpleNamespace(nao_nr=lambda: 1), operator, np.zeros((2, 3)),
            output=output, contraction_factory=lambda _: lambda p, _d: np.zeros(len(p)),
        )
    assert operator._direct_contraction == "original"
    assert not output.exists()


def write_json(base, relative, payload):
    path = base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


@pytest.mark.parametrize("failure", [None, "field", "canonical", "identity", "surface", "tail", "error"])
def test_saved_bane_flux_preserves_each_qualification_gate(tmp_path, monkeypatch, failure):
    module = load_report("vrc_mcpdft_qualification_20261108", "bane_collect_qualified_flux.py")
    selected = [[0, 1, 2], [2, 1, 0]]
    write_json(tmp_path, "resolved_qualified_14_refined/result.json", {
        "provenance": {"selected_surface_indices": selected},
        "candidate_distances_angstrom": [3., 4.], "potential_id": "field",
        "surface_support_pass": failure != "surface",
    })
    crp = np.ones((2, 3))
    np.savez(tmp_path / "resolved_qualified_14_refined/resolved.npz",
             energy_cm=[0., 6000., 12000.], j=[0, 1], crp=crp,
             standard_error=0 * crp, replicate_crp=np.ones((4, 2, 3)))
    for power in (10, 12):
        write_json(tmp_path, f"resolved_qualified_{power}_balanced/result.json",
                   {"rates_cm3_molecule_s": [4., 4.]})
    write_json(tmp_path, "capture_J_tail_bound.json", {
        "tail": {"mean": [0., 0.], "standard_error": [0., 0.]},
        "largest_J_shell_value": 1. if failure == "tail" else 0.,
    })
    write_json(tmp_path, "canonical_refined/result.json", {
        "converged": failure != "canonical", "potential_id": "field",
        "rates_cm3_molecule_s": [4., 4.], "boundary_optima": [],
    })
    write_json(tmp_path, "qualified_implementation_bound/qualification.json",
               {"physical_field_qualified": failure != "field"})
    temperatures = [200., 300.]
    binding = SimpleNamespace(fragments=("fragment-A", "fragment-B"))

    def statistics(flux, fragment_a, fragment_b, temps):
        assert (fragment_a, fragment_b) == binding.fragments
        assert temps is temperatures
        assert flux.provenance["selected_surface_indices"] == selected
        return {"mean": np.array([4., 4.]),
                "standard_error": np.full(2, .1 if failure == "error" else 0.)}

    monkeypatch.setattr(module, "thermal_resolved_statistics", statistics)
    interaction = SimpleNamespace(potential_id="stale" if failure == "identity" else "field",
                                  implementation_id="frozen-implementation")
    arguments = dict(base=tmp_path, binding=binding, temperatures=temperatures,
                     interaction=interaction)
    if failure:
        with pytest.raises(SystemExit) as error:
            module.collect_qualified_flux(**arguments)
        assert error.value.code == 2
    else:
        report = module.collect_qualified_flux(**arguments)
        assert report["qualified"] and all(report["checks"].values())
        assert report["new_electronic_jobs"] == 0
    saved = json.loads((tmp_path / "qualified_flux_summary.json").read_text())
    assert saved["qualified"] is (failure is None)


def test_bane_tail_uses_the_exact_frozen_context(tmp_path, monkeypatch):
    module = load_report("vrc_mcpdft_qualification_20261108", "bane_flux_tail.py")
    engine, surface = object(), object()
    temperatures = [200., 300.]
    binding = SimpleNamespace(fragments=("A", "B"))
    calls = []

    def flux(owner, facets, energies, angular, **kwargs):
        assert owner is engine and facets is surface
        np.testing.assert_array_equal(angular, np.arange(301, 1001))
        np.testing.assert_array_equal(energies, np.arange(0., 12000.1, 20.))
        calls.append(kwargs)
        return SimpleNamespace(crp=np.zeros((700, 601)))

    monkeypatch.setattr(module, "resolved_surface_flux", flux)
    monkeypatch.setattr(module, "thermal_resolved_statistics",
                        lambda *_: {"mean": np.array([1., 2.])})
    report = module.bound_flux_tail(
        base=tmp_path, engine=engine, surface=surface, binding=binding,
        temperatures=temperatures, interaction=SimpleNamespace(potential_id="frozen"),
    )
    assert calls[0]["seed"] == 393617 and calls[0]["shell_order"] == 3
    assert calls[0]["angular_sampling"] == "balanced-inertia"
    assert report["largest_J_shell_value"] == 0.
    assert report["potential_id"] == "frozen"
