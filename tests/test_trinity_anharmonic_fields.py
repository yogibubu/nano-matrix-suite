from __future__ import annotations

import numpy as np


def test_trinity_builds_same_owned_field_from_direct_or_architect_source(monkeypatch, tmp_path):
    import matrix_vpt2_vci
    from matrix_trinity import (
        build_normal_mode_anharmonic_field,
        build_normal_mode_anharmonic_field_from_architect,
    )

    calls = []

    def direct(**kwargs):
        calls.append(("direct", kwargs["source"]))
        return "direct-field"

    def architect(xyzin, force_field, *, config):
        calls.append(("architect", str(xyzin), str(force_field), config))
        return "architect-field"

    monkeypatch.setattr(matrix_vpt2_vci, "fit_normal_mode_qff", direct)
    monkeypatch.setattr(matrix_vpt2_vci, "fit_normal_mode_qff_from_zaff", architect)
    direct_field = build_normal_mode_anharmonic_field(
        reference_coordinates_angstrom=np.zeros((1, 3)),
        frequencies_cm=np.ones(1),
        eigenvalues=np.ones(1),
        mass_weighted_modes=np.ones((1, 1, 3)),
        masses_amu=np.ones(1),
        evaluator=lambda geometry: (0.0, np.zeros(geometry.size)),
    )
    architect_field = build_normal_mode_anharmonic_field_from_architect(
        tmp_path / "molecule.xyzin", tmp_path / "field.zaff.json"
    )

    assert direct_field == "direct-field"
    assert architect_field == "architect-field"
    assert calls[0] == ("direct", "TRINITY_DIRECT_ENERGY_GRADIENT")
    assert calls[1][0] == "architect"


def test_trinity_bridge_passes_gfn2_harmonic_modes_and_energy_gradient_evaluator(monkeypatch):
    import matrix_vpt2_vci
    from matrix_gfn2 import GFN2Calculator, HarmonicResult
    from matrix_trinity import build_normal_mode_qff_from_calculator

    captured = {}

    def fit(**kwargs):
        captured.update(kwargs)
        energy, gradient = kwargs["evaluator"](kwargs["reference_coordinates_angstrom"])
        assert np.isfinite(energy)
        assert gradient.shape == (2, 3)
        return "qff"

    monkeypatch.setattr(matrix_vpt2_vci, "fit_normal_mode_qff", fit)
    calculator = GFN2Calculator(("H", "H"))
    harmonic = HarmonicResult(
        np.eye(6), np.asarray((1200.0,)), np.asarray(((0.0, 0.0, 0.0, 0.0, 0.0, 1.0),)), 5
    )
    result = build_normal_mode_qff_from_calculator(
        calculator,
        np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))),
        harmonic,
        np.asarray((1.008, 1.008)),
    )
    assert result == "qff"
    assert captured["mass_weighted_modes"].shape == (1, 2, 3)
    assert captured["eigenvalues"].shape == (1,)


def test_cli_exposes_sentinel_and_link_optimizer_aliases():
    from matrix_core.cli import build_parser

    parser = build_parser()
    sentinel = parser.parse_args(
        ["sentinel", "run", "request.json", "response.json", "--config", "strategy.json"]
    )
    optimizer = parser.parse_args(
        [
            "link",
            "optimize",
            "molecule.xyzin",
            "--run-dir",
            "link-run",
            "--stationary-point",
            "transition-state",
        ]
    )

    assert sentinel.sentinel_command == "run"
    assert optimizer.link_command == "optimize"
    assert optimizer.stationary_point == "transition-state"
