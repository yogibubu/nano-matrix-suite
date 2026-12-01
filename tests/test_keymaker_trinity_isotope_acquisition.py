from __future__ import annotations

import pytest

from matrix_gui.isotope_acquisition import choose_isotope_acquisition_method


def test_keymaker_chooses_isotope_route_by_coverage_and_measured_cost():
    kwargs = {
        "isotope_count": 10,
        "mode_count": 24,
        "gradient_seconds": 0.004,
        "hessian_seconds": 0.5,
    }
    assert choose_isotope_acquisition_method(**kwargs) == "isotope_energy_gradient"
    assert choose_isotope_acquisition_method(**kwargs, require_full_cubic=True) == "parent_analytic_hessian"
    assert choose_isotope_acquisition_method(
        isotope_count=200, mode_count=24,
        gradient_seconds=0.004, hessian_seconds=0.5,
    ) == "parent_analytic_hessian"
    with pytest.raises(ValueError, match="positive"):
        choose_isotope_acquisition_method(
            isotope_count=0, mode_count=24,
            gradient_seconds=0.004, hessian_seconds=0.5,
        )


def test_keymaker_requires_explicit_inputs_for_isotope_acquisition(capsys):
    from matrix_gui.keymaker_cli import run

    assert run(["--trinity-isotope-acquire"]) == 2
    assert "missing TRINITY inputs" in capsys.readouterr().out


def test_keymaker_rejects_ambiguous_trinity_and_canonical_operations(capsys):
    from matrix_gui.keymaker_cli import run

    assert run(["--trinity-isotope-acquire", "--canonical-status"]) == 2
    assert "select one TRINITY acquisition or canonical" in capsys.readouterr().out
