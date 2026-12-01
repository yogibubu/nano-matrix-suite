import numpy as np
import pytest
from matrix_rovib.structure_spectrum import cartesian_lam_surface, fit_structure_pes_spectra
from matrix_rovib import solve_lam_rotation


def chart(scale=0.0, pes=1.0, masses=None):
    q = np.arange(9) * 2 * np.pi / 9
    x = np.broadcast_to(
        np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.1, 0.2], [0.5, 0.5, 1.0]]), (9, 4, 3)
    ).copy()
    x[:, 3, 0] += 0.25 * np.cos(q)
    x[:, 3, 2] += 0.25 * np.sin(q)
    t = np.zeros((9, 4, 3, 1))
    t[:, 3, 0, 0] = -0.25 * np.sin(q)
    t[:, 3, 2, 0] = 0.25 * np.cos(q)
    return cartesian_lam_surface(
        (q,),
        (1 + scale) * x,
        (1 + scale) * t,
        [12.0, 16.0, 14.0, 1.0] if masses is None else masses,
        pes * 30000 * (1 - np.cos(q)),
        periodic=(True,),
    )


def test_cartesian_metric_covariance_and_isotope_reconstruction():
    base = chart()
    scaled = chart(0.1)
    np.testing.assert_allclose(scaled.F_MHz, base.F_MHz / 1.1**2, rtol=1.0e-12)
    np.testing.assert_allclose(scaled.R_MHz, base.R_MHz / 1.1**2, rtol=1.0e-12)
    np.testing.assert_allclose(scaled.rho, base.rho, atol=1.0e-12)
    np.testing.assert_allclose(
        scaled.geometric_potential_MHz, base.geometric_potential_MHz / 1.1**2, atol=1.0e-7
    )
    isotope = chart(masses=[12.0, 16.0, 14.0, 2.0])
    assert not np.allclose(isotope.F_MHz, base.F_MHz)
    # A redundant tangent cannot be repaired by a fitted metric regularizer.
    with pytest.raises(ValueError, match="rank deficient"):
        cartesian_lam_surface(
            (np.arange(3.0),),
            np.ones((3, 4, 3)),
            np.zeros((3, 4, 3, 1)),
            [1.0] * 4,
            np.zeros(3),
            periodic=(False,),
        )


def test_joint_structure_pes_fit_recovers_cartesian_truth_and_excludes_validation():
    true = chart(0.004, 1.02)
    solved = solve_lam_rotation(true, j_values=(0, 1), lam_state_count=9)
    obs = [
        dict(
            lower=dict(J=0, reference_index=0),
            upper=dict(J=1, reference_index=k),
            frequency_MHz=float(
                solved.blocks[1].energies_MHz[k] - solved.blocks[0].energies_MHz[0]
            ),
            uncertainty_MHz=0.1,
        )
        for k in (0, 1, 2, 3, 4, 7, 13)
    ]
    obs[-1]["role"] = "validation"
    obs[-1]["frequency_MHz"] += 123.0
    local = dict(
        schema="matrix.lock.lam_spectral_fit.v1",
        lam_states=9,
        variables=[],
        observations=obs,
    )
    request = dict(
        schema="matrix.lock.structure_pes_fit.v1",
        datasets=[dict(system="native", request=local)],
        variables=[
            dict(name="length", kind="structure", initial=0.0, scale=0.01, lower=-0.05, upper=0.05),
            dict(name="barrier", kind="pes", initial=1.0, scale=0.1, lower=0.5, upper=1.5),
        ],
        predicates=[dict(coefficients=dict(length=1.0), value=0.004, uncertainty=0.1)],
        options=dict(max_nfev=30),
    )
    result = fit_structure_pes_spectra(
        lambda p: dict(native=chart(p["length"], p["barrier"])), request
    )
    assert result["success"], result
    np.testing.assert_allclose(
        [v["value"] for v in result["variables"]], [0.004, 1.02], atol=2.0e-7
    )
    assert result["comparisons"][-1]["calculated_minus_observed_MHz"] == pytest.approx(
        -123.0, abs=0.001
    )
    assert result["derivative_qualification"]["qualified"]


def test_smith_chart_is_connected_without_numerical_cartesian_tangents(tmp_path):
    from pathlib import Path
    from matrix_smith import (
        build_eckart_constrained_gic_chart,
        write_sonic_build_sections_from_cartesian,
    )
    from matrix_rovib.structure_spectrum import smith_lam_surface

    source = Path(__file__).resolve().parents[1] / "data/lcb26/geometries/PCS2/acetic_acid.xyz"
    definition = write_sonic_build_sections_from_cartesian(
        source, tmp_path / "chart.xyzin", source_kind="xyz", symmetrize=True
    )
    chart = build_eckart_constrained_gic_chart(
        definition,
        np.asarray(definition.reference_coordinates_angstrom),
        np.array([12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 1.0]),
    )
    q = np.linspace(-0.01, 0.01, 5)
    shifts = np.zeros((5, definition.rank))
    shifts[:, -1] = q
    tangents = np.zeros((5, definition.rank, 1))
    tangents[:, -1, 0] = 1.0
    surface = smith_lam_surface(chart, (q,), shifts, tangents, 100 * q * q, periodic=(False,))
    assert np.all(surface.F_MHz > 0)
    assert np.all(np.linalg.eigvalsh(surface.R_MHz) > 0)
    assert np.all(np.isfinite(surface.geometric_potential_MHz))
