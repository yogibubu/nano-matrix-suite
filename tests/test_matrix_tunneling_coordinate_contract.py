import numpy as np
import pytest


def _contract(masses=(1.0, 4.0, 9.0)):
    from matrix_smith import build_tunneling_coordinate_contract

    actions = {
        "E": np.eye(3),
        "C2": np.diag((-1.0, -1.0, 1.0)),
        "sigma_xz": np.diag((1.0, -1.0, 1.0)),
        "sigma_yz": np.diag((-1.0, 1.0, 1.0)),
    }
    return build_tunneling_coordinate_contract(
        np.diag((-4.0, 3.0, 5.0)),
        masses,
        np.linspace(-1.0, 1.0, 5),
        periodic=False,
        oracle_point_group="C2v",
        oracle_symmetry_actions=actions,
    )


def test_smith_selects_mass_scaled_qim_and_oracle_characters():
    from matrix_smith import TunnelingCoordinateContract

    contract = _contract()

    assert contract.coordinate_kind == "rectilinear_qim"
    assert contract.kinetic_model == "constant_mass_rectilinear"
    assert contract.vam_treatment == "omitted"
    assert dict(contract.symmetry_characters) == {
        "C2": -1, "E": 1, "sigma_xz": 1, "sigma_yz": -1,
    }
    direction = np.asarray(contract.cartesian_direction)
    masses = np.asarray(contract.cartesian_masses)
    assert np.dot(direction * masses, direction) == pytest.approx(1.0)
    assert TunnelingCoordinateContract.from_dict(contract.to_dict()) == contract


def test_qim_is_rederived_for_an_isotopologue():
    light = _contract((1.0, 4.0, 9.0))
    heavy = _contract((2.0, 4.0, 9.0))

    assert heavy.imaginary_curvature == pytest.approx(light.imaginary_curvature / 2.0)
    assert abs(heavy.cartesian_direction[0]) == pytest.approx(
        abs(light.cartesian_direction[0]) / np.sqrt(2.0)
    )


def test_qim_selection_fails_closed_for_periodic_or_index_two_models():
    from matrix_smith import build_tunneling_coordinate_contract

    with pytest.raises(ValueError, match="Fourier-rotor"):
        build_tunneling_coordinate_contract(
            np.diag((-1.0, 2.0, 3.0)), (1.0, 1.0, 1.0), (-1.0, 0.0, 1.0),
            periodic=True,
        )
    with pytest.raises(ValueError, match="index-one"):
        build_tunneling_coordinate_contract(
            np.diag((-2.0, -1.0, 3.0)), (1.0, 1.0, 1.0), (-1.0, 0.0, 1.0),
            periodic=False,
        )


def test_lock_consumes_smith_qim_without_induced_metric_or_vam():
    from matrix_rovib import rectilinear_tunneling_surface

    contract = _contract()
    grid = len(contract.points)
    rotational = np.broadcast_to(np.diag((3000.0, 5000.0, 9000.0)), (grid, 3, 3))
    surface = rectilinear_tunneling_surface(
        (contract,),
        potential_MHz=np.asarray((20.0, 5.0, 0.0, 5.0, 20.0)),
        kinetic_coefficients_MHz=(100.0,),
        R_MHz=rotational,
    )

    assert surface.labels == ("Qim",)
    assert surface.metadata["coordinate_kinds"] == ["rectilinear_qim"]
    assert surface.metadata["kinetic_model"] == "constant_mass_rectilinear"
    np.testing.assert_allclose(surface.F_MHz[..., 0, 0], 100.0)
    np.testing.assert_array_equal(surface.rho, 0.0)
    np.testing.assert_array_equal(surface.geometric_potential_MHz, 0.0)


def test_link_smith_lock_qim_pipeline_checkpoints_dipoles_and_uncertainty(tmp_path):
    from dataclasses import dataclass

    from matrix_link import build_qim_contract_from_transition_state, optimize_constrained_qim
    from matrix_rovib import (
        qim_surface_parameter_distribution,
        rectilinear_tunneling_surface_from_qim_result,
    )

    reference = np.asarray(
        [[-0.8, 0.0, 0.0], [0.7, 0.2, 0.0], [0.1, -0.3, 0.9]], dtype=float
    )
    masses = (12.0, 1.0, 16.0)
    hessian = np.diag((-1.0, *([2.0] * 8)))
    contract = build_qim_contract_from_transition_state(
        hessian, masses, (-0.2, 0.0, 0.2),
    )

    @dataclass
    class Evaluation:
        energy_hartree: float
        gradient_hartree_per_bohr: np.ndarray
        dipole_au: np.ndarray
        energy_standard_error_hartree: float = 1.0e-8
        dipole_covariance_au2: np.ndarray = None

        def __post_init__(self):
            if self.dipole_covariance_au2 is None:
                self.dipole_covariance_au2 = np.eye(3) * 1.0e-6

    class Session:
        def evaluate(self, coordinates):
            displacement = np.asarray(coordinates) - reference
            return Evaluation(
                0.5 * float(np.sum(displacement**2)),
                displacement.reshape(-1),
                np.sum(coordinates, axis=0),
            )

    checkpoint = tmp_path / "qim-checkpoint.json"
    result = optimize_constrained_qim(
        Session(), reference, contract, checkpoint_path=checkpoint, sample_dipole=True,
    )
    assert result.all_converged
    assert checkpoint.exists()
    assert result.orthogonal_basis.shape == (2, 9)
    surface = rectilinear_tunneling_surface_from_qim_result(result)
    np.testing.assert_allclose(surface.F_MHz[:, 0, 0], contract.kinetic_coefficient_MHz)
    assert surface.dipole_au.shape == (3, 3)
    distribution = qim_surface_parameter_distribution(result)
    assert len(distribution["parameters"]) == 12
    assert distribution["covariance"].shape == (12, 12)


def test_correlated_surface_uncertainty_is_reproducible():
    from matrix_rovib import propagate_surface_model_uncertainty

    first = propagate_surface_model_uncertainty(
        (1.0, 2.0), np.asarray([[0.04, 0.01], [0.01, 0.09]]),
        lambda parameters: (parameters[0] + parameters[1], parameters[1] - parameters[0]),
        observable_labels=("sum", "difference"), sample_count=50, seed=41,
    )
    second = propagate_surface_model_uncertainty(
        (1.0, 2.0), np.asarray([[0.04, 0.01], [0.01, 0.09]]),
        lambda parameters: (parameters[0] + parameters[1], parameters[1] - parameters[0]),
        observable_labels=("sum", "difference"), sample_count=50, seed=41,
    )
    assert first == second
