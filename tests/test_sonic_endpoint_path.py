from __future__ import annotations

import numpy as np
import pytest

from matrix_link import (
    EndpointPathCoordinateFrame,
    endpoint_path_progress,
    endpoint_path_coordinate_frame,
    endpoint_path_orthogonal_basis,
    fit_sonic_path_energy_maximum,
    orthogonal_endpoint_gradient,
    project_to_endpoint_progress,
    sonic_endpoint_displacement,
)
from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, PeriodicCoordinateEstimate


def test_local_path_energy_maximum_recovers_interior_vertex():
    fractions = np.linspace(0.0, 1.0, 7)
    energies = -20.0 - 0.4 * (fractions - 0.42) ** 2

    maximum = fit_sonic_path_energy_maximum(fractions, energies)

    assert maximum.discrete_index == 3
    assert maximum.bracket_indices == (2, 3, 4)
    assert maximum.fraction == pytest.approx(0.42)
    assert maximum.estimated_energy_hartree == pytest.approx(-20.0)
    assert maximum.curvature_hartree < 0.0


def test_path_energy_interpolation_rejects_unbracketed_endpoint_maximum():
    with pytest.raises(ValueError, match="not bracketed"):
        fit_sonic_path_energy_maximum((0.0, 0.5, 1.0), (0.0, -1.0, -2.0))


def _periodic_definition() -> GICDefinition:
    primitive = GICPrimitive("D1", "torsion", "TORSION", "D", (1, 2, 3, 4))
    gic = FrozenGIC("GIC001", "torsion", "TORSION", "A", "D1", "D(1,2,3,4)")
    estimate = PeriodicCoordinateEstimate(
        coordinate_identifier="GIC001",
        coordinate_name="torsion",
        family="TORSION",
        periodicity=1,
        barrier_kcal_mol=3.0,
        barrier_cm1=1049.265,
        target="TORSION",
    )
    return GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=(primitive,),
        gics=(gic,),
        periodic_coordinate_estimates=(estimate,),
    )


def test_endpoint_displacement_uses_shortest_periodic_branch():
    definition = _periodic_definition()
    start = np.radians((179.0,))
    end = np.radians((-179.0,))

    displacement = sonic_endpoint_displacement(definition, start, end)
    frame = endpoint_path_coordinate_frame(definition, start, end)

    assert np.degrees(displacement[0]) == pytest.approx(2.0)
    assert frame.periodic_coordinate_indices == (0,)
    assert frame.displacement_norm == pytest.approx(np.radians(2.0))
    assert np.asarray(frame.orthogonal_projector) == pytest.approx(np.zeros((1, 1)))


def test_orthogonal_relaxation_keeps_endpoint_progress_fixed():
    frame = EndpointPathCoordinateFrame(
        displacement=(2.0, 0.0),
        reaction_direction=(1.0, 0.0),
        orthogonal_projector=((0.0, 0.0), (0.0, 1.0)),
        displacement_norm=2.0,
        periodic_coordinate_indices=(),
    )

    projected_gradient = orthogonal_endpoint_gradient(frame, (3.0, 4.0))
    corrected = project_to_endpoint_progress(frame, (0.0, 0.0), (0.2, 9.0), 0.5)

    np.testing.assert_allclose(projected_gradient, (0.0, 4.0))
    np.testing.assert_allclose(corrected, (1.0, 9.0))
    assert endpoint_path_progress(frame, (0.0, 0.0), corrected) == pytest.approx(0.5)
    basis = endpoint_path_orthogonal_basis(frame)
    assert basis.shape == (2, 1)
    np.testing.assert_allclose(
        np.asarray(frame.reaction_direction) @ basis,
        0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(basis.T @ basis, np.eye(1), atol=1.0e-12)
