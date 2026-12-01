"""Mechanical invariants for constrained MIFUNE r-RESPA propagation."""
import itertools

import numpy as np

from matrix_mifune import AnalyticEvaluation, CartesianState, DistanceConstraint
from matrix_mifune import MultipleTimeStepSchedule, ReversibleRESPA, VelocityVerlet
from matrix_mifune.cartesian import AMU_TO_ELECTRON_MASS
from matrix_zaff import glob_solvent_model


class _ZeroForce:
    def energy_gradient(self, coordinates):
        return AnalyticEvaluation(0., np.zeros_like(coordinates))


def _free_dmso(dt_fs):
    model = glob_solvent_model("DMSO")
    masses = model.masses_dalton * AMU_TO_ELECTRON_MASS
    coordinates = model.reference_coordinates_angstrom / .529177210903
    coordinates -= np.average(coordinates, axis=0, weights=masses)
    velocities = np.cross(np.tile([0., 0., 1e-4], (4, 1)), coordinates)
    constraints = tuple(DistanceConstraint(i,j,float(np.linalg.norm(coordinates[i]-coordinates[j])))
                        for i,j in itertools.combinations(range(4),2))
    state = CartesianState(coordinates,velocities,masses,np.ones(4,dtype=bool))
    integrator = ReversibleRESPA(MultipleTimeStepSchedule(("zero",),(dt_fs,)),
                                {"zero":_ZeroForce()}, constraints)
    return state,integrator


def test_free_rigid_dmso_conserves_kinetic_energy_at_one_femtosecond():
    state, integrator = _free_dmso(1.)
    initial = .5*np.sum(state.masses_electron[:,None]*state.velocities_bohr_per_atomic_time**2)
    for _ in range(1000):
        state, diagnostics = integrator.step(state)
    final = .5*np.sum(state.masses_electron[:,None]*state.velocities_bohr_per_atomic_time**2)
    assert abs(final/initial-1) < 1e-8
    assert diagnostics.maximum_constraint_error_bohr <= 1e-10


def test_free_rigid_dmso_is_time_reversible():
    initial, integrator = _free_dmso(1.)
    forward = initial
    for _ in range(10):
        forward, _ = integrator.step(forward)
    backward = CartesianState(forward.coordinates_bohr,-forward.velocities_bohr_per_atomic_time,
                              forward.masses_electron,forward.mobile_atoms)
    for _ in range(10):
        backward, _ = integrator.step(backward)
    np.testing.assert_allclose(backward.coordinates_bohr,initial.coordinates_bohr,atol=1e-9,rtol=0)
    np.testing.assert_allclose(backward.velocities_bohr_per_atomic_time,
                               -initial.velocities_bohr_per_atomic_time,atol=1e-11,rtol=0)


def test_constrained_velocity_verlet_uses_the_same_rattle_drift():
    state, respa = _free_dmso(1.)
    verlet = VelocityVerlet.from_femtoseconds(1., constraints=respa.constraints)
    first_respa, _ = respa.step(state)
    first_verlet, _ = verlet.step(state, _ZeroForce())
    np.testing.assert_allclose(first_verlet.coordinates_bohr, first_respa.coordinates_bohr, atol=1e-12,rtol=0)
    np.testing.assert_allclose(first_verlet.velocities_bohr_per_atomic_time,
                               first_respa.velocities_bohr_per_atomic_time,atol=1e-12,rtol=0)
