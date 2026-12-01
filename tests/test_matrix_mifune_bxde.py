from __future__ import annotations
import numpy as np
from matrix_mifune import BXDEBox, BXDEController
from matrix_mifune.cartesian import CartesianState, DynamicsDiagnostics

def _state() -> CartesianState:
    return CartesianState(np.zeros((2, 3)), np.ones((2, 3)), np.ones(2), np.ones(2, dtype=bool))

def _diagnostics(energy: float) -> DynamicsDiagnostics:
    return DynamicsDiagnostics(step=1, time_atomic=0.0, potential_energy_hartree=energy, kinetic_energy_hartree=0.1, total_energy_hartree=energy + 0.1, instantaneous_temperature_kelvin=300.0, maximum_constraint_error_bohr=0.0, degrees_of_freedom=3, translational_kinetic_energy_hartree=0.0, rotational_kinetic_energy_hartree=0.0)

def test_bxde_reflects_and_promotes_upper_box():
    c = BXDEController(BXDEBox(-1.0, 0.0), width_hartree=0.5)
    reflected = c.inspect(_state(), _diagnostics(0.1))
    assert np.all(reflected.velocities_bohr_per_atomic_time == -1.0)
    assert c.box_index == 1 and c.upper_reflections == 1

def test_bxde_reflects_lower_boundary_without_promotion():
    c = BXDEController(BXDEBox(-1.0, 0.0), width_hartree=0.5)
    reflected = c.inspect(_state(), _diagnostics(-1.0))
    assert np.all(reflected.velocities_bohr_per_atomic_time == -1.0)
    assert c.box_index == 0 and c.lower_reflections == 1

def test_bxde_checkpoint_state_is_explicit():
    payload = BXDEController(BXDEBox(-1.0, 0.0), width_hartree=0.5).state_dict()
    assert payload["schema"] == "matrix.mifune.bxde_state.v1"
