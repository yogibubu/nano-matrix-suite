"""Reuse of resident fate tracking and restart-complete MIFUNE stopping."""
from dataclasses import replace
import pickle
import numpy as np
import pytest
from matrix_kinetics.vrc_dynamics import update_persistent_fate, canonical_recrossing
from matrix_kinetics.vrc_tst import CanonicalVRC, RigidFragment, PivotFacet
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_mifune.rigid import RigidBodyState, RigidBodyVelocityVerlet
from matrix_mifune.runner import run_dynamics
from matrix_kinetics.vrc_basins import CaptureBasinCore


class Free:
    def energy_gradient(self, xyz):
        return AnalyticEvaluation(0., np.zeros_like(xyz))


def test_fate_persistence_survives_restart_and_first_outcome_is_retained():
    h = update_persistent_fate(None, 'complex_visit', 'complex_core', 2)
    h = pickle.loads(pickle.dumps(h))
    h = update_persistent_fate(h, None, 'complex_core', 2)
    h = update_persistent_fate(h, 'later_visit', 'escaped', 2)
    assert h['terminal'] == 'complex_core'
    assert h['visited'] == {'complex_visit'}


def test_stopping_preserves_terminal_frame_and_can_resume_exactly():
    initial = RigidBodyState.from_body_geometries((np.zeros((1,3)),), (np.ones(1),))
    initial = replace(initial, linear_velocities_bohr_per_atomic_time=np.array([[.1,0.,0.]]))
    integrator = RigidBodyVelocityVerlet(.2)
    full = run_dynamics(initial, integrator, Free(), steps=10)
    first = run_dynamics(initial, integrator, Free(), steps=10,
        stop_condition=lambda state, record: state.step==3)
    assert len(first.diagnostics)==3 and len(first.sampled_coordinates_bohr)==3
    assert first.metadata['termination_reason']=='stop_condition'
    resumed = run_dynamics(pickle.loads(pickle.dumps(first.final_state)), integrator, Free(), steps=7)
    np.testing.assert_array_equal(resumed.final_state.atomic_coordinates_bohr(), full.final_state.atomic_coordinates_bohr())


def test_launch_callback_exposes_actual_paired_states_without_changing_estimate():
    a = RigidFragment(np.zeros((1,3)), np.array([1.]))
    b = RigidFragment(np.zeros((1,3)), np.array([2.]))
    engine = CanonicalVRC(a,b,lambda x:np.zeros(len(x)), potential_id='free',rotationally_invariant=True)
    facets = [PivotFacet((0,0,0),(0,0,0),4.)]
    captured = {}
    result = canonical_recrossing(engine,facets,298.,Free(),pairs=8,power=4,steps=4,
        launch_callback=lambda i,sign,state:captured.__setitem__((i,sign),state))
    ordinary = canonical_recrossing(engine,facets,298.,Free(),pairs=8,power=4,steps=4)
    assert result == ordinary and len(captured)==16
    for i in range(8):
        plus,minus=captured[i,1],captured[i,-1]
        np.testing.assert_array_equal(plus.atomic_coordinates_bohr(),minus.atomic_coordinates_bohr())
        np.testing.assert_array_equal(plus.linear_velocities_bohr_per_atomic_time,-minus.linear_velocities_bohr_per_atomic_time)


def test_complex_core_requires_geometry_and_binding_and_is_rotation_invariant():
    from scipy.spatial.transform import Rotation
    reference = np.array([[0.,0.,0.],[1.,0.,0.],[2.,1.,0.]])
    core = CaptureBasinCore(reference[None],[-.01],([0,1],[2]))
    options = dict(width_angstrom=.2,binding_fraction=.5,escape_angstrom=8.)
    observation = core.observation(reference,-.007)
    assert core.classify(observation,**options)[1]=='complex_core'
    transformed = reference@Rotation.from_rotvec([.2,-.4,.7]).as_matrix().T+[2.,-1.,3.]
    np.testing.assert_allclose(core.observation(transformed,-.007),observation,atol=2e-15)
    assert core.classify(core.observation(reference,-.003),**options)[1] is None
    far=reference.copy();far[2]+=[20.,0.,0.]
    assert core.classify(core.observation(far,0.),**options)[1]=='reactants'


def test_launch_only_matches_the_resident_sampler_without_propagation():
    a = RigidFragment(np.zeros((1,3)), np.array([1.]))
    b = RigidFragment(np.zeros((1,3)), np.array([2.]))
    engine = CanonicalVRC(a,b,lambda x:np.zeros(len(x)), potential_id='free',rotationally_invariant=True)
    facets = [PivotFacet((0,0,0),(0,0,0),4.)]
    reference, sampled = {}, {}
    ordinary = canonical_recrossing(engine,facets,298.,Free(),pairs=8,power=4,steps=4,
        launch_callback=lambda i,s,x:reference.__setitem__((i,s),x))
    class CountForces(Free):
        calls = 0
        def energy_gradient(self,x):
            self.calls += 1
            return super().energy_gradient(x)
    force = CountForces()
    result = canonical_recrossing(engine,facets,298.,force,pairs=8,power=4,steps=4,
        launch_callback=lambda i,s,x:sampled.__setitem__((i,s),x),launch_only=True)
    assert force.calls == 8  # initial evaluation only, no integration steps
    assert not hasattr(result, 'transmission')
    assert result.launch_effective_sample_size == ordinary.launch_effective_sample_size
    assert result.distinct_launch_configurations == ordinary.distinct_launch_configurations
    for key, x in reference.items():
        y = sampled[key]
        np.testing.assert_array_equal(x.atomic_coordinates_bohr(),y.atomic_coordinates_bohr())
        np.testing.assert_array_equal(x.linear_velocities_bohr_per_atomic_time,y.linear_velocities_bohr_per_atomic_time)
        np.testing.assert_array_equal(x.angular_momenta_atomic,y.angular_momenta_atomic)
