import numpy as np
from scipy.spatial.transform import Rotation
from matrix_mifune.rigid import RigidBodyState,RigidBodyVelocityVerlet
from matrix_mifune.cartesian import AnalyticEvaluation,AMU_TO_ELECTRON_MASS


def test_linear_fragment_rank_and_free_rotation_are_orientation_independent():
    mass=np.array([16.,1.])*AMU_TO_ELECTRON_MASS
    reference=np.array([[0.,0.,0.],[0.,0.,1.8]])
    class Zero:
        def energy_gradient(self,x):return AnalyticEvaluation(0.,np.zeros_like(x))
    for rotation in Rotation.random(24,random_state=42).as_matrix():
        state=RigidBodyState.from_body_geometries([reference@rotation.T+[13.,2.,7.]],[mass],
            angular_momenta_atomic=np.array([[.1,.2,.3]]))
        assert state.topology.body_active_rotation_axes.sum()==2
        energies=[]
        for step in range(12):
            state,diag=RigidBodyVelocityVerlet.from_femtoseconds(.25).step(state,Zero())
            energies.append(diag.total_energy_hartree)
        np.testing.assert_allclose(energies,energies[0],atol=1e-12,rtol=1e-8)
