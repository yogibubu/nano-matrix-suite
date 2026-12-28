"""Independent E/G/H checks across reference-normalized angular supports."""
import numpy as np
import pytest
from matrix_zaff.bonded import BondOrderRadialFactor


@pytest.mark.parametrize('reference,radius',[(1.1,1.25),(1.3,1.3),(2.2,2.44)])
def test_normalized_support_has_one_continuous_jet(reference,radius):
    factor=BondOrderRadialFactor(reference,radius)
    center=factor.derivatives(reference)
    assert center.value==pytest.approx(1.,abs=1e-15)
    assert center.first<0.
    step=1e-6
    for displacement in (-step,0.,step):
        r=reference+displacement
        jet=factor.derivatives(r)
        first=(factor.value(r+step)-factor.value(r-step))/(2*step)
        second=(factor.derivatives(r+step).first-factor.derivatives(r-step).first)/(2*step)
        assert jet.value==factor.value(r)
        assert jet.first==pytest.approx(first,rel=1e-7,abs=1e-8)
        assert jet.second==pytest.approx(second,rel=1e-7,abs=1e-7)


@pytest.mark.parametrize('radial_offset',[-1e-5,0.,1e-5])
def test_native_angle_uses_the_same_support_and_cartesian_hessian(radial_offset):
    pytest.importorskip('matrix_zaff._zaff_native')
    from matrix_zaff.seed_runtime import _seed_local_valence_arrays
    from matrix_zaff.native_kernels import local_valence_energy_gradient,local_valence_hessian_vector
    from matrix_zaff.bonded import BondOrderDampedAnglePotential
    from matrix_chem import BOHR_TO_ANGSTROM
    angle=1.4
    xyz=np.array([[1.1+radial_offset,0.,0.],[0.,0.,0.],
                  [1.3*np.cos(angle),1.3*np.sin(angle),0.]])
    factors=[dict(reference_distance_angstrom=r,covalent_radius_sum_angstrom=c)
             for r,c in [(1.1,1.25),(1.3,1.4)]]
    model=dict(angles=[dict(atoms=[0,1,2],k_hartree_per_radian2=.2,
                           theta0_radian=1.8,radial_factors=factors)],torsions=[])
    arrays=_seed_local_valence_arrays(model)
    potential=BondOrderDampedAnglePotential(.4,1.8,
        BondOrderRadialFactor(1.1,1.25),BondOrderRadialFactor(1.3,1.4))
    def independent_energy(q):
        left=q[0]-q[1];right=q[2]-q[1]
        theta=np.arctan2(np.linalg.norm(np.cross(left,right)),left@right)
        return potential.energy(np.linalg.norm(left),np.linalg.norm(right),theta)
    energy,gradient,_=local_valence_energy_gradient(xyz,*arrays)
    assert energy==pytest.approx(independent_energy(xyz),abs=1e-14)
    step=1e-6
    numeric=np.empty(9)
    for i,offset in enumerate(np.eye(9).reshape(9,3,3)*step):
        numeric[i]=(independent_energy(xyz+offset)-independent_energy(xyz-offset))/(2*step)*BOHR_TO_ANGSTROM
    np.testing.assert_allclose(gradient.ravel(),numeric,rtol=1e-7,atol=1e-9)
    direction=np.array([[.3,-.2,.1],[-.1,.2,.3],[.2,-.4,.1]])
    offset=step*BOHR_TO_ANGSTROM*direction
    plus=local_valence_energy_gradient(xyz+offset,*arrays)[1]
    minus=local_valence_energy_gradient(xyz-offset,*arrays)[1]
    product=local_valence_hessian_vector(xyz,*arrays,direction)[0]
    np.testing.assert_allclose(product,(plus-minus)/(2*step),rtol=1e-7,atol=1e-8)
