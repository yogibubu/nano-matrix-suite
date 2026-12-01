from pathlib import Path
import importlib.util
import sys
from types import ModuleType
import numpy as np
import pytest

directory=Path(__file__).resolve().parents[1]/'packages/matrix-zaff/src/matrix_zaff'
namespace=ModuleType('_zaff_capture_qualification');namespace.__path__=[str(directory)]
sys.modules[namespace.__name__]=namespace
name=namespace.__name__+'.fragment_capture_tail'
spec=importlib.util.spec_from_file_location(name,directory/'fragment_capture_tail.py')
module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
Tail=module.NeutralFragmentCaptureTail


def test_dipole_tail_has_correct_orientation_and_inverse_cube_scaling():
    tail=Tail([1,0,0],[1,0,0],0,0,0,'analytic electrostatic limit')
    along=tail.radial_jets(10,[1,0,0])[0]
    perpendicular=tail.radial_jets(10,[0,1,0])[0]
    assert along == pytest.approx(-2*perpendicular)
    assert tail.radial_jets(20,[1,0,0])[0] == pytest.approx(along/8)
    assert Tail([1,0,0],[-1,0,0],0,0,0,'same limit').radial_jets(10,[1,0,0])[0] == pytest.approx(-along)


def test_induction_dispersion_and_radial_derivatives():
    tail=Tail([1,.2,.1],[.3,1,.2],12,8,100,'synthetic moments')
    radius=10.;step=.0005;direction=[0,0,1]
    center=tail.radial_jets(radius,direction)
    plus=tail.radial_jets(radius+step,direction)[0]
    minus=tail.radial_jets(radius-step,direction)[0]
    assert center[1] == pytest.approx((plus-minus)/(2*step),rel=1e-7)
    assert center[2] == pytest.approx((plus-2*center[0]+minus)/step**2,rel=1e-6)
    dispersion=Tail([0,0,0],[0,0,0],0,0,100,'dispersion limit')
    assert dispersion.radial_jets(20,direction)[0] == pytest.approx(dispersion.radial_jets(10,direction)[0]/64)


def test_capture_tail_requires_provenance_and_valid_radius():
    with pytest.raises(ValueError,match='provenance'):
        Tail([1,0,0],[1,0,0],0,0,1,'')
    with pytest.raises(ValueError,match='long-range'):
        Tail([1,0,0],[1,0,0],0,0,1,'synthetic').radial_jets(.1,[1,0,0])


def test_batch_tail_agrees_with_radial_jets_and_rotates_covariantly():
    from scipy.spatial.transform import Rotation
    tail=Tail([1,.2,.1],[.3,1,.2],12,8,100,'batch covariance')
    r=np.array([[10.,2.,1.],[1.,-12.,3.]])
    expected=np.array([tail.radial_jets(np.linalg.norm(v),v)[0]/module.HARTREE_CM for v in r])
    np.testing.assert_allclose(tail.batch_energy(r),expected,rtol=1e-13)
    rotation=Rotation.from_rotvec([.4,-.3,.7]).as_matrix()
    np.testing.assert_allclose(tail.batch_energy(r@rotation.T,
        dipole_a_e_bohr=rotation@tail.dipole_a_e_bohr,
        dipole_b_e_bohr=rotation@tail.dipole_b_e_bohr),expected,rtol=1e-13)
    with pytest.raises(ValueError,match='long-range'):
        tail.batch_energy(np.zeros((2,3)))
