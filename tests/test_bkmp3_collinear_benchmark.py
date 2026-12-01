"""Source and convention checks for the local-laptop BKMP3 benchmark."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('bkmp3_benchmark',ROOT/'benchmarks/clary_tunneling/bkmp3_collinear.py')
b=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(b)


@pytest.mark.parametrize('version,compatibility',[('8.5.0',False),('10',True),('15.2.0',True)])
def test_fortran_build_respects_compiler_version_and_explicit_fc(monkeypatch,version,compatibility):
    calls=[]
    monkeypatch.setenv('FC','"/qualified GNU/bin/gfortran" -m64')
    def compiler_version(command,**kwargs):
        calls.append(command)
        assert kwargs=={'text':True}
        return version+'\n'
    monkeypatch.setattr(b.subprocess,'check_output',compiler_version)
    command=b._fortran_build_command(Path('source.f'),Path('lib.so'))
    assert calls==[['/qualified GNU/bin/gfortran','-m64','-dumpversion']]
    assert command[:2]==['/qualified GNU/bin/gfortran','-m64']
    assert ('-fallow-argument-mismatch' in command) is compatibility
    assert command[-3:]==['source.f','-o','lib.so']


@pytest.fixture(scope='module')
def pes():
    if not (ROOT/'benchmarks/clary_tunneling/public_pes/h3bkmp3.f').exists():
        pytest.skip('public POTLIB source must be acquired with its recorded fingerprint')
    return b.BKMP3()


def test_downloaded_surface_reproduces_published_stationary_point(pes):
    q=pes.saddle();r,e0=pes.minimum()
    np.testing.assert_allclose(q,[1.757,1.757],atol=2e-6,rtol=0)
    assert (pes(q)-e0)*627.509474==pytest.approx(9.613,abs=.0005)
    assert np.max(abs(pes.jet1(q)[1]))<1e-8
    assert 1.4<r<1.403


def test_bond_gradient_and_permutation_symmetry(pes):
    q=np.array([1.53,2.07]);h=1e-5
    fd=np.array([(pes(q+np.eye(2)[i]*h)-pes(q-np.eye(2)[i]*h))/(2*h) for i in range(2)])
    np.testing.assert_allclose(pes.jet1(q)[1],fd,atol=1e-9,rtol=1e-6)
    assert pes(q)==pytest.approx(pes(q[::-1]),abs=1e-14)


def test_deuterium_is_the_incoming_atom_not_middle_atom():
    G=b.metric([2*b.MASS_H,b.MASS_H,b.MASS_H])
    assert G[0,0]<G[1,1]
    assert G[0,1]==pytest.approx(-1/b.MASS_H)
    assert np.linalg.eigvalsh(G).min()>0


def test_raw_quartic_failure_has_the_analytic_cusp_scaling(pes):
    q=pes.saddle();r=q[0];e=pes(q)
    a=8*float(np.float32(-.1848513849E-03))*r**6*np.exp(-float(np.float32(.3788951192E-02))*(4*r)**3)
    residual=[]
    for h in [.002,.004,.008]:
        d=np.array([h,-h])
        fourth=(pes(q+2*d)-4*pes(q+d)+6*e-4*pes(q-d)+pes(q-2*d))/h**4
        residual.append(fourth-8*a/h)
    # Removing the analytically known 1/h term exposes the finite even part.
    # It does not make the raw potential differentiable or alter its parameters.
    assert a<0
    assert np.ptp(residual)<.004
    assert np.mean(residual)==pytest.approx(6.098,abs=.004)


def test_external_quantum_reference_uses_collinear_units_and_correct_isotope():
    assert b.PUBLISHED['units']=='cm molecule^-1 s^-1'
    i=b.PUBLISHED['temperatures_K'].index(300.)
    assert b.PUBLISHED['HHH']['exact'][i]/b.PUBLISHED['DHH']['exact'][i]==pytest.approx(3.0586,rel=1e-4)


def _finite_field_module():
    import sys
    sys.modules.setdefault('bkmp3_collinear',b)
    spec=importlib.util.spec_from_file_location('bkmp3_finite_field',ROOT/'benchmarks/clary_tunneling/fit_bkmp3_central_field.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_finite_region_fit_recovers_a_genuine_quartic():
    H=np.array([[-.07,.03],[.03,.12]])
    C=np.zeros((2,)*3);C[0,0,0]=C[1,1,1]=.2
    Q=np.full((2,)*4,.08)
    class Polynomial:
        def saddle(self):return np.zeros(2)
        def hessian(self,q,step):return H.copy()
        def __call__(self,q):
            return .5*q@H@q+np.einsum('ijk,i,j,k',C,q,q,q)/6+np.einsum('ijkl,i,j,k,l',Q,q,q,q,q)/24
    # The source model is bond-exchange symmetric in its anharmonic terms.
    (f2,f3,f4),control=_finite_field_module().finite_field(Polynomial(),.15)
    np.testing.assert_allclose(f2,H,atol=1e-12)
    np.testing.assert_allclose(f3,C,atol=1e-12)
    np.testing.assert_allclose(f4,Q,atol=1e-11)
    assert control['maximum_holdout_energy_error_cm']<1e-10


@pytest.mark.parametrize('width,accepted',[(.14,True),(.22,False)])
def test_real_pes_finite_field_uses_independent_ten_cm_control(pes,width,accepted):
    _,control=_finite_field_module().finite_field(pes,width)
    assert control['energy_control_passed'] is accepted
    assert control['training_points']==121
    assert control['independent_points']==196
    assert control['ordinary_Taylor_derivatives_claimed'] is False
