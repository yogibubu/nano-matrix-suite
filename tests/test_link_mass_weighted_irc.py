"""Physical IRC curves, Hessian-free propagation, and checkpoint reuse."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from matrix_link.irc import IRCSettings, _dwi_gradient, _dvv_trial, trace_irc
from matrix_link.scan import ANGSTROM_TO_BOHR


def surface(xyz):
    x,y,z = np.asarray(xyz).ravel()*ANGSTROM_TO_BOHR
    d=y-.35*x*x
    return (x*x-1)**2+2*d*d+.5*z*z, np.array([
        4*x*(x*x-1)-2.8*x*d,4*d,z,
    ]).reshape(1,3)


def test_directional_cubic_dwi_reproduces_cubic_energy_gradient():
    def data(p):
        x,y=p
        return x**3/6+y*y/2, np.array([x*x/2,y]),np.diag([x,1.])
    a,b=np.array([.1,0.]),np.array([.7,0.])
    e0,g0,h0=data(a);e1,g1,h1=data(b)
    at=np.array([.34,.12])
    np.testing.assert_allclose(_dwi_gradient(at,a,e0,g0,h0,b,e1,g1,h1),data(at)[1],atol=1e-12)


@pytest.mark.parametrize('method',['eulerpc','hpc','dvv'])
def test_irc_follows_the_mass_weighted_steepest_descent_curve(tmp_path,method):
    # DVV's auxiliary speed must scale with the energy units of the model.
    # Use a chemical-sized well (1e-3 Eh), preserving the same IRC curve and
    # the same relative force tolerance as for the unscaled PC controls.
    scale=1e-3 if method=='dvv' else 1.
    def model(xyz):
        e,g=surface(xyz);return scale*e,scale*g
    settings=IRCSettings(method=method,step_size=.06,max_steps=2000,
                         gradient_tolerance=2e-4*scale,integration_tolerance=1e-5,
                         dvv_speed=.004)
    result=trace_irc(model,np.zeros((1,3)),[1.],mode_cartesian=np.array([[1.,0.,0.]]),
        cartesian_hessian=np.diag([-4.,4.,1.]) if method=='hpc' else None,
        settings=settings,run_dir=tmp_path,surface_id='curved-double-well-v1')
    assert result['converged'],result
    assert result['hessian_matrices_used'] == (method!='dvv')
    # An independently integrated gradient ODE supplies the path reference;
    # time parametrization changes speed but preserves its geometric curve.
    def downhill(t,q):
        return -surface(np.asarray(q).reshape(1,3)/ANGSTROM_TO_BOHR)[1].ravel()
    reference=solve_ivp(downhill,(0.,10.),[settings.initial_step,0.,0.],
                         method='DOP853',rtol=1e-11,atol=1e-12,dense_output=True)
    dense=reference.sol(np.linspace(0,10,20001)).T
    state=json.loads((tmp_path/'forward.json').read_text())
    points=state['points']
    coordinates=np.array([p['coordinates'] for p in points[1:]])
    # Chunk the distance check to keep the independent reference inexpensive.
    error=max(np.min(np.linalg.norm(dense-q,axis=1)) for q in coordinates)
    assert error<.012,(method,error)
    assert np.all(np.diff([p['energy'] for p in points])<0)
    np.testing.assert_allclose(coordinates[-1],[1.,.35,0.],atol=3e-4)
    if method=='dvv':
        assert state['hessian'] is None
        assert json.loads((tmp_path/'contract.json').read_text())['hessian'] is None


def test_dvv_restarts_without_repeating_completed_electronic_points(tmp_path):
    def model(xyz):
        e,g=surface(xyz);return 1e-3*e,1e-3*g
    args=dict(mode_cartesian=np.array([[1.,0.,0.]]),run_dir=tmp_path,surface_id='restart-test')
    first=trace_irc(model,np.zeros((1,3)),[1.],settings=IRCSettings(method='dvv',max_steps=3,dvv_speed=.004,gradient_tolerance=2e-7),**args)
    assert not first['converged']
    prefix=json.loads((tmp_path/'forward.json').read_text())['points']
    second=trace_irc(model,np.zeros((1,3)),[1.],settings=IRCSettings(method='dvv',max_steps=2000,dvv_speed=.004,gradient_tolerance=2e-7),**args)
    assert second['converged'],second
    assert json.loads((tmp_path/'forward.json').read_text())['points'][:len(prefix)]==prefix
    def forbidden(_):
        raise AssertionError('Completed IRC should not repeat an electronic evaluation')
    third=trace_irc(forbidden,np.zeros((1,3)),[1.],settings=IRCSettings(method='dvv',max_steps=2000,dvv_speed=.004,gradient_tolerance=2e-7),**args)
    assert third['converged'] and third['new_electronic_evaluations']==0


def test_strictly_hessian_free_method_rejects_a_hessian(tmp_path):
    with pytest.raises(ValueError,match='does not accept a Hessian'):
        trace_irc(surface,np.zeros((1,3)),[1.],cartesian_hessian=np.eye(3),
             settings=IRCSettings(method='dvv'),run_dir=tmp_path,surface_id='dvv')


def test_cartesian_seed_is_scaled_by_the_physical_masses(tmp_path):
    trace_irc(surface,np.zeros((1,3)),[4.],mode_cartesian=np.array([[1.,0.,0.]]),
         settings=IRCSettings(method='dvv',max_steps=1),run_dir=tmp_path,surface_id='mass-test')
    point=json.loads((tmp_path/'forward.json').read_text())['points'][1]
    assert point['coordinates'][0]==pytest.approx(.02)
    # Q=2*x_bohr for mass 4. The physical initial displacement is .01 bohr.
    xyz=np.loadtxt(tmp_path/'forward.xyz',skiprows=5,usecols=[1,2,3],max_rows=1)
    np.testing.assert_allclose(xyz,[.01/ANGSTROM_TO_BOHR,0.,0.],atol=1e-12)


def test_dvv_rescales_velocity_without_projecting_its_direction():
    g=np.array([0.,1.])
    def linear(at):return float(at[1]),g
    initial=np.array([1.,0.])
    _,velocity,_,_=_dvv_trial(np.zeros(2),initial,.1,linear,.04)
    expected=np.array([1.,-.1]);expected*=.04/np.linalg.norm(expected)
    np.testing.assert_allclose(velocity,expected,atol=1e-14)
    assert np.linalg.norm(velocity)==pytest.approx(.04)
    assert velocity[0]>0 # The direction was not replaced by the force direction.
