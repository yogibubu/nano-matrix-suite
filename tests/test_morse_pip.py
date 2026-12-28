"""Morse polynomials have physical symmetry, scalar forces and zero tail."""
import numpy as np
from matrix_kinetics.morse_pip import MorsePIPResidual,connected_morse_orbits


def test_morse_polynomial_symmetry_derivatives_and_separation():
    pairs=((0,2),(1,2),(0,3),(1,3));group=((0,1,2,3),(1,0,3,2))
    orbits=connected_morse_orbits(pairs,4,group)
    model=MorsePIPResidual(orbits,np.random.default_rng(42).normal(size=len(orbits))*.001,
        .8,np.ones(4),group)
    q=np.array([[2.1,2.4,3.2,2.7],[3.1,2.7,2.8,3.4]])
    e,g=model.predict(q);p=list(group[1]);ep,gp=model.predict(q[:,p])
    np.testing.assert_allclose(ep,e,atol=1.e-14)
    np.testing.assert_allclose(gp,g[:,p],atol=1.e-14)
    for k in range(4):
        delta=np.zeros_like(q);delta[:,k]=1.e-5
        fd=(model.energy_values(q+delta)-model.energy_values(q-delta))/2.e-5
        np.testing.assert_allclose(fd,g[:,k],atol=1.e-11)
    assert np.max(abs(model.energy_values(q+100)))<1.e-40
    blocks=model.design_jets(q,np.eye(4)[None].repeat(len(q),axis=0))
    np.testing.assert_allclose(blocks@model.coefficients,np.column_stack((e,g)),atol=1.e-14)


def test_morse_pair_field_has_one_serializable_cartesian_gradient():
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel,BOHR_ANGSTROM
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart
    xyz=np.array([[0.,0.,0.],[.8,0.,0.],[2.5,.4,.7],[2.8,1.1,.9]])
    pairs=((0,2),(0,3),(1,2),(1,3));group=(tuple(range(4)),)
    orbits=connected_morse_orbits(pairs,3,group)
    residual=MorsePIPResidual(orbits,np.random.default_rng(7).normal(size=len(orbits))*.001,
        1.,np.ones(4),group)
    pair=ExpPEGaussianModel(('H',)*4,np.array([0,0,1,1]),np.zeros(4),np.full(4,.3),
        np.array([[a,b,0] for a,b in pairs]),np.array([.001]),np.array([2.5]),
        np.array([12.]),hardness_hartree=np.ones(4))
    field=PairResidualInteraction(pair,PairDistanceChart(pairs),residual)
    e,g=field.cartesian_energy_gradient(xyz)
    direction=np.random.default_rng(8).normal(size=xyz.shape);direction/=np.linalg.norm(direction)
    h=1.e-5
    fd=(field((xyz+h*direction)[None])[0]-field((xyz-h*direction)[None])[0])/(2*h)*BOHR_ANGSTROM
    assert abs(fd-np.sum(g*direction))<1.e-9
    replay=PairResidualInteraction.from_dict(field.to_dict())
    assert field.potential_id==replay.potential_id
    np.testing.assert_allclose(replay(xyz[None]),[e],atol=1.e-14)
