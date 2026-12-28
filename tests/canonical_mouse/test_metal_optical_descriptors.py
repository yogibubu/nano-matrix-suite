from types import SimpleNamespace
import numpy as np
import pytest
from matrix_gfn2.metal_optical_descriptors import metal_optical_center
from matrix_gfn2.sf_tda import HARTREE_TO_EV


def state():
    return SimpleNamespace(coefficients=np.eye(5),overlap=np.eye(5),
        orbital_energies_hartree=np.array([-.3,-.2,.1,.1,.5]),
        alpha_occupations=np.array([1.,1.,0.,0.,0.]),beta_occupations=np.array([1.,1.,0.,0.,0.]),
        ao_shell=('4d','4d','5s','5p','5p'))


def test_occupied_centroid_degenerate_sp_edge_and_energy_shift():
    s=state();answer=metal_optical_center(s)
    assert answer.crossover_ev==pytest.approx(.35*HARTREE_TO_EV)
    assert answer.edge_orbital_count==2
    assert answer.d_electron_population==pytest.approx(4.)
    s.orbital_energies_hartree+=1.2
    assert metal_optical_center(s).crossover_ev==pytest.approx(answer.crossover_ev)


def test_degenerate_orbital_gauge_and_nonorthogonal_basis():
    s=state();rotation=np.eye(5);theta=.7
    rotation[2:4,2:4]=[[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]
    s.coefficients=rotation
    original=metal_optical_center(s)
    scale=np.array([.8,1.2,1.1,.9,1.3]);s.overlap=np.diag(scale**2);s.coefficients=rotation/scale[:,None]
    result=metal_optical_center(s)
    assert result.crossover_ev==pytest.approx(original.crossover_ev)
    assert result.edge_sp_character==pytest.approx(original.edge_sp_character)


def test_unoccupied_d_state_does_not_define_sp_edge():
    s=state();s.ao_shell=('4d','4d','4d','4d','5s')
    result=metal_optical_center(s)
    assert result.crossover_ev==pytest.approx(.75*HARTREE_TO_EV)
    assert result.edge_orbital_count==1


def test_mixed_degenerate_edge_has_gauge_invariant_classification():
    s=state();s.ao_shell=('4d','4d','4d','5p','5p')
    expected=metal_optical_center(s)
    t=.73;rotation=np.eye(5)
    rotation[2:4,2:4]=[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]
    s.coefficients=rotation
    result=metal_optical_center(s)
    assert result.crossover_ev==pytest.approx(expected.crossover_ev)
    assert result.edge_sp_character==pytest.approx(.5)
    assert result.edge_orbital_count==2
