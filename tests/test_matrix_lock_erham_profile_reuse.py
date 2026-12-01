"""The molecular speedup must preserve general one- and two-top operators."""
import numpy as np
import pytest
from matrix_rovib.erham import (ERHAMModel,ERHAMPeriodicMotion,ERHAMFourierTerm,
    solve_erham_block,_erham_degenerate_groups,_degenerate_hellmann_feynman)
from matrix_rovib import erham_fit
from matrix_rovib.erham_fit import ERHAMObservation,ERHAMMotionVariable


def model(count):
    return ERHAMModel(motions=tuple(ERHAMPeriodicMotion(.06+.01*k,.3+.1*k) for k in range(count)),
        species={'A':(0,)*count,'E':(1,)*count},rotational_MHz=(10000.,7000.,5000.),
        fourier_terms=(ERHAMFourierTerm('eps',-100.,((1,)*count,)),))


def test_sorted_components_preserve_transitive_energy_connectivity():
    energy=np.array([4.,1.8e-9,0.,.9e-9,8.])
    groups=_erham_degenerate_groups(energy)
    assert len(groups)==1
    np.testing.assert_array_equal(groups[0],[1,2,3])
    derivative=np.diag([1.,2.,3.,4.,5.]);vectors=np.eye(5,dtype=complex)
    np.testing.assert_array_equal(_degenerate_hellmann_feynman(energy,vectors,derivative),np.diag(derivative))
    np.testing.assert_array_equal(_degenerate_hellmann_feynman(energy,vectors,derivative,_groups=groups),np.diag(derivative))


@pytest.mark.parametrize('count',[1,2])
@pytest.mark.parametrize('species',['A','E'])
def test_selected_derivatives_preserve_full_eigensystem(count,species):
    m=model(count)
    full=solve_erham_block(m,4,species)
    few=solve_erham_block(m,4,species,parameter_names=('A','eps'))
    none=solve_erham_block(m,4,species,parameter_names=())
    np.testing.assert_array_equal(full.energies_MHz,few.energies_MHz)
    np.testing.assert_array_equal(full.vectors,none.vectors)
    assert full.assignments==none.assignments and not none.derivatives
    for name in few.derivatives:np.testing.assert_array_equal(full.derivatives[name],few.derivatives[name])
    with pytest.raises(ValueError):solve_erham_block(m,4,species,parameter_names=('absent',))


@pytest.mark.parametrize('count',[1,2])
def test_local_solve_reuse_and_parallel_derivatives(count,monkeypatch):
    m=model(count)
    rows=[ERHAMObservation(species,(2,1,1),(1,1,0),0.,.01) for species in m.species]
    variables=[ERHAMMotionVariable('rho',(1.,)*count,(0.,)*count,1e-4)]
    direct=erham_fit.erham_motion_jacobian(m,rows,variables)
    frequencies,jac,blocks=erham_fit.evaluate_erham_observations(m,rows,parameter_names=('A','eps'),_return_blocks=True)
    def forbidden(*a,**kw):raise AssertionError('point-local blocks must avoid repeated diagonalization')
    original=erham_fit.solve_erham_block
    monkeypatch.setattr(erham_fit,'solve_erham_block',forbidden)
    reused=erham_fit.erham_motion_jacobian(m,rows,variables,_blocks=blocks)
    np.testing.assert_array_equal(direct,reused)
    monkeypatch.setattr(erham_fit,'solve_erham_block',original)
    parallel=erham_fit.evaluate_erham_observations(m,rows,parameter_names=('A','eps'),workers=2)
    np.testing.assert_array_equal(frequencies,parallel[0]);np.testing.assert_array_equal(jac,parallel[1])
