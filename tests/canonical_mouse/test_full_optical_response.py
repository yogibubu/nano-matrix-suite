"""Independent block-resolvent and explicit-integral checks for MOUSE response."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_gfn2.optical_response import FullOpticalResponseModel, molecular_optical_response
from matrix_gfn2.response_embedding import ResponseInstabilityError, TDAResponseModel
from matrix_gfn2 import ensemble_stda
from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses


def test_full_poles_match_independent_complex_block_solve():
    rng = np.random.default_rng(42)
    t = rng.normal(size=(5, 5))*.04
    a = np.eye(5)*.8+t.T@t
    b = rng.normal(size=(5, 5))*.02
    b = (b+b.T)*.5
    d = rng.normal(size=(5, 3))
    poles = FullOpticalResponseModel(a, b, d).solve()
    for w in (0., .3, .81, 1.2):
        z = w+.012j
        h = np.block([[a-z*np.eye(5), b], [b, a+z*np.eye(5)]])
        rhs = np.vstack((d, d))
        expected = rhs.T @ np.linalg.solve(h, rhs)
        np.testing.assert_allclose(poles.polarizability(w, .012), expected, atol=2e-10, rtol=2e-12)
    assert np.min(np.linalg.eigvalsh(poles.dissipative_tensor(.8, .012))) > 0


def test_zero_b_recovers_tda_poles_and_oscillator_strengths():
    rng = np.random.default_rng(19)
    q = rng.normal(size=(5, 5))
    a = .5*np.eye(5)+q.T@q
    d = rng.normal(size=(5, 3))
    tda = TDAResponseModel(a, d).solve()
    full = FullOpticalResponseModel(a, np.zeros_like(a), d).solve()
    np.testing.assert_allclose(full.energies_hartree, tda.energies_hartree, atol=1e-13)
    np.testing.assert_allclose(full.oscillator_strengths, tda.oscillator_strengths, atol=2e-12)
    np.testing.assert_allclose(full.polarizability(.7, .01), tda.polarizability(.7, .01), atol=1e-11)


@pytest.mark.parametrize('a,b', [(-np.eye(2), np.zeros((2, 2))),
                                (np.eye(2), 2*np.eye(2)),
                                (np.eye(2), -2*np.eye(2))])
def test_unstable_operator_raises_without_root_shifts(a, b):
    with pytest.raises(ResponseInstabilityError):
        FullOpticalResponseModel(a, b, np.ones((2, 3))).solve()


def reference(monkeypatch):
    rng = np.random.default_rng(3)
    c = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    dip = rng.normal(size=(3, 6, 6))
    dip = (dip+dip.transpose(0, 2, 1))*.5
    state = SimpleNamespace(coefficients=c, overlap=np.eye(6), ao_atom=np.repeat([0, 1], 3),
        atomic_numbers=np.array([47, 47]), coordinates_bohr=np.array([[0., 0., 0.], [5., 0., 0.]]),
        orbital_energies_hartree=np.array([-.8, -.6, .2, .4, .6, .9]),
        alpha_occupations=np.array([1., 1., 0., 0., 0., 0.]),
        beta_occupations=np.array([1., 1., 0., 0., 0., 0.]),
        reference_kind='restricted-closed-shell')
    monkeypatch.setattr(ensemble_stda, 'molecular_dipole_mo', lambda s: dip)
    return state


def test_b_uses_same_screened_attraction_as_a(monkeypatch):
    state = reference(monkeypatch)
    response = molecular_optical_response(state, approximation='full',
        attraction_multiplier=.7, repulsion_multiplier=1.1, spectral_range_ev=70)
    tda = molecular_optical_response(state, spectral_range_ev=70,
        attraction_multiplier=.7, repulsion_multiplier=1.1)
    np.testing.assert_array_equal(response.model.a_hartree, tda.model.matrix_hartree)
    h = grimme_stda_atomic_hardnesses()[46]
    r = np.array([[0., 5.], [5., 0.]])
    gj = .7*(r**4+(.5*h)**-4)**(-.25)
    gk = (r**2+h**-2)**(-.5)
    c = state.coefficients
    def q(i, j):
        return np.array([c[:3, i]@c[:3, j], c[3:, i]@c[3:, j]])
    io, va = response.selection.occupied_orbitals, response.selection.virtual_orbitals
    expected = np.empty_like(response.model.b_hartree)
    for x, (i, a) in enumerate(zip(io, va)):
        for y, (j, b) in enumerate(zip(io, va)):
            expected[x, y] = 2*1.1*(q(i, a)@gk@q(j, b)) - q(i, b)@gj@q(j, a)
    np.testing.assert_allclose(response.model.b_hartree, expected, atol=1e-15, rtol=1e-14)


def test_explicit_residue_scaling_changes_only_optical_weights(monkeypatch):
    from matrix_gfn2.optical_residue_scaling import EnergySeparatedDipoleScaling
    state = reference(monkeypatch)
    base = molecular_optical_response(state, spectral_range_ev=70)
    scaled = molecular_optical_response(state, spectral_range_ev=70,
        dipole_scaling=EnergySeparatedDipoleScaling(2., 2.))
    np.testing.assert_array_equal(scaled.poles.energies_hartree, base.poles.energies_hartree)
    np.testing.assert_allclose(scaled.polarizability(.1, .01), 2*base.polarizability(.1, .01))


def test_calculator_and_resident_result_expose_same_entry(monkeypatch):
    from matrix_gfn2.calculator import GFN2Calculator
    from matrix_gfn2.interface import Result
    state = reference(monkeypatch)
    a = GFN2Calculator.optical_response(None, state, spectral_range_ev=70)
    b = Result(SimpleNamespace(orbital_state=state)).optical_response(spectral_range_ev=70)
    np.testing.assert_array_equal(a.poles.energies_hartree, b.poles.energies_hartree)
    with pytest.raises(RuntimeError, match='retain-orbitals'):
        Result(SimpleNamespace(orbital_state=None)).optical_response()


def test_validation(monkeypatch):
    state = reference(monkeypatch)
    with pytest.raises(ValueError, match='approximation'):
        molecular_optical_response(state, approximation='other')
    with pytest.raises(ValueError, match='symmetric'):
        FullOpticalResponseModel([[1., .2], [0., 1.]], np.eye(2), np.ones((2, 3)))


@pytest.mark.parametrize('scale',[1.,1.7])
def test_configuration_response_matches_direct_blocks_and_alpha(scale):
    from matrix_gfn2.optical_residue_scaling import EnergySeparatedDipoleScaling
    a=np.array([[.7,.02],[.02,1.1]])
    b=np.array([[.05,.01],[.01,-.03]])
    d=np.array([[.3,.1,-.2],[.4,-.1,.2]])
    model=FullOpticalResponseModel(a,b,d)
    scaling=EnergySeparatedDipoleScaling(scale,scale)
    omega=np.array([.1,.8,1.3])
    response=model.configuration_response(omega,.02,dipole_scaling=scaling)
    expected=scaling.apply(model.solve()).polarizability(omega,.02)
    np.testing.assert_allclose(np.einsum('ni,wnj->wij',d,response),expected,atol=1e-12)
    for number,w in enumerate(omega):
        z=w+.02j
        h=np.block([[a-z*np.eye(2),b],[b,a+z*np.eye(2)]])
        xy=np.linalg.solve(h,np.vstack((d,d)))
        np.testing.assert_allclose(response[number],scale*(xy[:2]+xy[2:]),atol=1e-12)


def test_full_response_checkpoint(tmp_path):
    a=np.diag([.8,1.1]);b=np.diag([.1,.2]);d=np.ones((2,3))
    model=FullOpticalResponseModel(a,b,d)
    model.save_checkpoint(tmp_path)
    other=FullOpticalResponseModel(a,b,d)
    other.restore_checkpoint(tmp_path)
    np.testing.assert_array_equal(other.poles.energies_hartree,model.poles.energies_hartree)
    np.testing.assert_array_equal(other.configuration_response(.2,.01),model.configuration_response(.2,.01))
    with pytest.raises(ValueError,match='different operator'):
        FullOpticalResponseModel(a,b*.5,d).restore_checkpoint(tmp_path)


@pytest.mark.parametrize('approximation',['tda','full'])
def test_resident_configuration_response_uses_same_weights(monkeypatch,approximation):
    from matrix_gfn2.optical_residue_scaling import EnergySeparatedDipoleScaling
    state=reference(monkeypatch)
    response=molecular_optical_response(state,approximation=approximation,spectral_range_ev=70,
        dipole_scaling=EnergySeparatedDipoleScaling(.8,1.2,crossover_ev=20.))
    amplitudes=response.configuration_response([.1,.2],.01)
    actual=np.einsum('ni,wnj->wij',response.model.dipole_vertices_au,amplitudes)
    np.testing.assert_allclose(actual,response.polarizability([.1,.2],.01),atol=1e-12)
