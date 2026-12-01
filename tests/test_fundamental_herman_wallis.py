"""Independent analytic and direct-diagonalization H-W checks (remote only)."""
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.linalg import polar

from matrix_trinity import (FundamentalRovibField, fundamental_dipole_orders,
    harmonic_fundamental_field, contract_fundamental_eigenbasis)
from matrix_rovib import (fit_fundamental_herman_wallis, watson_features,
    fundamental_rovibrational_lines)
from matrix_rovib.native_rotor import angular_momentum_operators, dipole_transition_matrix


def oscillator(g=.001):
    d0 = np.array([1., 0, 0]); d1 = np.array([[1.], [0], [0]])
    d2 = np.zeros((3, 1, 1))
    metric = np.diag([2., 1., 1.])
    metric1 = (2*g*np.eye(3))[..., None]
    return harmonic_fundamental_field([1000.], (d0, d1, d2), (metric, metric1),
        coordinate_id="analytic dimensionless oscillator; a=z", provenance="synthetic g q J(J+1)")


def angular(jl, ju):
    return (np.asarray(angular_momentum_operators(jl)), np.asarray(angular_momentum_operators(ju)),
        [dipole_transition_matrix(jl, ju, a) for a in ("a", "b", "c")])


def test_linear_pr_convention_and_square():
    jl = np.array([1, 2, 3, 1, 2, 3]); ju = np.array([0, 1, 2, 2, 3, 4])
    m = np.array([-1, -2, -3, 2, 3, 4])
    ratio = 1+.012*m-.0003*m*m
    fitted = fit_fundamental_herman_wallis(jl, ju, ratio)
    np.testing.assert_allclose(fitted.coefficients, [.012, -.0003], atol=1e-15)
    np.testing.assert_allclose(fitted.factor(jl, ju), ratio**2)
    json.dumps(fitted.to_dict())


def test_q_coefficient_is_independent():
    jl = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3]); ju = np.array([0, 1, 2, 2, 3, 4, 1, 2, 3])
    names, x = watson_features(jl, ju, kind="linear_perpendicular")
    assert names == ("A1", "A2PR", "A2Q")
    expected = [.01, -.0002, .0007]
    fitted = fit_fundamental_herman_wallis(jl, ju, 1+x@expected, kind="linear_perpendicular")
    np.testing.assert_allclose(fitted.coefficients, expected, atol=1e-15)


@pytest.mark.parametrize("kind", ["symmetric_parallel", "symmetric_perpendicular"])
def test_symmetric_top_formula(kind):
    jl=[]; ju=[]; kl=[]; ku=[]
    for j in range(2, 7):
        for dj in (-1, 0, 1):
            for k in range(-j, j+1):
                for dk in ((0,) if kind.endswith("_parallel") else (-1, 1)):
                    if abs(k+dk) <= j+dj:
                        jl.append(j); ju.append(j+dj); kl.append(k); ku.append(k+dk)
    _, x = watson_features(jl, ju, kind=kind, lower_K=kl, upper_K=ku)
    expected = np.arange(1, x.shape[1]+1)*1e-4
    fitted = fit_fundamental_herman_wallis(jl, ju, 1+x@expected,
        kind=kind, lower_K=kl, upper_K=ku)
    np.testing.assert_allclose(fitted.coefficients, expected, atol=1e-15)


def test_signed_ratios_not_unsigned_sqrt():
    jl = np.arange(1, 6); ju = jl+1
    ratio = 1-.4*(jl+1)
    fitted = fit_fundamental_herman_wallis(jl, ju, ratio)
    assert fitted.coefficients[0] == pytest.approx(-.4)
    with pytest.raises(ValueError, match="quadratic"):
        fit_fundamental_herman_wallis(jl, ju, abs(ratio))


def test_fit_fails_for_missing_q_and_nonquadratic_data():
    with pytest.raises(ValueError, match="coverage"):
        fit_fundamental_herman_wallis([1, 2, 3], [2, 3, 4], [1., 1., 1.], kind="linear_perpendicular")
    j = np.arange(1, 8); m=j+1
    with pytest.raises(ValueError, match="quadratic"):
        fit_fundamental_herman_wallis(j, j+1, 1+.001*m**3)
    with pytest.raises(ValueError, match="gauge"):
        fit_fundamental_herman_wallis(j, j+1, np.ones(7)*1j)


def test_analytic_harmonic_herman_wallis_sign_and_scale():
    field = oscillator()
    jl = []; ju = []; ratios = []
    for lower in range(1, 5):
        for upper in (lower-1, lower+1):
            result = fundamental_dipole_orders(field, 0, *angular(lower, upper))
            # K=0 parallel line, without the +-K rotational degeneracy.
            a0=result.zeroth[lower, upper]
            ratio=result.amplitude[lower, upper]/a0
            jl.append(lower); ju.append(upper); ratios.append(ratio)
            m=(upper*(upper+1)-lower*(lower+1))/2
            assert (result.first[lower, upper]/a0).real == pytest.approx(2*.001/1000*m, abs=1e-15)
    fit=fit_fundamental_herman_wallis(jl, ju, ratios, maximum_residual=2e-9)
    assert fit.coefficients[0] == pytest.approx(2e-6, abs=1e-10)


def random_field():
    rng=np.random.default_rng(41073)
    def hermitian(shape):
        a=rng.normal(size=shape)+1j*rng.normal(size=shape)
        return (a+a.conj().swapaxes(-1,-2))/2
    r=hermitian((3,3,3,3)); r=(r+r.swapaxes(0,1))/2
    return FundamentalRovibField(np.array([0., 10., 18.]), ((0,), (1,), (2,)),
        hermitian((3,3,3)), hermitian((3,3,3)), r, "random same frame", "synthetic")


def test_second_order_matches_exact_eigenvectors_with_cubic_error():
    field=random_field(); errors=[]
    al, au, cosines=angular(1, 2)
    dipole=np.einsum("aij,akl->ikjl", field.dipole_debye, cosines).reshape(9,15)
    for scale in (.04, .02):
        f=replace(field, coriolis_cm=field.coriolis_cm*scale, rotational_cm=field.rotational_cm*scale)
        result=fundamental_dipole_orders(f, 0, al, au, cosines)
        waves=[]
        for target, a in ((0, al), (1, au)):
            nr=a.shape[1]; v=np.einsum("aij,akl->ikjl", f.coriolis_cm, a)
            v+=np.einsum("abij,akm,bml->ikjl", f.rotational_cm, a, a)
            h=np.kron(np.diag(f.energies_cm), np.eye(nr))+v.reshape(3*nr,3*nr)
            _, vectors=np.linalg.eigh(h)
            vectors=vectors[:, target*nr:(target+1)*nr]
            # Independent canonical wave operator via polar target overlap.
            unitary,_=polar(vectors[target*nr:(target+1)*nr])
            waves.append(vectors@unitary.conj().T)
        exact=waves[0].conj().T@dipole@waves[1]
        errors.append(np.linalg.norm(exact-result.amplitude))
    assert 6 < errors[0]/errors[1] < 10


def test_virtual_state_phase_invariance():
    f=random_field(); phase=np.diag(np.exp(1j*np.array([0., 0., .73])))
    transformed=replace(f, dipole_debye=phase.conj().T@f.dipole_debye@phase,
        coriolis_cm=phase.conj().T@f.coriolis_cm@phase,
        rotational_cm=phase.conj().T@f.rotational_cm@phase)
    a=fundamental_dipole_orders(f, 0, *angular(0,1), maximum_first_order_mixing=2.)
    b=fundamental_dipole_orders(transformed, 0, *angular(0,1), maximum_first_order_mixing=2.)
    np.testing.assert_allclose(a.amplitude,b.amplitude,atol=1e-13)


def test_cartesian_frame_covariance():
    f=random_field(); rotation,_=np.linalg.qr(np.array([[1.,2.,-1.],[3.,1.,2.],[1.,-1.,1.]]))
    transformed=replace(f,
        dipole_debye=np.einsum("ab,bij->aij",rotation,f.dipole_debye),
        coriolis_cm=np.einsum("ab,bij->aij",rotation,f.coriolis_cm),
        rotational_cm=np.einsum("ac,bd,cdij->abij",rotation,rotation,f.rotational_cm))
    al,au,c=angular(0,1)
    reference=fundamental_dipole_orders(f,0,al,au,c,maximum_first_order_mixing=2.)
    rotated=fundamental_dipole_orders(transformed,0,
        np.einsum("ab,bij->aij",rotation,al),np.einsum("ab,bij->aij",rotation,au),
        np.einsum("ab,bij->aij",rotation,c),maximum_first_order_mixing=2.)
    np.testing.assert_allclose(reference.amplitude,rotated.amplitude,atol=1e-13)


def test_resonances_mixing_and_memory_fail_closed():
    f=random_field()
    with pytest.raises(ValueError, match="resonant"):
        fundamental_dipole_orders(replace(f, energies_cm=np.array([0.,10.,10.001])),0,*angular(0,1))
    with pytest.raises(ValueError, match="mixing"):
        fundamental_dipole_orders(f,0,*angular(0,1),maximum_first_order_mixing=1e-8)
    with pytest.raises(MemoryError):
        fundamental_dipole_orders(f,0,*angular(0,1),maximum_bytes=1)
    with pytest.raises(MemoryError):
        harmonic_fundamental_field([1000.], (np.zeros(3),np.ones((3,1)),np.zeros((3,1,1))),
            (np.eye(3),np.ones((3,3,1))),coordinate_id="test",provenance="test",maximum_states=2)


def test_eigenbasis_handoff_exact_ordered_mixed_metric_and_taylor():
    basis=((0,), (1,), (2,), (3,), (4,))
    d=(np.array([1.,0,0]), np.array([[1.],[0],[0]]), np.zeros((3,1,1)))
    g0=np.diag([1000.,2.,1.,1.]); g1=np.zeros((4,4,1)); g2=np.zeros((4,4,1,1))
    g1[0,1,0]=g1[1,0,0]=.03
    g2[1,1,0,0]=.12
    field=contract_fundamental_eigenbasis(np.arange(5)*1000.,basis,basis,np.eye(5),d,(g0,g1,g2),
        coordinate_id="modal1",provenance="analytic tensors")
    # <2|{p,q}/2|0>=i/sqrt(2); R_aa contains G2 q^2/4.
    assert field.coriolis_cm[0,2,0] == pytest.approx(.03j/np.sqrt(2))
    assert field.rotational_cm[0,0,0,0] == pytest.approx(1.+.12/8)
    assert field.rotational_cm[0,0,2,0] == pytest.approx(.12/(4*np.sqrt(2)))
    # q^2 evaluated before truncation: top diagonal remains 4+1/2.
    assert field.rotational_cm[0,0,4,4] == pytest.approx(1.+.12*4.5/4)


def test_lock_lines_zero_interaction_limit_and_forbidden_references():
    field=oscillator(0.)
    rows=fundamental_rovibrational_lines(field,0,j_values=range(3))
    assert rows and {r["branch"] for r in rows} >= {"P","R"}
    for row in rows:
        assert row["amplitude_ratio"] == pytest.approx(1.)
        assert row["line_strength_D2"] == pytest.approx(row["reference_strength_D2"])
    d=field.dipole_debye.copy(); d[:,0,1]=0; d[:,1,0]=0
    forbidden=replace(field,dipole_debye=d)
    assert fundamental_rovibrational_lines(forbidden,0,j_values=range(2)) == []


def test_trinity_to_lock_to_nonzero_coefficients():
    rows=fundamental_rovibrational_lines(oscillator(),0,j_values=range(5))
    selected=[r for r in rows if r["branch"] in ("P","R") and r["amplitude_ratio"] is not None]
    fit=fit_fundamental_herman_wallis([r["lower_J"] for r in selected],
        [r["upper_J"] for r in selected], [r["amplitude_ratio"] for r in selected], maximum_residual=2e-9)
    assert fit.coefficients[0] == pytest.approx(2e-6,abs=1e-10)


def test_invalid_shapes_and_index_contracts():
    f=random_field()
    with pytest.raises(ValueError, match="Hermitian"):
        replace(f,dipole_debye=np.zeros((3,2,2)))
    with pytest.raises(ValueError, match="mode"):
        f.fundamental_index(True)
    with pytest.raises(ValueError, match="Q branch"):
        watson_features([1],[1])
    with pytest.raises(ValueError, match="asymmetric"):
        watson_features([1],[2],kind="asymmetric")
