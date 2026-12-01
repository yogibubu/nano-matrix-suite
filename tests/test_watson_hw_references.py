"""Primary-source numerical checks; run on an authorized compute host only.

1987: Eq. 69 on declared controlled mechanical inputs, not a reproduction of
its CO2 table (the full Wattson/Rothman field is not in that paper).
1988: published CO2/N2O parameters, independent small-matrix diagonalization.
1992: Eq. 34 from Cartesian operator matrices, not synthetic fit data alone.
"""
import numpy as np
import pytest

from matrix_rovib import (body_fixed_direction_cosines, project_linear_parallel_hw,
                          fit_fundamental_herman_wallis)
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_trinity import harmonic_fundamental_field, fundamental_dipole_orders


@pytest.mark.parametrize('rep', ['Ir', 'IIr', 'IIIr', 'Il', 'IIl', 'IIIl'])
def test_watson_1992_body_vector_commutators(rep):
    al = np.array(angular_momentum_operators(2, rep))
    au = np.array(angular_momentum_operators(3, rep))
    d = body_fixed_direction_cosines(2, 3, rep)
    handedness = -1 if rep.endswith('l') else 1
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        np.testing.assert_allclose(al[a]@d[b]-d[b]@au[a], -1j*handedness*d[c], atol=2e-14)
        np.testing.assert_allclose(al[a]@al[b]-al[b]@al[a], -1j*handedness*al[c], atol=2e-14)


def watson_1987_field():
    # (a,b,c)=(z,x,y); (modes 0,1,2)=(t_a,t_b,s).
    # Eq. 22: zeta^x_(s,t_b)=+1, zeta^y_(s,t_a)=-1.
    w = np.array([700., 700., 2400.]); B = .4
    mu2, mu3 = -.169, .473
    z = np.zeros((3, 3, 3)); z[1, 2, 1] = 1; z[2, 2, 0] = -1
    z -= z.swapaxes(1, 2).copy()
    terms = [(-2*B*z[:, k, i]*np.sqrt(w[i]/w[k]), (('q', k), ('p', i)))
             for k in range(3) for i in range(3) if np.any(z[:, k, i])]
    d = np.array([[0, 0, mu3], [mu2, 0, 0], [0, mu2, 0]])
    f = harmonic_fundamental_field(w, (np.zeros(3), d, np.zeros((3, 3, 3))),
        (np.diag([0., 2*B, 2*B]), np.zeros((3, 3, 3))), coriolis_terms=terms,
        coordinate_id='Watson 1987 Eq22; controlled frequencies', provenance='Eq69 benchmark')
    return f


def watson_1987_a1():
    f = watson_1987_field()
    w = np.array([700., 700., 2400.]); B = .4
    mu2, mu3 = -.169, .473
    jl = []; ju = []; first = []
    for j in range(1, 5):
        for u in (j-1, j+1):
            r = fundamental_dipole_orders(f, 2, np.array(angular_momentum_operators(j)),
                np.array(angular_momentum_operators(u)), body_fixed_direction_cosines(j, u))
            jl.append(j); ju.append(u)
            first.append((r.first[j, u]/r.zeroth[j, u]).real)
    m = (np.array(ju)*(np.array(ju)+1)-np.array(jl)*(np.array(jl)+1))/2
    intercept, slope = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m]), first, rcond=None)[0]
    expected = 4*B*np.sqrt(w[2]*w[1])/(w[2]**2-w[1]**2)*mu2/mu3
    return dict(expected=float(expected), computed=float(slope), band_shift=float(intercept),
                maximum_residual=float(np.max(abs(intercept+slope*m-first))))


def test_watson_1987_coriolis_a1_sign_and_magnitude():
    r = watson_1987_a1()
    assert r['computed'] == pytest.approx(r['expected'], abs=2e-16)
    assert r['maximum_residual'] < 2e-16


# All energies cm^-1, transition moments D. Watson 1988 pp.488-490.
PARALLEL_CASES = {
    'CO2': (-1.8075, 50.9630, -2.6356e-3, 2.5098e-4, .0328, -.0268, [-1.060e-5, 1.587e-5]),
    'N2O': (88.68, 37.99, -3.104e-3, 2.35e-4, .1326, -.02567, [-.1378e-5, 3.677e-5]),
}


def fermi_basis(dw, coupling):
    gap = np.hypot(dw, 2*coupling)
    c = np.sqrt((gap+dw)/(2*gap)); s = np.sign(coupling)*np.sqrt((gap-dw)/(2*gap))
    return gap, np.array([[c, -s], [s, c]])


def numerical_response(h0, v, basis, dipole, reference):
    """Differentiate actual eigenvectors, phase matched to the J=0 basis."""
    def ratio(eta):
        _, vec = np.linalg.eigh(h0+eta*v)
        order = np.argmax(abs(basis.T@vec), axis=1)
        vec = vec[:, order]
        vec *= np.sign(np.sum(basis*vec, axis=0))[None, :]
        return (dipole@vec)/reference
    def central(h):
        return (ratio(h)-ratio(-h))/(2*h)
    h = .002/max(1., np.linalg.norm(v, 2))
    return (4*central(h)-central(2*h))/3


def watson_1988_parallel(name):
    dw, coupling, db, delta, mi, mii, published = PARALLEL_CASES[name]
    gap, u = fermi_basis(dw, coupling)
    h0 = np.array([[dw/2, coupling], [coupling, -dw/2]])
    moments = np.array([mi, mii]); dip = u@moments
    jl = []; ju = []; response = []
    for j in range(1, 9):
        for upper in (j-1, j+1):
            v = upper*(upper+1)*np.array([[db/2, -delta], [-delta, -db/2]])
            response.append(numerical_response(h0, v, u, dip, moments))
            jl.append(j); ju.append(upper)
    m = (np.array(ju)*(np.array(ju)+1)-np.array(jl)*(np.array(jl)+1))/2
    # A'=m^2+m exactly, so first response's quadratic coefficient is A2.
    coeff = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m, m*m]), response, rcond=None)[0]
    c = (dw*delta+coupling*db)/gap**2
    expected = np.array([-c*mii/mi, c*mi/mii])
    return dict(computed=coeff[2].tolist(), formula=expected.tolist(), published=published,
                max_formula_error=float(np.max(abs(coeff[2]-expected))))


@pytest.mark.parametrize('name', PARALLEL_CASES)
def test_watson_1988_published_parallel_bands(name):
    r = watson_1988_parallel(name)
    np.testing.assert_allclose(r['computed'], r['formula'], atol=3e-13, rtol=0)
    np.testing.assert_allclose(r['computed'], r['published'], atol=6e-9, rtol=0)


def watson_1988_perpendicular():
    dw, coupling, offset = -7.7804, 51.2397, -.1116
    db, delta, q, dt = -2.6297e-3, 2.5098e-4, 6.1685e-4, -9.768e-6
    moments = np.array([.1224, .1308, .1784])
    gap, u2 = fermi_basis(dw, coupling)
    u = np.eye(3); u[:2, :2] = u2
    h0 = np.array([[dw/2, coupling, 0], [coupling, -dw/2, 0], [0, 0, offset]])
    j = 5; a = j*(j+1); t = np.sqrt(a*(a-2))
    v = np.array([[db*a/2, -delta*a, 2*np.sqrt(2)*dt*t],
                  [-delta*a, -db*a/2, q*t], [2*np.sqrt(2)*dt*t, q*t, 0]])
    # Recover the full eigenvector derivative numerically, then project the
    # independent l=0/l=2 dipole channels. Eq.56 is the high-J angular limit.
    c = (dw*delta+coupling*db)/gap**2
    cs, sn = u2[0, 0], u2[1, 0]
    c13 = (sn*q+2*np.sqrt(2)*cs*dt)/(offset-gap/2)
    c23 = (cs*q-2*np.sqrt(2)*sn*dt)/(offset+gap/2)
    computed = []
    for sign in (1., -1.):  # Q, PR: d(l=2)/d(l=0) tends to +1,-1
        dip = u@(moments*np.array([1., 1., sign]))
        # Divide each pair's response by its known independent angular factor
        # a or sqrt[a(a-2)], not by a high-J approximation at finite j.
        resp = numerical_response(h0, v, u, dip, moments*np.array([1., 1., sign]))
        # finite-j response=a*F + t*L. Remove F numerically using q=dt=0.
        vf = v.copy(); vf[:2, 2] = 0; vf[2, :2] = 0
        rf = numerical_response(h0, vf, u, dip, moments*np.array([1., 1., sign]))
        computed.append(rf/a+(resp-rf)/t)
    expected = [[-c*moments[1]/moments[0]-c13*moments[2]/moments[0],
                  c*moments[0]/moments[1]-c23*moments[2]/moments[1],
                  (c13*moments[0]+c23*moments[1])/moments[2]],
                [-c*moments[1]/moments[0]+c13*moments[2]/moments[0],
                  c*moments[0]/moments[1]+c23*moments[2]/moments[1],
                 -(c13*moments[0]+c23*moments[1])/moments[2]]]
    return dict(computed=np.array(computed).T.tolist(), formula=np.array(expected).T.tolist(),
                published=(1e-5*np.array([[2.610, .156], [-2.380, -.042], [.051, -.051]])).tolist())


def test_watson_1988_published_perpendicular_bands():
    r = watson_1988_perpendicular()
    np.testing.assert_allclose(r['computed'], r['formula'], atol=3e-12, rtol=0)
    np.testing.assert_allclose(r['computed'], r['published'], atol=7e-9, rtol=0)


def watson_1992_parallel():
    # Independent Cartesian Eq.30 operator vs Eq.34/39 factorization.
    mu, theta, perp, zz, cross = .7, .002, -.0003, .0008, .00017
    jl = []; ju = []; kl = []; ku = []; amplitudes = []; expected = []
    for j in range(2, 6):
        for upper in (j-1, j, j+1):
            al = np.array(angular_momentum_operators(j)); au = np.array(angular_momentum_operators(upper))
            phi = body_fixed_direction_cosines(j, upper)
            ds = []
            for a in (al, au):
                z, x, y = a
                ds.append((mu*np.eye(len(z))+perp*(x@x+y@y)+zz*z@z,
                           -1j*theta*y+cross*(x@z+z@x),
                           1j*theta*x+cross*(y@z+z@y)))
            direct = sum((ds[0][i]@phi[i]+phi[i]@ds[1][i])/2 for i in range(3))
            for k in range(-min(j, upper), min(j, upper)+1):
                ref = phi[0, j+k, upper+k]
                if abs(ref) < 1e-12:
                    continue
                m = (upper*(upper+1)-j*(j+1))/2; bar = (upper*(upper+1)+j*(j+1))/2
                expected.append(mu-theta*m+perp*(bar-k*k)+zz*k*k+2*cross*(bar-k*k-.5-m*m))
                amplitudes.append(direct[j+k, upper+k]/ref)
                jl.append(j); ju.append(upper); kl.append(k); ku.append(k)
    band = mu-cross
    fit = fit_fundamental_herman_wallis(jl, ju, np.array(amplitudes)/band,
        lower_K=kl, upper_K=ku, kind='symmetric_parallel', maximum_residual=1e-12)
    formula = np.array([-theta, perp+2*cross, perp, zz-perp-2*cross])/band
    return dict(max_operator_error=float(np.max(abs(np.array(amplitudes)-expected))),
                computed=fit.coefficients.tolist(), formula=formula.tolist(),
                line_count=len(jl), max_fit_residual=fit.maximum_amplitude_residual)


def test_watson_1992_cartesian_factorization():
    r = watson_1992_parallel()
    assert r['max_operator_error'] < 2e-14
    np.testing.assert_allclose(r['computed'], r['formula'], atol=2e-14, rtol=0)


def test_hw_projection_preserves_band_moment_and_higher_powers():
    j = np.repeat(np.arange(1, 7), 2); u = j+np.tile([-1, 1], 6)
    m = (u*(u+1)-j*(j+1))/2
    coeff = np.array([.003, -.0002, 4e-6, -1e-7]); band = .2*np.exp(.73j)
    amp = band*(1+sum(c*m**(i+1) for i, c in enumerate(coeff)))
    r = project_linear_parallel_hw(j, u, amp)
    assert r.band_moment == pytest.approx(band, abs=1e-14)
    np.testing.assert_allclose(r.coefficients, coeff, atol=1e-14)
    with pytest.raises(ValueError, match='tolerance'):
        project_linear_parallel_hw(j, u, amp+1e-4*m**5)


def watson_1987_a2_electrical():
    # Isolate the first term in Eq.70 with the Watson linear-stretch metric.
    # w1 and B are controlled, explicitly declared; mu13/mu3 use paper p438.
    w = np.array([1300., 2400.]); B = .4
    mu3, mu13 = .473, -.0186
    r1 = -w[0]*(2*B/w[0])**1.5
    metric1 = np.zeros((3, 3, 2)); metric1[:, :, 0] = np.eye(3)*2*r1
    d1 = np.zeros((3, 2)); d1[0, 1] = mu3
    d2 = np.zeros((3, 2, 2)); d2[0, 0, 1] = d2[0, 1, 0] = mu13
    field = harmonic_fundamental_field(w, (np.zeros(3), d1, d2),
        (np.eye(3)*2*B, metric1), coordinate_id='Watson Eq70 controlled stretch',
        provenance='isolated electrical A2 contribution; no Coriolis or alpha term')
    jl = []; ju = []; reduced = []
    for j in range(1, 5):
        for u in (j-1, j+1):
            result = fundamental_dipole_orders(field, 1, np.array(angular_momentum_operators(j)),
                np.array(angular_momentum_operators(u)), body_fixed_direction_cosines(j, u))
            jl.append(j); ju.append(u)
            reduced.append(result.first[j, u]/result.zeroth[j, u])
    m = (np.array(ju)*(np.array(ju)+1)-np.array(jl)*(np.array(jl)+1))/2
    coeff = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m, m*m]), reduced, rcond=None)[0]
    expected = (2*B/w[0])**1.5*mu13/mu3
    return dict(computed=float(coeff[2].real), expected=float(expected),
                max_residual=float(np.max(abs(np.column_stack([np.ones(len(m)), m, m*m])@coeff-reduced))))


def test_watson_1987_electrical_a2_term():
    r = watson_1987_a2_electrical()
    assert r['computed'] == pytest.approx(r['expected'], abs=1e-18)
    assert r['max_residual'] < 1e-18


def watson_1987_a2_coriolis():
    # Eq.70's two mechanical terms, mu13=0. alpha33 is evaluated from
    # independent oscillator energy denominators, not from fitted intensities.
    # Capture the declared field through a shared builder below.
    field = watson_1987_field()
    B, ws, wt = .4, 2400., 700.
    alpha = -2*B*B*(3*ws*ws+wt*wt)/(ws*(ws*ws-wt*wt))
    jl = []; ju = []; response = []
    for j in range(1, 5):
        for u in (j-1, j+1):
            r = fundamental_dipole_orders(field, 2, np.array(angular_momentum_operators(j)),
                np.array(angular_momentum_operators(u)), body_fixed_direction_cosines(j, u))
            jl.append(j); ju.append(u)
            response.append((r.second[j, u]/r.zeroth[j, u]).real)
    m = (np.array(ju)*(np.array(ju)+1)-np.array(jl)*(np.array(jl)+1))/2
    coeff = np.polynomial.polynomial.polyfit(m, response, 2)
    expected = alpha/(2*ws)-8*B*B*wt*wt/(ws*ws-wt*wt)**2
    return dict(computed=float(coeff[2]), expected=float(expected), alpha33_cm=float(alpha))


def test_watson_1987_mechanical_a2_terms():
    r = watson_1987_a2_coriolis()
    assert r['computed'] == pytest.approx(r['expected'], abs=1e-18)
