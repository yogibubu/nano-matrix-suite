"""LOCK fundamental rovibrational E1 amplitudes and Watson H-W conventions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .native_rotor import angular_momentum_operators, dipole_transition_matrix


def leading_centrifugal_dipole(energies_cm, moments_debye,
                              rotational_vertices_cm, retained, *,
                              minimum_gap_cm=1.):
    """Return coefficients of J_a J_b D_p and D_p J_a J_b.

    The producer supplies V_ab = (1/2) sum_i G'[n+a,n+b,i] Q_i
    in the *assigned vibrational eigenbasis*, together with complete moments
    connecting the same virtual domain. Diagonal vertices do not mix states.
    Nonzero near-degenerate vertices are rejected: those states must instead
    enter an explicit coupled Hamiltonian. No denominator clipping is used.
    The rotational contribution to the resolvent is neglected at this leading
    order; centrifugal energies already present in a rotor are not added again.
    """
    E=np.asarray(energies_cm,float);mu=np.asarray(moments_debye,complex)
    V=np.asarray(rotational_vertices_cm,complex);P=np.asarray(retained,int)
    n=len(E)
    if (E.ndim!=1 or mu.shape!=(3,n,n) or V.shape!=(3,3,n,n)
            or P.ndim!=1 or not len(P) or len(set(P))!=len(P)
            or np.any(P<0) or np.any(P>=n) or minimum_gap_cm<=0
            or not all(np.all(np.isfinite(x)) for x in (E,mu,V))):
        raise ValueError('complete phase-consistent energies, dipoles, vertices and retained indices required')
    if (not np.allclose(mu,mu.conj().swapaxes(-1,-2),atol=1e-10)
            or not np.allclose(V,V.conj().swapaxes(-1,-2),atol=1e-10)
            or not np.allclose(V,V.swapaxes(0,1),atol=1e-10)):
        raise ValueError('Hermitian dipoles and symmetric Hermitian rotational vertices required')
    gaps=E[P,None]-E[None,:]
    diagonal=P[:,None]==np.arange(n)[None,:]
    numerator=V[:,:,P,:].copy()
    numerator[:,: ,diagonal]=0
    near=(abs(gaps)<minimum_gap_cm)&~diagonal
    if np.max(abs(numerator[:,:,near]),initial=0)>1e-12:
        raise ValueError('near-degenerate centrifugal vertex requires an explicit interacting space')
    inverse=np.zeros_like(gaps)
    np.divide(1.,gaps,out=inverse,where=~diagonal&~near)
    mixing=numerator*inverse[None,None,:,:]
    left=np.einsum('abuk,pkv->pabuv',mixing,mu[:,:,P],optimize=True)
    right=left.conj().swapaxes(-1,-2)
    report=dict(model='leading linear-rotational-metric centrifugal contact dipole',
        virtual_states=n,retained_states=len(P),minimum_gap_cm=minimum_gap_cm,
        maximum_mixing_coefficient_per_J2=float(abs(mixing).max(initial=0)),
        maximum_coefficient_D=float(abs(left).max(initial=0)),
        includes_coriolis=False,includes_quadratic_metric=False,
        rotational_energy_in_resolvent=False,empirical_intensity_fit=False)
    return left,right,report


def herman_wallis_operator(left, right, jl, ju, representation):
    """Assemble the body-fixed correction with both endpoint rotors."""
    from .native_rotor import angular_momentum_operators,dipole_transition_matrix
    L=np.asarray(left,complex);R=np.asarray(right,complex)
    if L.shape!=R.shape or L.ndim!=5 or L.shape[:3]!=(3,3,3) or L.shape[-1]!=L.shape[-2]:
        raise ValueError('matched p,a,b,v,v effective dipole coefficients required')
    def axes(J):
        # The native API returns the physical a,b,c axes for this representation.
        return angular_momentum_operators(J,representation)
    low,up=axes(jl),axes(ju)
    result=np.zeros((L.shape[-1]*(2*jl+1),L.shape[-1]*(2*ju+1)),complex)
    for p,axis in enumerate(('a','b','c')):
        D=dipole_transition_matrix(jl,ju,axis,representation)
        for a in range(3):
            for b in range(3):
                if np.any(L[p,a,b]):result+=np.kron(L[p,a,b],low[a]@low[b]@D)
                if np.any(R[p,a,b]):result+=np.kron(R[p,a,b],D@up[a]@up[b])
    return result


WATSON_REFERENCES = (
    "10.1016/0022-2852(87)90108-1", "10.1016/0022-2852(88)90342-6",
    "10.1016/0022-2852(92)90470-9")


def body_fixed_direction_cosines(lower_J, upper_J, representation="Ir"):
    """Reduced E1 matrices in the gauge of LOCK's body angular matrices.

    The raw rotor dipole routine uses the conjugate spherical-vector gauge.
    Its conjugate is required when composing dipoles with J in HW. In a right
    axis family these satisfy J_l[a] Phi[b]-Phi[b] J_u[a]=-i eps[a,b,c] Phi[c]
    (Watson 1992, Eq. 11). Left families reverse the handedness of both sets.
    No changes to the pure rigid-rotor intensity convention are made here.
    """
    result = np.array([dipole_transition_matrix(lower_J, upper_J, a, representation).conj()
                       for a in ("a", "b", "c")])
    result.setflags(write=False)
    return result
_FEATURES = {
    "linear_parallel": ("A1", "A2PR"),
    "linear_perpendicular": ("A1", "A2PR", "A2Q"),
    "symmetric_parallel": ("AJ", "AJJQ", "AJJPR", "AKK"),
    "symmetric_perpendicular": ("AJ", "AK", "AJJQ", "AJJPR", "AKK", "AJK"),
}


def watson_features(lower_J, upper_J, *, kind="linear_parallel", lower_K=None, upper_K=None):
    """Amplitude features; F_HW=|1+X A|^2, never 1+X A by itself.

    mJ=[J'(J'+1)-J''(J''+1)]/2, mK=(K'^2-K''^2)/2.
    Symmetric-top features follow Watson (1992), including the
    Jbar(Jbar+1)-mJ^2 expression (mean J(J+1), not mean J).
    For a linear perpendicular band, the Q correction is A2Q J''(J''+1).
    Asymmetric tops use the full effective dipole operator, not K proxies.
    """
    if kind not in _FEATURES:
        raise ValueError("choose a supported linear/symmetric-top Watson convention; asymmetric tops require operator matrices")
    jl, ju = np.broadcast_arrays(np.asarray(lower_J, float), np.asarray(upper_J, float))
    if (not np.all(np.isfinite(jl)) or not np.all(np.isfinite(ju))
            or np.any(jl < 0) or np.any(ju < 0) or np.any(jl != np.floor(jl)) or np.any(ju != np.floor(ju))
            or np.any(abs(ju-jl) > 1) or np.any((jl == 0) & (ju == 0))):
        raise ValueError("allowed integer E1 J values required, excluding 0 to 0")
    m = (ju*(ju+1)-jl*(jl+1))/2
    if kind == "linear_parallel" and np.any(m == 0):
        raise ValueError("a linear parallel fundamental has no Q branch")
    features = {"A1": m, "A2PR": m*m, "A2Q": (m == 0)*jl*(jl+1)}
    if kind.startswith("symmetric"):
        if lower_K is None or upper_K is None:
            raise ValueError("explicit lower/upper K values required for symmetric tops")
        kl, ku, _ = np.broadcast_arrays(np.asarray(lower_K, float), np.asarray(upper_K, float), jl)
        if (not np.all(np.isfinite(kl)) or not np.all(np.isfinite(ku))
                or np.any(abs(kl) > jl) or np.any(abs(ku) > ju)
                or np.any(kl != np.floor(kl)) or np.any(ku != np.floor(ku))):
            raise ValueError("integer K values must satisfy |K| <= J")
        dk = abs(ku-kl)
        if np.any(dk != (0 if kind.endswith("_parallel") else 1)):
            raise ValueError("K selection rule disagrees with the requested band type")
        mk = (ku*ku-kl*kl)/2
        features.update(AJ=m, AK=mk, AJJQ=(ju*(ju+1)+jl*(jl+1))/2-m*m,
                        AJJPR=m*m, AKK=(ku*ku+kl*kl)/2, AJK=m*mk)
    names = _FEATURES[kind]
    return names, np.stack([features[name] for name in names], axis=-1)


@dataclass(frozen=True)
class FundamentalHermanWallisFit:
    kind: str
    names: tuple[str, ...]
    coefficients: np.ndarray
    maximum_amplitude_residual: float
    rms_amplitude_residual: float
    scaled_condition_number: float
    line_count: int

    def factor(self, lower_J, upper_J, *, lower_K=None, upper_K=None):
        _, x = watson_features(lower_J, upper_J, kind=self.kind, lower_K=lower_K, upper_K=upper_K)
        return np.abs(1 + x @ self.coefficients)**2

    def to_dict(self):
        return dict(schema="matrix.lock.fundamental_herman_wallis.v1", kind=self.kind,
                    convention="F_HW=abs(1+X*A)**2; signed amplitude ratios; intercept fixed at 1",
                    coefficient_units="dimensionless",
                    coefficients=dict(zip(self.names, self.coefficients.tolist())),
                    maximum_amplitude_residual=self.maximum_amplitude_residual,
                    rms_amplitude_residual=self.rms_amplitude_residual,
                    scaled_condition_number=self.scaled_condition_number,
                    line_count=self.line_count, references=list(WATSON_REFERENCES))


def fit_fundamental_herman_wallis(lower_J, upper_J, amplitude_ratio, *, kind="linear_parallel",
                                 lower_K=None, upper_K=None, amplitude_sigma=None,
                                 maximum_residual=1e-6, maximum_condition=1e10):
    """Fit phase-preserving amplitude ratios, rejecting unresolved conventions.

    Ratios are dressed/rotationless REDUCED amplitudes in the same eigenvector
    gauge. Never take sqrt(intensity): that loses signs. SVD-scaled columns
    prevent high-J terms from hiding rank deficiency. A nonquadratic band is
    rejected at the caller's explicit residual tolerance, not silently fitted.
    The input band must already be identified as a fundamental by its owner.
    """
    if (not np.isfinite(maximum_residual) or maximum_residual < 0
            or not np.isfinite(maximum_condition) or maximum_condition < 1):
        raise ValueError("finite residual and condition budgets required")
    names, x = watson_features(lower_J, upper_J, kind=kind, lower_K=lower_K, upper_K=upper_K)
    y = np.asarray(amplitude_ratio, complex)
    if (x.ndim != 2 or y.shape != (len(x),) or not np.all(np.isfinite(y))
            or np.any(abs(y.imag) > 1e-10 * np.maximum(1., abs(y.real)))):
        raise ValueError("one finite real, signed amplitude ratio per line in a common phase gauge required")
    sigma = np.ones(len(x)) if amplitude_sigma is None else np.asarray(amplitude_sigma, float)
    if sigma.shape != y.shape or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("positive finite amplitude standard deviations required")
    a = x / sigma[:, None]; b = (y.real-1) / sigma
    scale = np.linalg.norm(a, axis=0)
    if len(x) < len(names) or np.any(scale == 0):
        raise ValueError("insufficient branch/K coverage to identify all requested coefficients")
    coefficients, _, rank, singular = np.linalg.lstsq(a/scale, b, rcond=None)
    condition = float(singular[0]/singular[-1]) if singular[-1] else float("inf")
    if rank != len(names) or condition > maximum_condition:
        raise ValueError("Watson coefficient system is rank deficient or ill conditioned")
    coefficients = coefficients/scale
    residual = 1+x@coefficients-y.real
    maximum = float(np.max(abs(residual)))
    if maximum > maximum_residual:
        raise ValueError(f"quadratic Watson form fails amplitude tolerance: {maximum:.6g} > {maximum_residual:.6g}")
    coefficients.setflags(write=False)
    return FundamentalHermanWallisFit(kind, names, coefficients, maximum,
                                      float(np.sqrt(np.mean(residual**2))), condition, len(x))


def fundamental_rovibrational_lines(field, mode, *, j_values, representation="Ir",
                                    gap_tolerance_cm=.01, maximum_first_order_mixing=.2,
                                    maximum_bytes=256*1024**2, minimum_reference_strength=1e-24):
    """Generate P/Q/R ground-to-fundamental lines from a TRINITY field.

    Signed ratios use the SAME eigenvectors for the reference and dressed
    amplitudes. Strengths are debye^2 with native LOCK Hönl--London factors,
    without Boltzmann, frequency, or partition-function multipliers.
    ``strength_second_order_D2`` truncates the square consistently at order 2;
    ``line_strength_D2`` squares the effective moment as in Watson's F_HW.
    No normalized ratio is reported for a forbidden/vanishing reference.
    """
    from matrix_trinity.herman_wallis import fundamental_dipole_orders
    js = tuple(j_values)
    if (not js or any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) or j < 0 for j in js)
            or not np.isfinite(minimum_reference_strength) or minimum_reference_strength <= 0):
        raise ValueError("nonnegative integer J values and a positive reference-strength floor required")
    js = tuple(sorted(set(js)))
    rows = []
    for jl in js:
        for ju in js:
            if abs(ju-jl) > 1 or jl == ju == 0:
                continue
            angular_l = angular_momentum_operators(jl, representation)
            angular_u = angular_momentum_operators(ju, representation)
            cosines = body_fixed_direction_cosines(jl, ju, representation)
            result = fundamental_dipole_orders(field, mode, angular_l, angular_u, cosines,
                gap_tolerance_cm=gap_tolerance_cm, maximum_first_order_mixing=maximum_first_order_mixing,
                maximum_bytes=maximum_bytes)
            el, vl = np.linalg.eigh(result.lower_hamiltonian_cm)
            eu, vu = np.linalg.eigh(result.upper_hamiltonian_cm)
            orders = tuple(vl.conj().T @ value @ vu for value in (result.zeroth, result.first, result.second))
            a0, a1, a2 = orders; full = a0+a1+a2
            for il, energy_l in enumerate(el):
                for iu, energy_u in enumerate(eu):
                    if energy_u <= energy_l:
                        continue
                    strength = float(abs(full[il, iu])**2)
                    reference = float(abs(a0[il, iu])**2)
                    if max(strength, reference) < minimum_reference_strength:
                        continue
                    ratio = complex(full[il, iu]/a0[il, iu]) if reference >= minimum_reference_strength else None
                    rows.append(dict(mode=int(mode), lower_J=jl, upper_J=ju,
                        lower_level=il, upper_level=iu, branch="P" if ju < jl else "R" if ju > jl else "Q",
                        frequency_cm=float(energy_u-energy_l), line_strength_D2=strength,
                        reference_strength_D2=reference, amplitude_ratio=ratio,
                        strength_second_order_D2=float(reference+2*np.real(a0[il, iu].conjugate()*(a1[il, iu]+a2[il, iu]))+abs(a1[il, iu])**2),
                        maximum_first_order_mixing=result.maximum_first_order_mixing))
    return rows


@dataclass(frozen=True)
class LinearParallelHWProjection:
    band_moment: complex
    coefficients: np.ndarray
    maximum_amplitude_residual: float
    scaled_condition_number: float
    line_count: int

    def factor(self, lower_J, upper_J, *, degree=2):
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or not 1 <= degree <= len(self.coefficients):
            raise ValueError("retained HW polynomial degree outside the projection")
        _, features = watson_features(lower_J, upper_J, kind="linear_parallel")
        m = features[..., 0]
        return abs(1+sum(self.coefficients[k-1]*m**k for k in range(1, degree+1)))**2

    def to_dict(self):
        def c(value):
            return dict(real=float(np.real(value)), imag=float(np.imag(value)))
        return dict(schema="matrix.lock.linear_parallel_hw_projection.v1",
                    band_moment=c(self.band_moment),
                    coefficients={f"A{i+1}": c(v) for i, v in enumerate(self.coefficients)},
                    convention="signed reduced amplitude; free band moment; powers above m^2 retained before extracting A1/A2",
                    maximum_amplitude_residual=self.maximum_amplitude_residual,
                    scaled_condition_number=self.scaled_condition_number,
                    line_count=self.line_count, references=list(WATSON_REFERENCES))


def project_linear_parallel_hw(lower_J, upper_J, reduced_amplitudes, *, degree=4,
                               maximum_residual=1e-8, maximum_condition=1e10,
                               minimum_band_moment=1e-14):
    """Extract A1/A2 without folding m^3/m^4 into a quadratic fit.

    Amplitudes must have their signed Hönl--London amplitude removed in a
    common gauge. A free constant determines the effective band moment.
    Degree four is exact for the corresponding two-insertion angular
    polynomial, not for arbitrary unexpanded rotational denominators.
    Extra samples check the assumed degree; a failed degree is rejected.
    """
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or not 2 <= degree <= 4:
        raise ValueError("integer angular degree 2, 3 or 4 required")
    if (not np.isfinite(maximum_residual) or maximum_residual < 0
            or not np.isfinite(maximum_condition) or maximum_condition < 1
            or not np.isfinite(minimum_band_moment) or minimum_band_moment <= 0):
        raise ValueError("finite projection tolerances required")
    _, features = watson_features(lower_J, upper_J, kind="linear_parallel")
    if features.ndim != 2:
        raise ValueError("one-dimensional line arrays required")
    m = features[:, 0]
    y = np.asarray(reduced_amplitudes, complex)
    if (y.shape != m.shape or not np.all(np.isfinite(y)) or len(m) < degree+2
            or not np.any(m < 0) or not np.any(m > 0)):
        raise ValueError("finite signed P and R amplitudes and an extra degree-check sample required")
    x = np.column_stack([m**k for k in range(degree+1)])
    scale = np.linalg.norm(x, axis=0)
    a, _, rank, singular = np.linalg.lstsq(x/scale, y, rcond=None)
    condition = float(singular[0]/singular[-1]) if singular[-1] else float("inf")
    if rank != degree+1 or condition > maximum_condition:
        raise ValueError("angular HW projection is rank deficient or ill conditioned")
    a = a/scale
    residual = float(np.max(abs(x@a-y)))
    if residual > maximum_residual:
        raise ValueError("HW angular polynomial fails the requested amplitude tolerance")
    if abs(a[0]) < minimum_band_moment:
        raise ValueError("vanishing band moment cannot normalize HW coefficients")
    coefficients = a[1:]/a[0]; coefficients.setflags(write=False)
    return LinearParallelHWProjection(complex(a[0]), coefficients, residual, condition, len(m))


def h31_coupling_matrix(contact, occupations, J, *, stage="retained", representation="Ir",
                        maximum_bytes=256*1024**2):
    """A single H31 term, not a complete or automatically dressed Hamiltonian.

    stage is bare, pre_elimination or retained. In particular this result is
    never automatically added to a Taylor Hamiltonian or contracted field.
    """
    from matrix_trinity.normal_rovib import H31ContactResult, contract_normal_operators
    if not isinstance(contact, H31ContactResult):
        raise TypeError("a TRINITY H31ContactResult with an explicit stage required")
    names = {"bare": "bare", "pre_elimination": "pre_elimination", "retained": "retained"}
    if stage not in names:
        raise ValueError("H31 stage must be bare, pre_elimination or retained")
    a = np.asarray(angular_momentum_operators(J, representation))
    n = len(occupations); nr = a.shape[1]
    if 16*(n*nr)**2 > maximum_bytes:
        raise MemoryError("H31 rotor block exceeds working-set budget")
    c = contract_normal_operators(getattr(contact, names[stage]), occupations, maximum_bytes=maximum_bytes)
    result = np.einsum("aij,akl->ikjl", c, a).reshape(n*nr, n*nr)
    if not np.allclose(result, result.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError("contracted H31 block is not Hermitian")
    result.setflags(write=False)
    return result


def fundamental_taylor_rovibrational_lines(operators, mode, *, j_values, representation="Ir",
                                           minimum_reference_strength=1e-24, **budgets):
    """LOCK lines from the bare normal-coordinate Taylor pathway.

    Uses C31_bare plus the other H2 terms; effective H31 is not inserted a
    second time. The underlying API rejects coupled vibrational resonances.
    """
    from matrix_trinity.normal_hw import fundamental_taylor_dipole_orders
    js = tuple(j_values)
    if (not js or any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)) or j < 0 for j in js)
            or not np.isfinite(minimum_reference_strength) or minimum_reference_strength <= 0):
        raise ValueError("integer nonnegative J values and a positive strength floor required")
    js = tuple(sorted(set(js))); rows = []
    for jl in js:
        for ju in js:
            if abs(ju-jl) > 1 or jl == ju == 0:
                continue
            result = fundamental_taylor_dipole_orders(operators, mode,
                np.asarray(angular_momentum_operators(jl, representation)),
                np.asarray(angular_momentum_operators(ju, representation)),
                body_fixed_direction_cosines(jl, ju, representation),
                **budgets)
            el, vl = np.linalg.eigh(result.lower_hamiltonian_cm)
            eu, vu = np.linalg.eigh(result.upper_hamiltonian_cm)
            a0, a1, a2 = (vl.conj().T@a@vu for a in (result.zeroth, result.first, result.second))
            full = a0+a1+a2
            for il, low in enumerate(el):
                for iu, high in enumerate(eu):
                    strength = float(abs(full[il, iu])**2)
                    reference = float(abs(a0[il, iu])**2)
                    if high <= low or max(strength, reference) < minimum_reference_strength:
                        continue
                    rows.append(dict(mode=int(mode), lower_J=jl, upper_J=ju,
                        lower_level=il, upper_level=iu, branch="P" if ju < jl else "R" if ju > jl else "Q",
                        frequency_cm=float(high-low), line_strength_D2=strength,
                        reference_strength_D2=reference, amplitude_debye=complex(full[il, iu]),
                        amplitude_ratio=complex(full[il, iu]/a0[il, iu]) if reference >= minimum_reference_strength else None,
                        strength_second_order_D2=float(reference+2*np.real(a0[il, iu].conjugate()*(a1[il, iu]+a2[il, iu]))+abs(a1[il, iu])**2),
                        expansion=result.expansion, coordinate_kind=result.coordinate_kind,
                        maximum_first_order_mixing=result.maximum_first_order_mixing,
                        maximum_second_order_mixing=result.maximum_second_order_mixing,
                        basis_count=result.basis_count))
    return rows
