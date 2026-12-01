"""Finite radial refit retaining the original ZAFF long-range functions.

The prior is the resident analytic ZAFF evaluator (including electrostatics,
induction/dispersion and switches). Only exponentially decaying corrections
are fitted, so existing inverse-power asymptotes remain unchanged. Angular
features are supplied by the prior's physical orientation representation.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


@dataclass(frozen=True)
class BoundedRadialHybrid:
    """Smooth bounded mixing fraction with a unique radial and asymptotic value.

    Bernstein coefficients in [0,1] act on z=R0/(R+R0), so the fraction is
    bounded for every R>0 without clipping or facet-dependent prescriptions.
    """
    coefficients: tuple[float, ...]
    scale_angstrom: float
    provenance: str

    def __post_init__(self):
        if (len(self.coefficients) < 2 or not self.provenance
                or not np.all(np.isfinite(self.coefficients))
                or np.any(np.asarray(self.coefficients) < 0)
                or np.any(np.asarray(self.coefficients) > 1)
                or not np.isfinite(self.scale_angstrom) or self.scale_angstrom <= 0):
            raise ValueError('bounded coefficients, positive radial scale and provenance required')

    def jets(self, radii_angstrom):
        from scipy.special import comb
        r = np.asarray(radii_angstrom, float)
        if not np.all(np.isfinite(r)) or np.any(r <= 0):
            raise ValueError('positive finite reference distances required')
        z = self.scale_angstrom/(r+self.scale_angstrom)
        def bernstein(c):
            n = len(c)-1
            return sum(comb(n, i)*v*z**i*(1-z)**(n-i) for i, v in enumerate(c))
        c = np.asarray(self.coefficients); n = len(c)-1
        first = bernstein(n*np.diff(c))
        second = bernstein(n*(n-1)*np.diff(c, n=2)) if n > 1 else np.zeros_like(z)
        dz = -self.scale_angstrom/(r+self.scale_angstrom)**2
        ddz = 2*self.scale_angstrom/(r+self.scale_angstrom)**3
        return np.stack([bernstein(c), first*dz, second*dz**2+first*ddz], axis=-1)


def fit_bounded_radial_hybrid(radii_angstrom, pdft_interaction_hartree,
                             casscf_interaction_hartree, reference_hartree, *,
                             provenance, degree=2, scale_angstrom=None):
    """Calibrate a finite electronic set; no claim of independent validation.

    A remaining radial residual is retained explicitly rather than allowing
    an unphysical fraction outside [0,1] to manufacture exact agreement.
    """
    from scipy.optimize import lsq_linear
    from scipy.special import comb
    r, e0, e1, target = [np.asarray(v, float) for v in
        (radii_angstrom, pdft_interaction_hartree, casscf_interaction_hartree, reference_hartree)]
    if (r.ndim != 1 or len(r) < degree+1 or not 1 <= degree <= 4
            or any(v.shape != r.shape for v in (e0, e1, target))
            or not all(np.all(np.isfinite(v)) for v in (r, e0, e1, target))
            or np.any(r <= 0) or np.any(np.diff(r) <= 0)):
        raise ValueError('finite ordered radial endpoint and reference energies required')
    scale = float(np.median(r) if scale_angstrom is None else scale_angstrom)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('positive finite radial calibration scale required')
    z = scale/(r+scale)
    b = np.array([comb(degree, i)*z**i*(1-z)**(degree-i) for i in range(degree+1)]).T
    matrix = b*(e1-e0)[:, None]
    if np.linalg.matrix_rank(matrix) != degree+1:
        raise ValueError('radial electronic endpoints do not identify the hybrid coefficients')
    # Keep the numerical criterion invariant when Hartree-sized interactions
    # are small; the fraction itself remains dimensionless and bounded.
    energy_scale = float(np.linalg.norm(matrix))
    solution = lsq_linear(matrix/energy_scale, (target-e0)/energy_scale, bounds=(0., 1.), tol=1e-12)
    if not solution.success:
        raise ValueError('bounded electronic calibration failed')
    model = BoundedRadialHybrid(tuple(solution.x), scale, provenance)
    fraction = model.jets(r)[:, 0]; residual = target-e0-fraction*(e1-e0)
    return model, dict(fractions=fraction.tolist(), residual_hartree=residual.tolist(),
        maximum_abs_radial_residual_hartree=float(max(abs(residual))),
        scaled_condition=float(np.linalg.cond(matrix/np.linalg.norm(matrix, axis=0))),
        role='calibration data, not an independent accuracy test',
        residual_policy='explicit high-level radial replacement, applied once')


def fit_interfragment_inverse_powers(geometries_angstrom, residual_hartree, *,
        pairs, pair_groups, validation_indices, provenance,
        observation_weights=None, tolerance_hartree=1.e-4,
        reference_distance_angstrom=3., powers=(4,6,10,12),
        coefficient_signs=(-1,-1,1,1), regularization=0.,
        residual_gradients_hartree_per_bohr=None, gradient_weight_bohr=1.,
        gradient_tolerance_hartree_per_bohr=1.e-4, gradient_directions=None):
    """Fit a declared signed inverse-power expansion, excluding validation rows.

    Fragment identities/pair equivalences come from ORACLE. Targets have the
    complete intramolecular prior subtracted already; the fit adds no charges
    and no reference-energy offset. Signs -1/+1 constrain a coefficient; zero
    leaves intermediate coefficients free. Constrain the leading attraction
    and highest repulsion while allowing their finite-range interpolation.
    Ridge regularization acts on column-scaled coefficients and is fixed
    before validation, never chosen using held-out residuals.
    Positive observation weights are fixed before fitting, not learned from
    held-out errors. Qualification covers only the declared sampled domain.
    Optional Cartesian gradients have the identical intramolecular prior
    removed. A declared length multiplies force rows into energy units; every
    row from a held-out configuration is excluded, including its gradients.
    For explicitly rigid data, orthonormal Cartesian tangent rows can select
    the physical constrained derivatives. Orthogonal force components remain
    reported and are not qualified by a constrained fit.
    """
    from scipy.optimize import lsq_linear
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    xyz, target = np.asarray(geometries_angstrom, float), np.asarray(residual_hartree, float)
    groups = tuple(pair_groups); held = np.asarray(validation_indices)
    signs = np.asarray(coefficient_signs, float)
    if (signs.shape != (len(powers),) or not np.all(np.isin(signs, (-1,0,1)))
            or not np.isfinite(regularization) or regularization < 0):
        raise ValueError('one sign per radial power and nonnegative finite regularization required')
    if not groups:
        raise ValueError('nonempty ORACLE pair groups required')
    template = InterfragmentInversePower(tuple(map(tuple, pairs)), groups,
        np.zeros((max(groups)+1, len(powers))), powers=tuple(powers), reference_distance_angstrom=reference_distance_angstrom,
        provenance=provenance)
    design = template.design(xyz)
    weights = np.ones(len(xyz)) if observation_weights is None else np.asarray(observation_weights, float)
    if (target.shape != (len(xyz),) or weights.shape != target.shape
            or not np.all(np.isfinite(target)) or not np.all(np.isfinite(weights)) or np.any(weights <= 0)
            or held.ndim != 1 or held.dtype.kind not in 'iu' or not len(held)
            or np.any(held < 0) or np.any(held >= len(xyz)) or len(set(held)) != len(held)
            or not np.isfinite(tolerance_hartree) or tolerance_hartree <= 0):
        raise ValueError('finite targets/positive weights and distinct held-out indices required')
    train = np.ones(len(xyz), bool); train[held] = False
    signs = np.tile(signs, template.coefficients_hartree.shape[0])
    a = design[train]*weights[train, None]
    b = target[train]*weights[train]
    gradients = None
    if residual_gradients_hartree_per_bohr is not None:
        gradients = np.asarray(residual_gradients_hartree_per_bohr, float)
        if (gradients.shape not in ((len(xyz), xyz.shape[1]*3), xyz.shape)
                or not np.all(np.isfinite(gradients)) or not np.isfinite(gradient_weight_bohr)
                or gradient_weight_bohr <= 0 or not np.isfinite(gradient_tolerance_hartree_per_bohr)
                or gradient_tolerance_hartree_per_bohr <= 0):
            raise ValueError('finite Cartesian gradients, positive force weight and tolerance required')
        gradients = gradients.reshape(len(xyz), -1)
        force_design = template.gradient_design(xyz)
        full_gradients, full_force_design = gradients, force_design
        if gradient_directions is not None:
            directions = np.asarray(gradient_directions,float)
            if (directions.ndim != 3 or directions.shape[0] != len(xyz)
                    or directions.shape[2] != xyz.shape[1]*3 or not directions.shape[1]
                    or not np.all(np.isfinite(directions))
                    or not np.allclose(directions@directions.transpose(0,2,1),
                        np.eye(directions.shape[1]),atol=1e-10,rtol=0)):
                raise ValueError('matching orthonormal Cartesian tangent rows required')
            force_design = directions@force_design
            gradients = np.einsum('nij,nj->ni',directions,gradients)
        a = np.concatenate((a, (force_design[train]*weights[train, None, None]*gradient_weight_bohr).reshape(-1, a.shape[1])))
        b = np.r_[b, (gradients[train]*weights[train, None]*gradient_weight_bohr).ravel()]
    scale = np.linalg.norm(a, axis=0)
    if np.any(scale == 0) or np.linalg.matrix_rank(a/scale) < a.shape[1]:
        raise ValueError('training observations do not identify the physical pair basis')
    lower, upper = np.full(len(signs), -np.inf), np.full(len(signs), np.inf)
    lower[signs > 0] = 0.; upper[signs < 0] = 0.
    system, vector = a/scale, b
    if regularization:
        system = np.vstack((system, np.sqrt(regularization)*np.eye(len(signs))))
        vector = np.r_[vector, np.zeros(len(signs))]
    fit = lsq_linear(system, vector, bounds=(lower, upper), tol=1.e-12, max_iter=2000)
    if not fit.success:
        raise ValueError('positive inverse-power fit did not converge')
    coeff = fit.x/scale
    model = InterfragmentInversePower(template.pairs, groups,
        coeff.reshape(template.coefficients_hartree.shape), powers=template.powers,
        reference_distance_angstrom=reference_distance_angstrom, provenance=provenance)
    error = model(xyz)-target
    stats = lambda mask: dict(count=int(sum(mask)),
        rms_hartree=float(np.sqrt(np.mean(error[mask]**2))),
        maximum_abs_hartree=float(max(abs(error[mask]))))
    training, validation = stats(train), stats(~train)
    gradient_report = {}
    if gradients is not None:
        gradient_error = np.einsum('nij,j->ni', force_design, coeff)-gradients
        def gradient_stats(mask):
            return dict(rms_hartree_per_bohr=float(np.sqrt(np.mean(gradient_error[mask]**2))),
                        maximum_abs_hartree_per_bohr=float(np.max(abs(gradient_error[mask]))))
        gradient_report = dict(gradient_training=gradient_stats(train), gradient_validation=gradient_stats(~train),
                               gradient_weight_bohr=float(gradient_weight_bohr),
                               gradient_tolerance_hartree_per_bohr=float(gradient_tolerance_hartree_per_bohr))
        if gradient_directions is not None:
            full_error = np.einsum('nij,j->ni',full_force_design,coeff)-full_gradients
            gradient_report.update(gradient_scope='declared rigid tangent only',
                tangent_dimension=directions.shape[1],
                unqualified_full_gradient_validation_rms_hartree_per_bohr=float(np.sqrt(np.mean(full_error[~train]**2))))
    elif gradient_directions is not None:
        raise ValueError('gradient directions require acquired gradients')
    return model, dict(training=training, validation=validation,
        qualified=validation['maximum_abs_hartree'] <= tolerance_hartree and
            (gradients is None or gradient_report['gradient_validation']['maximum_abs_hartree_per_bohr'] <= gradient_tolerance_hartree_per_bohr),
        tolerance_hartree=float(tolerance_hartree),
        parameter_count=len(coeff), rank=int(np.linalg.matrix_rank(a/scale)),
        scaled_condition=float(np.linalg.cond(a/scale)),
        validation_indices=held.tolist(), provenance=provenance,
        electrostatic_pair_charges=False, energy_offset_fitted=False,
        qualification_scope='sampled geometries; no fitted source-rate targets',
        fixed_observation_weights=observation_weights is not None,
        powers=list(powers), coefficient_signs=list(coefficient_signs),
        regularization=float(regularization), **gradient_report)


def fit_contact_capture_energies(radii_angstrom, energies_cm, *, asymptote_cm,
        c3_cm_angstrom3, contact_parallel_offset, contact_perpendicular_squared,
        validation_indices, provenance, sample_budget=5, tolerance_cm=10.):
    """Finite exp/4/6 contact fit; held-out energies never enter optimization.

    The contact geometry is supplied from the frozen fragment translation.
    Only the training energies determine the exponent and positive amplitudes.
    Crisci et al., JCTC 2024, 20, 9435, DOI 10.1021/acs.jctc.4c01076
    motivates the contact inverse powers; the repulsive branch is an extension.
    """
    from scipy.optimize import lsq_linear, minimize_scalar, brentq
    from matrix_dvr.analytic_fit_policy import validate_sample_plan
    from matrix_zaff.radial import ContactCapturePotential
    r = np.asarray(radii_angstrom, float)
    e = np.asarray(energies_cm, float)
    held = np.asarray(validation_indices)
    validate_sample_plan(sample_count=len(r), sample_budget=sample_budget)
    if (r.ndim != 1 or e.shape != r.shape or len(r) < 5 or np.any(r <= 0)
            or np.any(np.diff(r) <= 0) or held.ndim != 1 or not len(held)
            or held.dtype.kind not in 'iu' or np.any(held < 0) or np.any(held >= len(r))
            or len(np.unique(held)) != len(held) or not provenance
            or contact_perpendicular_squared < 0 or tolerance_cm <= 0
            or not all(np.all(np.isfinite(v)) for v in
                       (r,e,[asymptote_cm,c3_cm_angstrom3,contact_parallel_offset,
                             contact_perpendicular_squared,tolerance_cm]))):
        raise ValueError('finite ordered samples, contact geometry and distinct held-out indices required')
    train = np.ones(len(r), bool); train[held] = False
    if train.sum() < 4:
        raise ValueError('four independent training energies required for exp/4/6 fit')
    d = np.sqrt((r+contact_parallel_offset)**2+contact_perpendicular_squared)
    if np.any(d <= 0):
        raise ValueError('positive contact distances required')
    d0 = float(min(d))
    prior = asymptote_cm+c3_cm_angstrom3/r**3

    def solve(a):
        x = np.column_stack((np.exp(-a*(d-d0)), -(d0/d)**4, -(d0/d)**6))
        scale = np.linalg.norm(x[train], axis=0)
        if np.any(scale == 0):
            raise ValueError('unidentified contact feature')
        f = lsq_linear(x[train]/scale, e[train]-prior[train], bounds=(0,np.inf),
                       tol=1e-13, max_iter=1000)
        if not f.success:
            raise ValueError('positive contact amplitude fit did not converge')
        c = f.x/scale
        err = x[train]@c+prior[train]-e[train]
        return float(err@err), c, float(np.linalg.cond(x[train]/scale))

    mesh = np.geomspace(.05,20.,129)
    k = min(range(len(mesh)), key=lambda i: solve(mesh[i])[0])
    f = minimize_scalar(lambda a: solve(a)[0],
        bounds=(mesh[max(0,k-1)],mesh[min(len(mesh)-1,k+1)]), method='bounded',
        options={'xatol':1e-12})
    if not f.success:
        raise ValueError('contact exponent search did not converge')
    cost,c,condition = solve(float(f.x))
    model = ContactCapturePotential(float(asymptote_cm),float(c3_cm_angstrom3),
        float(contact_parallel_offset),float(contact_perpendicular_squared),d0,
        float(min(r)),float(f.x),*map(float,c))
    err = np.array([model.derivatives(float(q)).energy for q in r])-e
    # Dense analytic shape inspection does not evaluate the source potential.
    mesh = np.geomspace(float(min(r)),max(float(max(r)),float(min(r))*1e4),4097)
    slopes = np.array([model.derivatives(float(q)).first for q in mesh])
    roots = [brentq(lambda q:model.derivatives(q).first,a,b)
             for a,b,ga,gb in zip(mesh[:-1],mesh[1:],slopes[:-1],slopes[1:]) if ga*gb < 0]
    minima = [q for q in roots if model.derivatives(q).second > 0]
    training_error = float(max(abs(err[train])))
    validation_error = float(max(abs(err[~train])))
    return model, dict(qualified=validation_error<=tolerance_cm and training_error<=tolerance_cm
        and len(minima)==1, training_error_cm=training_error,held_out_error_cm=validation_error,
        tolerance_cm=float(tolerance_cm),validation_indices=held.tolist(),
        training_cost=cost,scaled_design_condition=condition,stable_minimum_count=len(minima),
        stationary_radii_A=roots,minimum_radii_A=minima,
        model=model.to_dict(),provenance=provenance,new_source_evaluations=0,
        coefficient_selection='training energies only; fixed exponent search interval',
        contact_power_reference='10.1021/acs.jctc.4c01076',
        qualification_scope='fixed acquired radial profile and analytic shape check; no inner extrapolation')


def fixed_inverse_power_radii(minimum, maximum, *, power, count=5):
    """A priori radial nodes, equally spaced in R^-power; no adaptive acquisition."""
    if (not np.isfinite(minimum) or not np.isfinite(maximum) or not 0 < minimum < maximum
            or not np.isfinite(power) or power <= 0 or not isinstance(count,int) or not 3 <= count <= 5):
        raise ValueError("positive ordered bounds/power and three to five radial nodes required")
    return np.linspace(minimum**-power,maximum**-power,count)**(-1/power)


def crisci_reference_radii(covalent_radii_angstrom, vdw_radii_angstrom):
    """Five reference nodes from JCTC 2024, DOI 10.1021/acs.jctc.4c01076.

    Pair radii come from the declared ORACLE record. This is the published
    normalized-distance recipe (0, .2, .4, .6, 1), not uniform R^-4 spacing.
    Defines a finite plan only; never launches or expands electronic work.
    """
    covalent = np.asarray(covalent_radii_angstrom, float)
    vdw = np.asarray(vdw_radii_angstrom, float)
    if (covalent.shape != (2,) or vdw.shape != (2,)
            or not np.all(np.isfinite(covalent)) or not np.all(np.isfinite(vdw))
            or np.any(covalent <= 0) or np.any(vdw <= 0)):
        raise ValueError('two positive finite covalent and van der Waals radii required')
    minimum, maximum = 1.7*sum(covalent), 2.*sum(vdw)
    if minimum >= maximum:
        raise ValueError('reference radial interval must have positive width')
    return minimum + np.array([0., .2, .4, .6, 1.])*(maximum-minimum)


@dataclass(frozen=True)
class AnalyticCaptureRefit:
    prior: object
    exponents_per_angstrom: np.ndarray
    coefficients_cm: np.ndarray
    reference_radius_angstrom: float
    radial_domain_angstrom: tuple[float,float]
    provenance: str
    qualification: dict

    def batch_jets(self,radii_angstrom,angular_features):
        """Vectorized radial E/G/H, including the declared prior."""
        radii=np.asarray(radii_angstrom,float);features=np.asarray(angular_features,float)
        if (radii.ndim!=1 or features.shape!=(len(radii),self.coefficients_cm.shape[0])
                or np.any(radii<=0) or not np.all(np.isfinite(radii))
                or not np.all(np.isfinite(features))):
            raise ValueError('positive finite radii and matching feature rows required')
        prior=np.zeros((len(radii),3))if self.prior is _zero_radial_reference else np.array([self.prior(r,f)for r,f in zip(radii,features)])
        if prior.shape!=(len(radii),3) or not np.all(np.isfinite(prior)):
            raise ValueError('finite prior radial jets required')
        basis=np.exp(-np.outer(radii-self.reference_radius_angstrom,self.exponents_per_angstrom))
        amplitude=features@self.coefficients_cm
        return prior+np.column_stack([np.sum(amplitude*basis*(-self.exponents_per_angstrom)**k,axis=1)for k in range(3)])

    def jets(self,radius_angstrom,angular_features):
        """Energy and first/second radial derivatives, cm-1 and Angstrom units."""
        radius=float(radius_angstrom)
        features=np.asarray(angular_features,float)
        if (not np.isfinite(radius) or radius <= 0 or features.shape != (self.coefficients_cm.shape[0],)
                or not np.all(np.isfinite(features))):
            raise ValueError("positive radius and compatible finite angular features required")
        prior=np.asarray(self.prior(radius,features),float)
        if prior.shape != (3,) or not np.all(np.isfinite(prior)):
            raise ValueError("ZAFF prior must supply its finite radial two-jet")
        exponent=self.exponents_per_angstrom
        basis=np.exp(-exponent*(radius-self.reference_radius_angstrom))
        amplitude=features@self.coefficients_cm
        return prior+np.array([np.sum(amplitude*basis*(-exponent)**order) for order in range(3)])


def _zero_radial_reference(radius, features):
    return np.zeros(3)


def interpolate_capture_radial_residual(radii_angstrom, residual_hartree, *, provenance):
    """Interpolate an acquired reference in the existing decaying correction basis.

    This is an electronic calibration, never an independent validation. The
    correction is finite at R=0 and vanishes exponentially at separation, so
    it does not replace the declared long-range inverse-power coefficients.
    """
    r, target = np.asarray(radii_angstrom, float), np.asarray(residual_hartree, float)
    if (r.ndim != 1 or not 3 <= len(r) <= 5 or target.shape != r.shape
            or not np.all(np.isfinite(r)) or not np.all(np.isfinite(target))
            or np.any(r <= 0) or np.any(np.diff(r) <= 0) or not provenance):
        raise ValueError('three to five ordered acquired radial residuals required')
    exponent = np.arange(1, len(r)+1)/(r[-1]-r[0])
    design = np.exp(-np.outer(r-r[0], exponent))
    coefficients = np.linalg.solve(design, target*219474.6313705)
    report = dict(role='interpolating electronic calibration', independent_validation=False,
        sample_count=len(r), source=provenance, condition=float(np.linalg.cond(design)),
        maximum_closure_error_hartree=float(max(abs(design@coefficients/219474.6313705-target))),
        asymptote='prior inverse-power terms unchanged; residual vanishes exponentially')
    return AnalyticCaptureRefit(_zero_radial_reference, exponent, coefficients[None],
        float(r[0]), (float(r[0]), float(r[-1])), provenance, report)


def radial_reference_operators(reference_radii_angstrom,radii_angstrom):
    """Linear value/first-derivative maps of the declared radial calibration."""
    reference=np.asarray(reference_radii_angstrom,float);r=np.asarray(radii_angstrom,float)
    template=interpolate_capture_radial_residual(reference,np.zeros_like(reference),provenance='fixed radial operator')
    if r.ndim!=1 or np.any(r<=0) or not np.all(np.isfinite(r)):
        raise ValueError('positive finite evaluation radii required')
    exponent=template.exponents_per_angstrom
    matrix=np.exp(-np.outer(reference-reference[0],exponent))
    basis=np.exp(-np.outer(r-reference[0],exponent))
    return (np.linalg.solve(matrix.T,basis.T).T,
            np.linalg.solve(matrix.T,(-basis*exponent).T).T)


def fit_capture_refit(prior,radii_angstrom,angular_features,target_jets_cm,*,
                      validation_indices,provenance,exponents_per_angstrom=(.4,.8,1.6),
                      jet_scales=(1.,1.,1.),tolerances=(10.,25.,100.)):
    """Fit already acquired radial jets; all held-out jets remain independent.

    Finite samples, including angular features, must be chosen before this
    function is called. No surface/backend evaluation acquires new information
    during fitting or validation. A failed result remains unqualified.
    """
    radii=np.asarray(radii_angstrom,float);features=np.asarray(angular_features,float)
    target=np.asarray(target_jets_cm,float);exponent=np.asarray(exponents_per_angstrom,float)
    scale=np.asarray(jet_scales,float);tolerance=np.asarray(tolerances,float)
    held=np.asarray(validation_indices)
    if (radii.ndim != 1 or features.ndim != 2 or features.shape[0] != radii.size
            or target.shape != (radii.size,3) or exponent.ndim != 1 or not exponent.size
            or np.any(exponent <= 0) or np.any(radii <= 0) or scale.shape != (3,) or np.any(scale <= 0)
            or tolerance.shape != (3,) or np.any(tolerance <= 0)
            or held.ndim != 1 or not held.size or held.dtype.kind not in 'iu'
            or np.any(held < 0) or np.any(held >= radii.size) or len(np.unique(held)) != held.size
            or not all(np.all(np.isfinite(v)) for v in (radii,features,target,exponent,scale,tolerance))
            or not provenance):
        raise ValueError("finite compatible radial jets/features, positive scales and independent validation indices required")
    center=float(min(radii))
    design=[];differences=[]
    for r,angular,jet in zip(radii,features,target):
        prior_jet=np.asarray(prior(r,angular),float)
        if prior_jet.shape != (3,) or not np.all(np.isfinite(prior_jet)):
            raise ValueError("finite prior radial jets required")
        basis=np.exp(-exponent*(r-center))
        design.append(np.stack([(angular[:,None]*basis[None,:]*(-exponent[None,:])**order).ravel()
                                 for order in range(3)]))
        differences.append(jet-prior_jet)
    design=np.array(design);differences=np.array(differences)
    training=np.ones(radii.size,bool);training[held]=False
    matrix=(design[training]/scale[None,:,None]).reshape(-1,features.shape[1]*len(exponent))
    vector=(differences[training]/scale).ravel()
    column_norm=np.linalg.norm(matrix,axis=0)
    if np.any(column_norm == 0):
        raise ValueError("radial/angular sampling does not identify every correction coefficient")
    normalized=matrix/column_norm
    coefficients,_,rank,_=np.linalg.lstsq(normalized,vector,rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError("radial/angular correction is underdetermined")
    coefficients=coefficients/column_norm
    residual=np.einsum('sij,j->si',design,coefficients)-differences
    error=np.max(abs(residual[held]),axis=0)
    qualified=bool(np.all(error <= tolerance))
    digest=hashlib.sha256()
    for value in (radii,features,target,exponent,held):
        digest.update(value.tobytes())
    report=dict(qualified=qualified,sample_count=len(radii),validation_indices=held.tolist(),
        held_out_errors=error.tolist(),tolerances=tolerance.tolist(),
        derivative_units=['cm-1','cm-1/Angstrom','cm-1/Angstrom^2'],
        scaled_condition_number=float(np.linalg.cond(normalized)),sample_sha256=digest.hexdigest(),
        asymptote='original ZAFF inverse-power terms retained; corrections decay exponentially',
        new_source_evaluations=0,source=provenance)
    return AnalyticCaptureRefit(prior,exponent,coefficients.reshape(features.shape[1],-1),center,
                                (float(min(radii)),float(max(radii))),provenance,report)


def fit_inverse_power_capture_energies(radii_angstrom, energies_cm, *,
        asymptote_cm, c3_cm_angstrom3, validation_indices, provenance,
        sample_budget=5, tolerance_cm=10., powers=(6,8,10,12)):
    """Fit finite scalar observations with a fixed dipolar asymptote.

    The resident ZAFF inverse-distance evaluator owns the resulting function.
    C6 is attractive and the highest inverse power repulsive. No derivatives
    are synthesized, no additional source points are evaluated, and the held
    out observations are never used to determine any coefficient.
    """
    from scipy.optimize import lsq_linear
    from matrix_dvr.analytic_fit_policy import validate_sample_plan
    r=np.asarray(radii_angstrom,float);energy=np.asarray(energies_cm,float)
    p=np.asarray(powers);held=np.asarray(validation_indices)
    validate_sample_plan(sample_count=len(r),sample_budget=sample_budget)
    from matrix_zaff.radial import PiecewiseInverseDistancePotential
    if (r.ndim!=1 or energy.shape!=r.shape or np.any(r<=0) or np.any(np.diff(r)<=0)
            or not np.all(np.isfinite(r)) or not np.all(np.isfinite(energy))
            or p.ndim!=1 or len(p)<2 or p.dtype.kind not in 'iu' or p[0]!=6
            or np.any(np.diff(p)<=0) or p[-1]%2 or held.ndim!=1 or not len(held)
            or held.dtype.kind not in 'iu' or np.any(held<0) or np.any(held>=len(r))
            or len(np.unique(held))!=len(held) or not provenance
            or not np.all(np.isfinite([asymptote_cm,c3_cm_angstrom3,tolerance_cm])) or tolerance_cm<=0):
        raise ValueError('ordered positive radii, finite energies/asymptote, powers and held-out indices required')
    train=np.ones(len(r),bool);train[held]=False
    if sum(train)<len(p):raise ValueError('insufficient independent scalar observations')
    scale_radius=float(min(r));u=scale_radius/r
    matrix=u[:,None]**p;prior=asymptote_cm+c3_cm_angstrom3/r**3
    norm=np.linalg.norm(matrix[train],axis=0)
    if np.linalg.matrix_rank(matrix[train]/norm)!=len(p):raise ValueError('radial powers not identified')
    lower=np.full(len(p),-np.inf);upper=np.full(len(p),np.inf)
    upper[0]=0.;lower[-1]=0.
    solution=lsq_linear(matrix[train]/norm,energy[train]-prior[train],bounds=(lower,upper),
                        tol=1e-12,max_iter=1000)
    if not solution.success:raise ValueError('constrained inverse-distance fit did not converge')
    coefficients=solution.x/norm
    polynomial=np.zeros(int(p[-1])+1);polynomial[0]=asymptote_cm
    polynomial[3]=c3_cm_angstrom3/scale_radius**3;polynomial[p]=coefficients
    potential=PiecewiseInverseDistancePotential(scale_radius,(0.,1.),(tuple(polynomial),))
    prediction=np.array([potential.derivatives(float(v)).energy for v in r])
    error=float(max(abs(prediction[held]-energy[held])))
    training=float(max(abs(prediction[train]-energy[train])))
    roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(polynomial))
    critical=sorted(float(z.real) for z in roots if abs(z.imag)<1e-7 and 1e-8<z.real<1.)
    stable=[v for v in critical if np.polynomial.polynomial.polyval(v,
        np.polynomial.polynomial.polyder(polynomial,2))>0]
    qualified=bool(error<=tolerance_cm and training<=tolerance_cm and coefficients[-1]>0 and len(stable)==1)
    report=dict(qualified=qualified,held_out_error_cm=error,training_error_cm=training,
        tolerance_cm=tolerance_cm,validation_indices=held.tolist(),powers=p.tolist(),
        fixed_C3_cm_A3=float(c3_cm_angstrom3),fitted_C6_cm_A6=float(-coefficients[0]*scale_radius**6),
        asymptote_cm=float(asymptote_cm),reference_radius_A=scale_radius,
        inverse_distance_coefficients_cm=polynomial.tolist(),stationary_inverse_radii=critical,
        stable_minimum_count=len(stable),source=provenance,source_evaluations=0,
        extrapolation_below_minimum_sample_radius_allowed=False,
        long_range_form='D + C3/R^3 - C6/R^6 + higher inverse powers')
    return potential,report
