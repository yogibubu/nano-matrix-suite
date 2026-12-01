"""Practical SCTST-core/SCT-tail continuation with a prescribed C2 switch.

This is an effective one-dimensional semiclassical potential. The switch is
an explicit modelling choice, not a certificate of molecular accuracy.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from .path_continuation import ActionEquivalentEckartCore,_FinitePathSource
from .reaction_path_core import ReactionAsymmetricCore, PathLengthShearedCore
from .quartic_path_core import constant_mass_coordinate
from .advanced_tunneling import kinetic_scale_cm


def switched_action_densities(source_cm, core_cm, core_weight, energy_cm):
    """Exact energy-space decomposition of a spatial potential switch.

    Returns source, weighted core, shared source, nonlinear correction and
    direct mixed forbidden-action densities, in that order. Integrate every
    component over the SAME coordinate domain with the SAME quadrature.
    Positive parts handle different turning points and disconnected regions.
    No division by a difference of actions, or fitted energy weight, occurs.
    """
    arrays = [np.asarray(v) for v in
              (source_cm, core_cm, core_weight, energy_cm)]
    if any(np.iscomplexobj(v) for v in arrays):
        raise ValueError('real finite potentials, energy and weights required')
    source, core, weight, energy = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in arrays])
    if (not all(np.all(np.isfinite(v)) for v in (source, core, weight, energy))
            or np.any((weight < 0) | (weight > 1))):
        raise ValueError('finite inputs and core weights in [0, 1] required')
    mixed = source + weight*(core-source)
    mixed = np.where(weight == 1., core, mixed)
    scale = np.sqrt(2./kinetic_scale_cm())
    rs = scale*np.sqrt(np.maximum(source-energy, 0.))
    rc = scale*np.sqrt(np.maximum(core-energy, 0.))
    rm = scale*np.sqrt(np.maximum(mixed-energy, 0.))
    weighted_core = weight*rc
    shared = weight*rs
    nonlinear = rm-weighted_core-(1.-weight)*rs
    # Concavity identity avoids subtracting nearly equal roots where both
    # models are forbidden. Keep the positive-part form at unequal thresholds.
    both = (source > energy) & (core > energy)
    denominator = rm+weighted_core+(1.-weight)*rs
    stable = np.zeros_like(nonlinear)
    np.divide(weight*(1.-weight)*(rc-rs)**2, denominator,
              out=stable, where=both)
    nonlinear = np.where(both, stable, nonlinear)
    return np.stack((rs, weighted_core, shared, nonlinear, rm))


def quintic_switch(t):
    """C2 increasing switch: zero for t<=0 and one for t>=1."""
    t = np.clip(np.asarray(t, dtype=float), 0., 1.)
    return t**3 * (10. + t * (-15. + 6. * t))


class SwitchedPathContinuation:
    """Replace the central path by its action-equivalent SCTST core.

    Inner/outer boundaries are the core turning points at drops of 10%/80%
    of its common two-sided depth. This dimensionless rule is fixed
    across channels and molecules; no rate or reference data enter it.
    The outer boundary is capped at 90% of the supplied side's extent, and
    the inner/outer radius ratio is retained when that cap is necessary.
    Outside the transition the source tail is exactly unchanged, including
    its endpoint energies. No exact core/source tangency is required.

    A source_valid_mask can exclude a contiguous central region. Each tail
    is then fitted independently, and its source must reach the inner switch
    boundary. Optional side_windows specify positive (inner, outer) radii
    in the constant-mass coordinate, separately for left and right sides.
    Their physical qualification belongs to the caller; this class checks
    coverage and never extrapolates a missing transverse field.
    """

    def __init__(self, path, core, *, inner_drop_fraction=.1,
                 outer_drop_fraction=.8, source_valid_mask=None,
                 side_windows=None):
        if not isinstance(core, (ActionEquivalentEckartCore, ReactionAsymmetricCore, PathLengthShearedCore)):
            raise TypeError('action-equivalent SCTST core required')
        if not 0 < inner_drop_fraction < outer_drop_fraction < 1:
            raise ValueError('require 0 < inner drop < outer drop < 1')
        self.path = path
        self.core = core
        self.x = constant_mass_coordinate(path)
        self.inner_drop_fraction = float(inner_drop_fraction)
        self.outer_drop_fraction = float(outer_drop_fraction)
        self.windows = []
        for side in (-1, 1):
            core.depth_cm
            inner = abs(core.turning_point_at_drop(inner_drop_fraction, side))
            outer = abs(core.turning_point_at_drop(outer_drop_fraction, side))
            available = abs(self.x[0 if side < 0 else -1])
            scale = min(1., .9*available/outer)
            self.windows.append((inner*scale, outer*scale))
        self.window_policy = 'core depth fractions'
        if side_windows is not None:
            windows = np.asarray(side_windows, dtype=float)
            if (windows.shape != (2, 2) or not np.all(np.isfinite(windows)) or
                    np.any(windows[:, 0] <= 0) or
                    np.any(windows[:, 1] <= windows[:, 0]) or
                    windows[0, 1] >= -self.x[0] or
                    windows[1, 1] >= self.x[-1]):
                raise ValueError('ordered positive side windows inside the path required')
            self.windows = [tuple(row) for row in windows]
            self.window_policy = 'explicit source validity domains'
        valid = (np.ones(self.x.shape, dtype=bool) if source_valid_mask is None
                 else np.asarray(source_valid_mask))
        if valid.shape != self.x.shape or valid.dtype != np.dtype(bool):
            raise ValueError('boolean source validity mask matching the path required')
        self.source_valid_mask = valid.copy()
        self.source_valid_mask.setflags(write=False)
        self._side_sources = None
        if np.all(valid):
            self.source = _FinitePathSource(PchipInterpolator(self.x, path.adiabatic_potential_cm,
                                           extrapolate=False),path.adiabatic_potential_cm[[0,-1]])
        else:
            # Independent tail fits prevent invalid central data from changing
            # PCHIP slopes, even on intervals outside the central replacement.
            sources = []
            for side, (inner, _) in zip((-1, 1), self.windows):
                indices = np.flatnonzero(valid & (side*self.x > 0))
                if len(indices) < 2:
                    raise ValueError('at least two valid source nodes per tail required')
                # Each outer tail must be contiguous and include its endpoint.
                expected = (np.arange(indices[0], len(self.x)) if side > 0
                            else np.arange(indices[-1]+1))
                if not np.array_equal(indices, expected):
                    raise ValueError('valid source nodes must form contiguous outer tails')
                closest = min(abs(self.x[indices]))
                if closest > inner:
                    raise ValueError('source validity must reach the inner switch boundary')
                if np.any((~valid) & (side*self.x > inner)):
                    raise ValueError('invalid source node outside the pure core region')
                samples=path.adiabatic_potential_cm[indices]
                sources.append(_FinitePathSource(PchipInterpolator(self.x[indices],
                    samples, extrapolate=False),samples[[0,-1]]))
            self._side_sources = sources
            self.source = self._valid_source

    def _valid_source(self, x):
        """Return NaN where the source is unavailable; never invent a bridge."""
        x = np.asarray(x, dtype=float)
        result = np.full(x.shape, np.nan)
        for side, source in zip((-1, 1), self._side_sources):
            used = side*x > 0
            result[used] = source(x[used])
        return result

    def core_weight(self, x):
        x = np.asarray(x, dtype=float)
        inner = np.where(x < 0, self.windows[0][0], self.windows[1][0])
        outer = np.where(x < 0, self.windows[0][1], self.windows[1][1])
        return 1.-quintic_switch((abs(x)-inner)/(outer-inner))

    def potential(self, x):
        x = np.asarray(x, dtype=float)
        if np.any(~np.isfinite(x)) or np.any((x < self.x[0]) | (x > self.x[-1])):
            raise ValueError('evaluation must stay inside the supplied path')
        weight = self.core_weight(x)
        # Evaluate the core only where used, avoiding exponential overflow
        # far out on long physical tails.
        result = np.empty(x.shape)
        core_only = weight == 1
        result[core_only] = self.core.potential(x[core_only])
        used = ~core_only
        source = self.source(x[used])
        if np.any(~np.isfinite(source)):
            raise ValueError('source unavailable in the switch or outer tail')
        result[used] = source
        mixed = used & (weight > 0)
        result[mixed] += weight[mixed]*(self.core.potential(x[mixed])-result[mixed])
        return result

    def prepare_potential(self,x):
        """Reuse this spatial core for many source channels and energy shifts.

        The default windows depend on B/C, geometry and the fractional depth,
        and remain unchanged by an additive shift of A. Sampling the core once
        therefore preserves the operator while avoiding repeated inversions.
        """
        if self._side_sources is not None:
            raise ValueError('complete source required for prepared source replacement')
        return PreparedSwitchedPotential(self,x)

    def action_components(self, energy_cm, *, epsabs=1e-8, epsrel=1e-8):
        """Integrate the exact action identity for this switched potential.

        The source is the supplied finite path, without asymptotic extension.
        A missing central source has no global SCT action to subtract and is
        rejected rather than bridged. Above-barrier reflection and open-lead
        gates remain the responsibility of the common transmission owner.
        """
        from scipy.integrate import quad_vec

        if (not np.isscalar(energy_cm) or np.iscomplexobj(energy_cm)
                or not np.isfinite(energy_cm)):
            raise ValueError('one real finite energy required')
        if (not np.isfinite(epsabs) or epsabs <= 0 or
                not np.isfinite(epsrel) or epsrel <= 0):
            raise ValueError('positive finite quadrature tolerances required')
        if self._side_sources is not None:
            raise ValueError('complete source required for global action subtraction')
        energy = float(energy_cm)
        # Source roots are exact PCHIP roots. Core roots and all switch and
        # source knots split the quadrature, including separate forbidden wells.
        roots = self.source.solve(energy, extrapolate=False)
        core_roots = []
        if getattr(self.core, 'turning_point_energy_floor_cm',
                   self.core.A_cm-self.core.depth_cm) < energy < self.core.A_cm:
            core_roots = [self.core.turning_point(energy, side)
                          for side in (-1, 1)]
        points = np.unique(np.r_[self.x, roots, core_roots,
                               -np.asarray(self.windows[0]), self.windows[1]])
        points = points[np.isfinite(points) & (points > self.x[0]) &
                        (points < self.x[-1])]

        def integrand(x):
            weight = float(self.core_weight(x))
            source = float(self.source(x))
            # A zero weight needs no core evaluation on distant tails.
            core = float(self.core.potential(x)) if weight > 0 else source
            return switched_action_densities(source, core, weight, energy)

        values, error, info = quad_vec(
            integrand, self.x[0], self.x[-1], points=points,
            epsabs=epsabs, epsrel=epsrel,
            limit=max(1000, 8*(len(points)+1)), full_output=True)
        if not info.success:
            raise RuntimeError('switched action quadrature did not converge: '+info.message)
        source, core, shared, nonlinear, direct = map(float, values)
        matched = source+core-shared+nonlinear
        return dict(energy_cm=energy, source_action=source,
                    weighted_core_action=core, shared_source_action=shared,
                    nonlinear_action=nonlinear, matched_action=matched,
                    direct_action=direct, quadrature_error=float(error),
                    identity_residual=matched-direct,
                    action_domain=(float(self.x[0]), float(self.x[-1])),
                    scalar_energy_weight_used=False)


    def metadata(self):
        return dict(schema='matrix.kinetics.switched_continuation.v1',
                    switch='compact quintic C2',
                    coordinate='dx=sqrt(m_SCT(s))*ds; TS at x=0',
                    inner_drop_fraction=self.inner_drop_fraction,
                    outer_drop_fraction=self.outer_drop_fraction,
                    side_windows=self.windows,
                    window_policy=self.window_policy,
                    excluded_source_nodes=int(np.count_nonzero(~self.source_valid_mask)),
                    source_fits_separated=self._side_sources is not None,
                    source_interpolation='pchip',
                    core=('action-preserving sheared local SCTST core' if isinstance(self.core, PathLengthShearedCore)
                          else 'action-equivalent SCTST A/B/C Eckart core'),
                    core_constraints=(self.core.metadata() if hasattr(self.core, 'metadata') else None),
                    tails_unchanged=True, reference_rate_fit=False,
                    absolute_molecular_accuracy_qualified=False)


class PreparedSwitchedPotential:
    """Fixed spatial weights/core with replaceable source samples, in cm-1."""
    def __init__(self,model,x):
        grid=np.asarray(x,float)
        if (grid.ndim!=1 or not len(grid) or not np.all(np.isfinite(grid))
            or np.any(grid<model.x[0]) or np.any(grid>model.x[-1])):
            raise ValueError('finite one-dimensional grid within source support required')
        self.grid=grid.copy();self.source_knots=model.x.copy()
        self.core_weight=np.asarray(model.core_weight(grid),float)
        self.core_potential=np.zeros_like(grid)
        used=self.core_weight>0
        self.core_potential[used]=model.core.potential(grid[used])
        for a in (self.grid,self.source_knots,self.core_weight,self.core_potential):a.setflags(write=False)

    def combine_source_samples(self,source_samples,*,core_energy_shift_cm=0.):
        source=np.asarray(source_samples)
        if (source.shape!=self.grid.shape or np.iscomplexobj(source) or not np.all(np.isfinite(source))
            or not np.isscalar(core_energy_shift_cm) or np.iscomplexobj(core_energy_shift_cm)
            or not np.isfinite(core_energy_shift_cm)):
            raise ValueError('matching real finite source samples and scalar core shift required')
        result=source.astype(float).copy();core_only=self.core_weight==1
        result[core_only]=self.core_potential[core_only]+core_energy_shift_cm
        mixed=(self.core_weight>0)&~core_only
        result[mixed]+=self.core_weight[mixed]*(self.core_potential[mixed]+core_energy_shift_cm-result[mixed])
        return result

    def evaluate(self,source_values,*,core_energy_shift_cm=0.):
        values=np.asarray(source_values)
        if (values.shape!=self.source_knots.shape or np.iscomplexobj(values)
            or not np.all(np.isfinite(values))):
            raise ValueError('matching finite source knot values required')
        source=_FinitePathSource(PchipInterpolator(self.source_knots,values,extrapolate=False),
                                 values[[0,-1]])(self.grid)
        return self.combine_source_samples(source,core_energy_shift_cm=core_energy_shift_cm)
