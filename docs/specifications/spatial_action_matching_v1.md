# Exact spatial action matching

Specification: `spatial-action-matching.v1`.


For the existing `SwitchedPathContinuation`, one spatial weight defines
`Vm = W Vcore + (1-W) VSCT`. Its energy-space representation is

`theta_m = theta_SCT + theta_core,W - theta_SCT,W + R_W`.

All terms integrate over the same finite path after the same constant-mass
coordinate transformation. With `fj = sqrt(max(Vj-E, 0))` and the common
kinetic multiplier `a`, the weighted terms are `a integral(W fj dx)` and

`R_W = a integral(fm - W fcore - (1-W) fSCT) dx`.

This is a pointwise identity, retaining distinct turning points and every
forbidden interval. The nonlinear term is required; a scalar energy weight
outside a difference of complete actions is not equivalent. No ratio of
action differences is used, including when the two complete actions coincide.
The positive-part expression applies across unequal thresholds. Where both
potentials exceed E, a rationalized concavity identity evaluates R without
subtracting nearly equal roots.

`switched_action_densities` owns the decomposition;
`SwitchedPathContinuation.action_components` integrates it with a common
quadrature and reports the direct mixed action and closure residual.
The latter requires a complete source on the subtraction domain. It rejects
an unavailable central source instead of extrapolating one. This diagnostic
adds no acquired observations, changes no switch parameters and leaves the
existing potential and production transmission unchanged. The usual open-lead
threshold and reflected-action convention remain with the transmission owner.
