# Keymaker diagonal harmonic ZAFF fit protocol v1

This is the general first-stage protocol for fitting a molecular ZAFF force
field. It is not specific to saccharin.

The frozen ORACLE topology is converted by SMITH according to
`sonic-soop-default.v1`. After subtracting the declared electrostatic and van
der Waals Cartesian Hessians, the residual reference Hessian is transformed
to the complete redundant primitive basis. The exact starting vector is the
diagonal of this transformed reference Hessian. Only those diagonal harmonic
primitive force constants are subsequently optimized; every off-diagonal
element remains identically zero. Symmetry-equivalent primitives share one
parameter. The ordinary-frequency optimum is found first; among spectrally
equivalent solutions, the one closest to the transformed-Hessian diagonal is
selected. Assigned mass-weighted normal-mode overlaps are then validated.
The implementation also reports a Pareto front in mean absolute frequency
error, assigned-mode overlap, and displacement from the transformed-Hessian
diagonal. Descriptor weights are explicit, replaceable Keymaker inputs. The
default acceptance targets are 10 cm-1 for the frequency RMS error and 0.80
for the mean assigned overlap. This front is the only admissible starting point for a
later sparse-coupling protocol, where coupling count must enter as an explicit
complexity descriptor.
Database guesses and empirical frequency scaling are forbidden. The `10 cm-1` maximum absolute frequency error over
ordinary modes is an informative diagnostic: the best converged diagonal fit
is always retained, whether or not that value is reached.

Modes classified by TRINITY as large-amplitude coordinates are excluded from
the fit objective and from the frequency gate. A reported negative harmonic
frequency may be recorded through its positive curvature magnitude for
provisional stabilization, but that value is not validated here.

If a refined stationarity geometry differs from the Hessian geometry, the
fitted force constants remain frozen. Only equilibrium primitive values are
changed, and the total field must have zero gradient at the target geometry.

This protocol does not fit or select extra-diagonal terms and does not define
an anharmonic potential. Those are independent scientific stages and require
separate versioned Keymaker protocols with explicit approval.

The canonical executable manifest is installed as
`matrix_core/data/keymaker_protocols/zaff-diagonal-harmonic-fit.v1.json`; this
directory contains explanatory material only.
