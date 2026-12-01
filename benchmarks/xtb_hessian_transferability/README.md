# LINK-XTB transferable geometry/Hessian correction

This campaign fits MP2/def2-TZVP **harmonic** force fields. Experimental
fundamentals are never regression targets. Whole molecules, not individual
coordinates, define the train/validation split.

All calculations are launched through KEYMAKER. Each case preserves the LCB26
atom order. The optimized MP2 geometry and analytic Hessian are stored in the
parent LCB26 Cartesian frame together with the explicit atom map, proper
rotation, source hashes, frequency cross-check, and low-mode policy.

LCB26 electronic records retain their standard PBE0/def2-TZVP CM5 charges and
PBE0 Mayer bond orders. The LINK-XTB correction model uses a separate resident
artifact containing SCC charges and Mayer bond orders evaluated by LINK-XTB at
the same state as the xTB geometry/Hessian. No PBE0 descriptor enters the xTB
fit.

The hierarchy always contains a primitive-family baseline for stretches,
ordinary bends, two-component linear bends, SOOP coordinates, and proper
torsions. Continuous Mayer-XTB bond orders and SCC charges from the same
converged state modulate that baseline. No atom type, element pair, or
categorical chemical-environment lookup enters the transferable model.  After
the atom-type-free v3 plateau, protocol v4 performs one registered comparison
of X--H stretches, H--X--H bends, and moving-H SOOP primitives.  Only X--H is
retained; it is an elemental role, not an atom type.
Primitive-Hessian off-diagonal elements are scaled by geometric means. The
frozen function can therefore be applied a priori to a new molecule without a
reference Hessian or molecule-specific refit.

Model complexity is inspected once in increasing order. From five factors
onward, fitting stops at the first validation plateau for which two successive
relative frequency-RMS gains are at most 6% and the mean assigned-mode overlap
remains at least 0.85. This rule is fixed by protocol v2; it selects five
factors for the saccharin audit and prevents a later training-only improvement
from reopening a more complex model. Protocol v4 freezes the v3 functional
form plus the single cross-molecule X--H correction.

The first external-validation record is saccharin. Its lowest MP2 mode is
-18.04 cm-1; the value is retained in the record and excluded explicitly from
ordinary-mode fitting rather than silently deleted.  Water is the first new
training record generated end-to-end by the immutable KEYMAKER workflow.
