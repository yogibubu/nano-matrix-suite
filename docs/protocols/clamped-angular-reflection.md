# Reflection of a frozen transverse slice

Molecular reflection symmetry does not automatically imply reflection symmetry
of a potential sampled with transverse coordinates fixed. Verify closure of the
actual Cartesian geometry family, including allowed atom permutations, before
projecting an angular scalar onto an affine reflection.

For a native tree with active angles a and frozen remaining coordinates b,
compare X(offset-a,b) with the physical reflection of X(a,b). A proper rigid
alignment may be used in this comparison. An allowed identical-atom permutation
must be applied to the complete geometry. A small electronic interpolation
error on held-out points does not replace this geometry check.

The periodic Hermite owner supports `reflection_enabled=False` for a slice
that is not closed under the proposed transformation. Its full source energy,
gradient, Hessian and cubic anchors are retained. The finite-source electronic
hold-out gate remains unchanged. Failure of an unprojected fit does not
authorize imposing an unverified symmetry or acquiring additional QM points.

A covariant transverse path can restore the physical molecular symmetry when
its geometry and all kinetic/property operators are transported together.
Alternatively, an explicitly approved finite electronic validation point can
test an unverified equivalent-energy prediction. Neither option permits
changing the source model silently.
