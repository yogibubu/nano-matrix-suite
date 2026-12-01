# LINK-XTB LCB26 geometry-corpus extension

This directory preserves the frozen audit that first applied the former
21-molecule correction without refitting to acetone, dimethyl ether,
benzonitrile, cyclopropane, and dimethyl sulfide.  Those five systems are now
incorporated into the 26-molecule v2 geometry fit.

Every optimization and final SCC/Mayer evaluation was authorized by KeyMaker.
The jobs used resident LINK-XTB/MATRIX-GFN2, a complete SONIC optimization
chart, and a final symmetry-adapted TR-free SYCART Hessian calculation to emit
same-state population observables.  External xTB, TBLite, CM5 charges, and
high-level population descriptors were not used.

`results.v1.json` records the immutable KeyMaker plan hash, optimization-step
count, raw and corrected bond-length errors, aggregate metrics, and metrics by
element pair.  The copied artifacts retain the optimized geometry, resident
SCC/Mayer observables, optimizer summary, and authorized launch plan.

The failed frozen transfer diagnosed the missing descriptors.  The active v2
model leaves C--H exactly unchanged and replaces the xTB-distance term with
final Mayer order, ORACLE local hybridization, and invariant combinations of
the GFN2-SCC charges.  Model selection leaves out complete molecules.
