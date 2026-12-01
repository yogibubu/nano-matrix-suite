# Guarded IRC

`run_validated_irc` launches the resident LINK/MATRIX-GFN2 IRC only after the
TS summary has passed convergence and first-order-saddle checks. Higher-order
 saddles and unconverged candidates are rejected before any IRC calculation.
