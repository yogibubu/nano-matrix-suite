# MORPHEUS glycine II DPCS3 fit — 2026-10-04

This is the delivered diagnostic fit from the manuscript MSR input. The input's
five explicit geometry constraints were retained and no automatic parameter
classes were added. The fit reached rank 19/19 and rotational RMS 0.249115 MHz,
consistent with the 0.2491 MHz manuscript benchmark.

The geometry acceptance policy is `parameter_review_required`. The maximum
aligned Cartesian atom shift (0.065850 Å) is a diagnostic, not a delivery
threshold for DPCS3. The reduced chi-square is 48.708, the largest bond change
is O–H 0.011791 Å, and one C–N–H angle changes by 6.390919 degrees. The
user has accepted delivery of these diagnostics; this package does not assert
automatic scientific certification of the refined geometry.

Files: the original `.msr` input, fitted `.xyz` geometry, parameter changes
in `.csv`, safety and fit comparison `.json`, HTML report, standalone LaTeX,
and compiled PDF. The HTML and PDF reports contain the complete fit details.
`canonical_chain_summary.json` records the later single-plan run through
SWITCH, ORACLE, SMITH, LINK, APOC, TRINITY harmonic, and MORPHEUS using the
verified Hessian on `oracle.example.invalid`. LINK's GFN2 minimum differs from the
FCHK/MSR reference by up to 0.221926 Å in pairwise distances; their
electronic observables are recorded separately. The chain is a technical
routing result with geometry review still required.
