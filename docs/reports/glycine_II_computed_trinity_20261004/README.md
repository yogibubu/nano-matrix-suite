# Glycine II: computed TRINITY F2/F3 → MORPHEUS (2026-10-04)

This is a complete technical run of the computed-correction branch. The
reference structure is the Glycine II DPCS3 geometry. ARCHITECT fitted the
approved GFN2-XTB+Delta(ZAFF) primitive residual to its QM Hessian; the
accepted fit is saved here. TRINITY then sampled **97 analytic Hessians of
that same resident composite** in the 24 parent normal modes and transformed
the full F3 tensor into the 24 nonredundant SMITH GICs. A second stencil at
half the displacement gives a relative difference of 0.000639; the full
tensor's relative symmetry residual before symmetrization is 0.000564.
At the reference structure the composite gradient is below
`6.87×10⁻⁹` hartree/bohr in every Cartesian component; the accepted
ARCHITECT fit's relative harmonic Hessian error is 0.001707.

TRINITY calculated a separate curvilinear DeltaBvib for all **10** MSR
isotopologues. MORPHEUS used `corrected-observations.csv`, not the cached
`dbvib` rows in the source MSR. The fit has rank 19/19 and rotational RMS
0.261539 MHz, compared with 0.249115 MHz using the MSR corrections. The
largest difference in the **effective rotational shift**, after accounting
for each source's correction sign convention, is 42.283 MHz. The largest
aligned atom displacement is 0.073296 Å.

The status is `REVIEW_REQUIRED`: the DPCS3 geometry policy requires review
of individual fitted parameters. This run establishes the computational
handoff and exposes a substantive difference in the A-axis vibrational
corrections. It does not certify the composite rovibrational model against
independent reference DeltaBvib values.

`summary.json` contains artifact hashes, protocol hashes, isotope-by-isotope
effective shifts and the acquisition diagnostics. Large tensor JSON files
and `gly_II.fchk` are stored as `.gz`; both their compressed and original
hashes are recorded in the summary. Decompress a tensor JSON before using
it as a KeyMaker source. The source MSR is in the adjacent
`morpheus_glycine_II_dpcs3_20261004` report directory.
