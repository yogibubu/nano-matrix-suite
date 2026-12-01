# Glycine-radical full-Hessian pair

Both Gaussian formatted checkpoints describe the same neutral-doublet planar
`C_s` transition structure:

- `glyr1_planar.fchk`: U-B3LYP-D3BJ/6-31G*;
- `glyr1_planar_revdsdpbep86d4.fchk`: U-revDSD-PBEP86-D4/DPCS3.

The source calculations are archived in
`researcher@oracle.example.invalid:/path/to/glyrad`.  The original upper-level file is named
`glyr1_planar_MP2.fchk`; its FCHK method and route fields identify it as
U-revDSD-PBEP86-D4, not MP2, so the local fixture uses an unambiguous name.
