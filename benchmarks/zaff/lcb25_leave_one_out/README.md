# LCB25 leave-one-out transfer benchmark

The target molecule is removed from its own donor list before ranking and
fragment matching.  The first frozen case is PCS2 phenol.  The other 331 PCS2
records supply bond, angle, dihedral and out-of-plane targets through Gaussian
synthon/ring similarity and local `Zeff` compatibility.

All 64 phenol primitives find at least two donors.  Mean absolute transfer
errors against the held-out PCS2 geometry are 0.00379 angstrom for bonds,
0.867 degrees for angles, 0.00366 degrees for dihedrals and zero for the planar
out-of-plane coordinates.  The assisted Cartesian geometry reduces the target
residual from 0.01256 to 0.00595 in five iterations.

These results validate geometric transfer.  ARCHITECT uses the same donor
provenance and weights for force-field parameters, but marks every transferred
constant as requiring a target-Hessian validation.
