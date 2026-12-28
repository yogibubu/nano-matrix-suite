# Streamed Coulomb contraction and reused sparse graph

Both changes are general SPARKS production implementations. No TIRESIA source,
new electronic calculation, density fit, discarded nonzero density entry,
angular truncation, energy shift or convergence relaxation is introduced.

## Direct shell-pair Coulomb contraction

The packaged C++ driver invokes the installed libcint spherical/Cartesian
integral function through a function pointer. Only a shell-pair/grid tile is
stored, then immediately contracted into the Hartree field. Off-diagonal shell
pairs use D_ji+D_ij; diagonal shell blocks retain all AO pairs. Exactly zero
weights can be skipped. Grid tiles are bounded by the requested integral
workspace; libcint scratch and the output vector are additional. There is no
full molecular grid-by-AO-by-AO tensor and no symmetrization copy of that tensor.

The C++17 driver is cached by source, libcint headers, compiler command and
platform fingerprint. No additional integral library is linked. The public
provider exposes auto/direct/matrix selection and reports the selected backend.
An unavailable compiler/header allows auto to use the previous matrix route;
a compilation error is reported rather than hidden. Empty grids, tile edges,
small workspaces, nonfinite data and mismatched dimensions are tested.

MAC-STUDIO, verified Mac15,14, one thread, actual 103-AO furan density:
8192 points, five alternating-order repetitions, median 0.3421565 s (matrix)
versus 0.3174449 s (direct), 1.078x. Maximum absolute field difference is
1.67e-13 hartree. These are stage timings, not complete-job speedups.

## Fixed outgoing graph and reused column ordering

The union graph includes all H/S entries and possible boundary-row couplings,
including zeros at particular energies. Scalar energy and boundary matrix
values are updated in that graph. The first SuperLU column permutation is
retained; subsequent factors use that preordered graph with NATURAL ordering.
Row pivoting and numerical LU are recomputed at every energy. Forward and
unconjugated transposed solves are returned in the original coordinates.

A boundary support above four million pair slots retains per-energy sparse
assembly, avoiding a dense graph cache. The independent original path remains
available via reuse_structure=False. Tests include nonsymmetric coupled
boundary matrices, four ordering choices, energy repetitions, overlap entries
absent from H, full scattering outputs and transposed source solves.

MAC-STUDIO, one thread, 5632-function water matrices, three alternating-order
repetitions of a three-energy scan: median total including constructor is
1.783729 s (independent) versus 1.700150 s (reused), 1.049x. Cached setup costs
0.06010 s versus 0.02890 s; the scan itself costs 1.64005 versus 1.75479 s.
The benchmark uses nearby energies with fixed saved boundary waves to isolate
the algebra; the full furan evaluation below supplies physical boundary waves.
Numeric factorization is not reused or approximated.

## Complete molecular verification

All nine compact atomic blocks and l=11 are retained for the 14049-function
furan centre at three production energies. One full point takes 93.79195 s
(preparation 74.53830 s), and relative complex-amplitude differences from the
saved Oracle production outputs are below 3.6e-13. This individual complete-job
timing is not a repeated speedup benchmark. Oracle production code was not
modified. Regression on MAC-STUDIO: 91 tests passed in 0.91 s.

The copied JSON records and scripts retain the measured stage timings and
numerical comparisons. The streamed-Coulomb recipe imports the initial setup
from probe_coulomb.py; its state-file paths refer to preserved remote inputs.
