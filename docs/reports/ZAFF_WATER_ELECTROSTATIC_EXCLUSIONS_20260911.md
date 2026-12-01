# ZAFF water: diagnostic electrostatic 1–2/1–3 exclusions

## Outcome

All 18 excluded-policy optimizations converged (three starts, three routes,
two hosts). SONIC and the Cartesian reference agree on the same modified
ZAFF surface. Removing the short-topological-range electrostatics shifts
O–H from about 0.937 to 0.963 Angstrom and H–O–H from 114.86 to 108.91 degrees.
The remaining difference from GFN-FF is smaller but nonzero. This validates
the numerical implementation for this water pilot, not the general accuracy
of ZAFF or all its coordinate families. No force-field parameters were fitted.

## Definition and implementation

The diagnostic mask excludes the full Gaussian electrostatic interaction
between atoms separated by one or two bonds in the frozen topology. It is
not merely a deletion of the penetration correction: the long-range Coulomb
part of each excluded pair is removed too. Graph-distance-three (1–4) and
interfragment pairs remain active. Exp-PE, bonded potentials, their switches,
and GFN-FF are unchanged.

The same mask enters the baseline electrostatic energy, gradient and analytic
Hessian-vector product; the QEq/SQE Coulomb operator; its directional
derivative and channel preconditioner; and the relaxed-response energy,
gradient and Hessian-vector product. The Gaussian self-hardness diagonal
and the charge-flow channels are retained. The implicit response's reference
potential is rebuilt with the masked operator, rather than reusing biases
from the unmasked electrostatics. Thus this is not a post-processing
subtraction using charges relaxed against a different interaction matrix.

The pair kernel stores only excluded edges and radial derivatives, with a
regular small-distance expansion. Topological enumeration costs O(N d^2)
at maximum degree d; excluded-pair kernel work/storage is O(M) for M excluded
pairs. No new global dense matrix is introduced by this mask. Existing direct
diagnostic operators remain dense; this pilot is not an end-to-end scaling test.

At the mild-start masked ZAFF Cartesian minimum, the baseline Gaussian energy
is -5.6e-17 Eh and its maximum gradient component is 3.5e-17 Eh/bohr. The
retained self-hardness/flow response contributes -1.13e-11 Eh and a maximum
gradient component of 1.44e-9 Eh/bohr. Removing pair electrostatics does not
mean deleting the whole charge-response model.

## Molecular results

Representative mild-start geometries (the other starts reach the same minima
within the geometry-seed stopping tolerances):

| Model / representation | O–H distances (Angstrom) | H–O–H (degrees) |
|---|---|---:|
| Original ZAFF, Cartesian reference | 0.93743, 0.93732 | 114.863 |
| Excluded ZAFF, Cartesian reference | 0.96285, 0.96287 | 108.908 |
| Excluded ZAFF, SONIC | 0.96285, 0.96286 | 108.908 |
| GFN-FF, SYCART (unchanged) | 0.97090, 0.97076 | 106.132 |

The isolated bonded seed parameters were already r0=0.96431 Angstrom and
theta0=108.888 degrees. Exp-PE and the retained response still act on the
modified surface, so those parameters need not equal its final geometry.

Iteration counts are identical on ORACLE and MAC-STUDIO:

| Start | GFN-FF/SYCART | Excluded ZAFF/SYCART reference | Excluded ZAFF/SONIC |
|---|---:|---:|---:|
| Mild | 6 | 4 | 4 |
| Stretched | 6 | 5 | 5 |
| Asymmetric | 7 | 7 | 6 |

The stopping criteria, starting structures, initial analytic model Hessians
and optimizer settings are unchanged: projected Cartesian gradient L2 at
most 1e-3 Eh/bohr, nonincreasing energy and last energy change at most 5e-6 Eh,
with a 120-step cap. Comparing iteration counts across different force fields
does not isolate optimizer efficiency. SONIC retains inverse-map overhead;
this experiment makes no speedup claim.

The largest corresponding Cartesian coordinate difference between hosts is
1.33e-15 Angstrom. In the excluded runs, maximum SONIC-vs-Cartesian energy
and gradient discrepancies at nonstationary probes are 8.0e-17 Eh and
2.8e-16 in active-coordinate units. Maximum analytic-vs-finite-difference
SONIC Hessian-vector discrepancy is 2.1e-11.

An additional 18 all-pairs control optimizations were run with the modified
code, without enabling exclusions. All converge and retain the original
iteration counts and minima. Raw histories and single-run timings are
archived, not treated as a statistically qualified performance benchmark.

## Reproduction and validation

The shared, unchanged input is
`benchmarks/zaff/adaptive_water_20260911/input.json`, SHA256
`70d4f119457364bf8204a733f69c74f8dcf3d76b66eb7a19636dbc3d966867fa`.
New outputs are in `benchmarks/zaff/water_exclusions_20260911/`:
`oracle.json`, `mac-studio.json`, `oracle-all-pairs-control.json` and
`mac-studio-all-pairs-control.json`. Each records the policy, source hashes,
driver hash, host, thread information, stopping criteria and full histories.

Source snapshots used base commit `eba38dc281f46705219e97fbb8922b10664ead2a`
plus the uncommitted exclusion changes identified by those hashes. They ran
in `/example/compute-workspace/fast_scratch/zaff-exclusions.7tdGpY` on ORACLE and
`/tmp/zaff-exclusions.JMEHR8` on MAC-STUDIO. Production remote checkouts were
not modified. OMP/OpenBLAS/MKL were limited to one thread, with an additional
threadpoolctl limit in the driver. ORACLE reports two one-thread BLAS pools;
MAC-STUDIO's runtime exposes no pools to threadpoolctl.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/benchmarks/qualify_adaptive_water.py \
  --input benchmarks/zaff/adaptive_water_20260911/input.json \
  --output /path/to/new-results.json --exclude-electrostatics-12-13
```

The diagnostic runtime API is
`ZaffSeedDynamicsRuntime(model, exclude_electrostatics_12_13=True)`.
The default remains the previous all-pairs reference, so the test policy is
explicit and reversible. No parameter artifact was rewritten. The complete
electrostatic response is handed to the existing ZAFF/SONIC objective; no
GFN-FF/SONIC path is introduced.

Sixteen targeted tests pass locally and on each remote host. They cover
topological masks, near-zero and long-range Gaussian kernels, direct/FMM
agreement, self-hardness retention, genuine relaxed-charge derivatives,
explicit flow/site solvers, implicit local response, and preservation of
the water seed's other terms. The broader local selection passes 86 tests,
including the existing architecture, SONIC, native-kernel and GFN-FF tests.
Ruff and `git diff --check` pass.

## Limits and next step

This is a fixed-topology diagnostic, not a reactive exclusion prescription.
The seed-level option currently requires ordered atom-centered charge sites
and the implicit local-pair QEq/SQE artifact. Virtual-site mappings, legacy
explicit seed artifacts and alternative EEQ/surrogate response models are
rejected rather than assigned guessed masks or inconsistent reference biases.
The lower-level charge-response operators accept explicit site-pair masks.

The next parameterization stage must decide the final electrostatic policy
and fit bonded equilibrium values and curvatures consistently with the other
terms. GFN-FF is a useful comparator, not QM ground truth. Independent test
geometries, additional chemical families and dissociation checks remain
necessary; the present water result alone does not certify them.
