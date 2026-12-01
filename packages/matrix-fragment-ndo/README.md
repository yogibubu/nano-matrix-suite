# MATRIX Fragment-NDO prototype

This package is a separate experimental path. It reuses ORACLE fragment
records (`matrix-fragments`) and the existing `GFN2Calculator` for isolated
intrafragment references; it does not change the production GFN2 solver.

The current core provides:

- conversion of one-based ORACLE atom indices to a validated fixed-charge
  fragment partition;
- converged per-fragment GFN2-xTB energies, gradients, and retained orbital
  states for the charge-localized zeroth-order reference;
- an analytic eigensolution for real symmetric two-level blocks;
- extraction of a requested bond AO pair from a retained GFN2 orbital state,
  including its intrabond overlap and local two-electron charge descriptor;
- bond-end bases whose neutral primitive exponents and contraction come from
  GFN2 STO-nG parameters, with an explicit small charge-response correction
  and analytic coefficient derivative;
- accumulation of supplied frozen NDO interfragment energy/gradient terms;
- extraction of fragment Mulliken shell charges and GFN2 shell hardnesses,
  followed by cross-fragment SCC gamma electrostatics and its explicit
  frozen-charge nuclear gradient;
- cross-fragment GFN2 pair repulsion and D4 dispersion, including analytic
  radial and coordination-number derivatives at frozen fragment charges;
- second-order single charge-transfer and double-excitation energy and
  analytic-gradient contributions, with explicit rejection of intruder gaps;
- generation of overlap-driven occupied-to-virtual CT mono-excitations from
  fragment GFN2 orbitals, with analytic AO-overlap and damping derivatives and
  explicit MO-energy-gradient inputs.
- CPSCF derivatives of fragment MO energies and Mulliken shell charges,
  reused from each retained GFN2 fragment calculator and scattered into the
  full molecular coordinate frame.
- Gaussian short-range damping of mono-excitation couplings, including its
  analytic Cartesian derivative before the perturbative sum.
- an all-distance interfragment NDO evaluator reusing GFN2's Laplace FMM plus
  hierarchical softened-kernel correction, with analytic shell-charge
  response;
- rank-pruned CT overlap integrals, with a full-AO setting and an integral
  work report so the approximation can be increased until it recovers the
  complete contraction.

The interfragment electrostatic provider uses the GFN2 shell hardnesses and
gamma kernel without changing them. The explicit repulsion and D4 terms reuse
GFN2 parameters; D4 gradients include analytic response through GFN2
coordination numbers and fragment shell charges. A reproducible four-point water-dimer
diagnostic is available at `scripts/calibrate_water_dimer.py`. Its calibration
now includes these terms. CT matrix elements and their analytic derivatives
use the first-order estimate ``(eps_i + eps_a) S_ia / 2`` and the same
short-range damping as the perturbative correction. The caller may obtain the
required analytic MO-energy and shell-charge derivatives from
`analytic_fragment_responses`; these feed CT, SCC NDO, and D4 gradients. The
CT estimate and fitted scale are not yet validated as a reproduction of full
GFN2. The result intentionally depends on the selected fragments; no
partition-invariance constraint is imposed.

Interfragment repulsion, D4, frozen NDO, and CT providers share the explicit
local atom-pair graph. D4 storage and evaluation are pair-packed; the classical
provider returns the active-pair report and conservative omitted D4-energy
and coordination-number bounds for the selected cutoff. `build_fragment_pair_graph`
exposes possible/active cross-fragment pairs, fragment edges, and fill fraction.
`scripts/measure_pair_sparsity.py` generates cubic tiled-water structures and
prints JSON measurements. At 20 bohr, its 512-water (1536-atom) structure has
47,998 geometric candidate pairs out of 1,178,880 possible atom pairs, and
46,462 active cross-fragment pairs out of 1,177,344 (3.95% cross-fragment
fill). These counts measure pair sparsity on a constructed geometry; they are
not an end-to-end timing or a scaling demonstration. The overlap block for each
retained fragment edge is still represented as a dense block.

The cutoff comparison in `cutoff_and_cluster_benchmark.json` shows why the
local-pair graph cannot truncate NDO electrostatics: for the 27-water
81-atom test cluster, 20 bohr omits 0.1349 Ha in NDO energy and gives a maximum
gradient difference of 2.14e-3 Ha/bohr. The omitted D4-energy bound does not
bound this NDO error. Replacing the NDO cutoff with FMM while retaining local
D4/CT gives a 4.82e-5 Ha total-energy difference and a 4.52e-7 Ha/bohr maximum
gradient difference versus all-pairs evaluation; the NDO component itself
agrees within 2e-16 Ha and 2e-16 Ha/bohr. Repulsion+D4 now contracts the D4
coordination gradient once globally and batches radial atom-pair terms,
removing the prior fragment-edge × all-pairs loop. On the existing 27-water
timing geometry, three end-to-end repeats gave medians of 0.661 s all-pairs
and 0.536 s FMM/local; the CT stage was 0.130 s in each. FMM accuracy is
controlled by its requested precision and the hierarchical correction; the
reported tree bound covers the gamma-minus-Coulomb correction, not all FMM
library error.

FMM fragment-pair corrections are additive: evaluating exact corrections for
every interfragment pair recovers the all-pairs NDO energy and gradient. Each
correction carries the fragment signature and is rejected if applied after
changing the partition; recomputing with the new fragments creates valid
corrections for that choice. The rank-pruned CT path is likewise refinable by
increasing the AO rank; `None` uses the full AO block. On the rotated tiled
water tests up to 81 atoms, rank 1 evaluated about 59% of the local contracted
overlap integrals, with energy and maximum-gradient differences below
5.3e-11 in the tested geometries. These CT errors are measured for this test
set only.

CT channel pruning by occupied/virtual centroids uses localized centers stored
in `FragmentXTBReference`. The reference localizes the converged fragment
orbitals with the Pipek–Mezey routine and stores both centers and the
canonical-to-localized orthogonal transform. The localization rotates only
equal-occupation orbitals. CT still evaluates every retained excitation with
canonical eigenvalues and analytic CPSCF eigenvalue derivatives; localized
centroids only gate a complete fragment occupied-to-virtual channel, so no
canonical energy or derivative is assigned to an individual localized
orbital. A directed channel is retained only when its occupied and virtual
centroids lie within `ct_cutoff_bohr`; the default cutoff is
`min(pair_cutoff, 3 * range)`. If localization data are unavailable, all
interfragment channels are retained. For every selected fragment-pair
direction, the full AO overlap block and analytic derivatives are used. Prior
centroid-screening measurements derived from canonical Mulliken moments are
not evidence for this LMO path and are not claimed here. The CT overlap
derivative contracts AO integrals
directly with Cartesian MO coefficients, avoiding the full atom-by-AO-by-AO
derivative tensor. The close-contact water-dimer rank test is in
`ct_rank_pruning_close_water_dimer.json`. Across five repeats, rank 1 took a
median 0.0027 s versus 0.0065 s for full AO, while changing CT energy by
7.62e-6 Ha and the maximum gradient component by 2.18e-5 Ha/bohr. These timings
are for a six-atom microbenchmark; the energy and gradient errors mean rank
pruning is not a generally controlled CT approximation. It remains opt-in, and
full AO contraction remains the default.

The separate CT range/scale train/holdout diagnostic is in
`ct_calibration_diagnostic.json`. Its training-only best point requires scale
7.45, with 1.70e-3 Ha holdout energy RMSE and 3.33e-3 Ha/bohr holdout gradient
RMS. That is not a small parameter adjustment and is not adopted. The CT
parameterization therefore remains uncalibrated.

The perturbative API accepts mono-/biexcitation couplings, gaps, and their
derivatives as inputs. The charge-response coefficients and CT range parameter
require fitting and validation; there are no guessed defaults. No
production-method or accuracy claim is attached to this prototype.

The covalent-chain screening audit is recorded in
`covalent_hydrogen_chain_ct_benchmark.json` and can be rerun with
`scripts/benchmark_covalent_lmo_ct.py`. For a linear chain of eight intact H2
fragments (16 atoms; each interfragment boundary is an H-H covalent bond), a
4-bohr centroid cutoff retained 14/56 CT transitions. Against the untruncated
fragment-NDO CT reference, ΔE was 1.03e-6 Ha and the maximum gradient change
was 1.48e-6 Ha/bohr. CT construction plus perturbation summation took a median
2.31 ms versus 8.89 ms untruncated over seven repeats. Including fragment
SCFs, CPSCF responses, classical terms, LMO preparation, and CT, the medians
were 34.5 ms and 40.5 ms, respectively (1.18x for this small case). All 48
Cartesian gradient components of the assembled model were checked by central
finite differences; the maximum discrepancy was 7.1e-11 Ha/bohr for the
filtered model, with unchanged channel membership for every displacement.
This is a small-system validation of the screening path, not a scaling result
or comparison with full-molecule GFN2-xTB. The audit also exposed and fixed a
missing MO-coefficient response term in the analytic CT overlap derivative.

The first basis-adaptation check extracts the strongest requested valence AO
pair from converged GFN2 diatomic Fock/overlap matrices. H$_2$ gives a neutral
bond descriptor; HF and CO give opposite-sign endpoint descriptors. The
charge-response contraction slopes in algebraic unit tests are illustrative
inputs, not fitted parameters. Nuclear derivatives through the bond population
and the adapted electronic energy remain to be implemented.

ORACLE cut proposals are now consumable through
`prepare_oracle_linked_fragment_reference`. It builds one H link atom per
boundary, evaluates the capped local fragment states, and retains the parent
atom/link maps. `OracleLinkedFragmentSystem.pullback_gradient` applies
ORACLE's analytic link-coordinate Jacobian to reference or CT gradients. The
analytic CPSCF now also includes derivatives with respect to moving external
point charges, and the pullback maps those contributions to their parent atoms.
The ethane test cuts C-C into two methane-like closed-shell fragments and
checks pulled-back gradients against finite differences. The 87-atom extended
glycine12 fixture produces seven capped fragments; all converge at zero
electronic temperature with integer occupations when embedded in the retained
ORACLE charge environment (222 fragment-local point-charge sites total). The
reproducible glycine CT-gradient audit is
`benchmarks/matrix_gfn2_tblite_scaling/oracle_linked_glycine_ct_certificate.py`.
For atom 18's y coordinate, with a 1e-4 Angstrom central step, the CT gradient
was 0.00614846 Ha/bohr analytically and 0.00618790 Ha/bohr by finite
differences (absolute difference 3.94e-5 Ha/bohr; audit tolerance 5e-5).

The method-level target is a hierarchy of controlled approximations: relaxing
interfragment pair, orbital-rank, and excitation truncations should approach
the GFN-xTB limit, while the bounded-neighbor regime is intended to retain
linear work for bounded local environments. The localized fragment orbitals
and pair graph should also provide the domains for adding localized MP2
corrections. Intrafragment MP2 is the first target: its intrinsic locality
makes it suitable for calibration against bond lengths and force constants.
For each localized bonding/antibonding pair, the proposed correction is a
pair numerator `K_ii*(R)` over its occupied/virtual energy gap; `K` may use a
Morse-like, inverse-distance, or other calibrated form, fitted to the
equilibrium bond length and force constant. Interfragment MP2 uses the same
pair structure with localized centers, but needs a separate domain choice:
geminal pairs target valence-angle corrections, while larger pair domains can
include effects beyond geminal fragments. Its pair distance is measured
between the localized centroids of the occupied donor and virtual acceptor
orbitals, not between fragment centroids; analytic derivatives must include
the response of those orbital centers. `evaluate_interfragment_classical_terms`
now exposes `d4_scale` for method-specific scaling of its interfragment D4
contribution; the default 1.0 preserves current results and no scale has been
calibrated yet. This does not yet rescale intrafragment D4 inside the GFN-xTB
fragment reference. The current linked-CT evaluator is only one level in that
hierarchy; exact recovery of full GFN-xTB, linear scaling on real systems,
and either MP2 correction are not implemented or claimed.
