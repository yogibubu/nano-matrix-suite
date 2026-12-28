# ORACLE native populations and spin-polarized GFN2 — 26 November 2026

## Implemented scope

ORACLE analysis now selects saved data, MATRIX-GFN2, MATRIX-spGFN2, PBE0 or
MP2 through the same API, CLI, batch request and desktop controls. Native
solver, electronic temperature and ALPB solvent are configurable. The legacy
`--bond-order-model matrix-gfn2` option selects the standard native path.
No automatic PBE0-to-xTB substitution or CM5 calibration transfer occurs.

The old ORACLE call requested CM5 from a GFN2 API that explicitly rejected
CM5. Native acquisition now uses the actual SCC charges, Mayer orders and
Mulliken spin populations. Standard GFN2 retains its restricted-orbital
definition. The new internal spin-polarized implementation solves separate
alpha/beta Fock matrices and occupations with the published shell spin term.
Its parameter table is pinned, attributed and distributed with license texts.
tblite is an independent test reference, not a runtime executor.

`#XTB_POPULATION` preserves model definitions, charge, multiplicity, solver,
executor request and the spin-parameter fingerprint. It cannot be consumed
as the existing APOC CM5 contract. Capture-site perception reads the saved
spin and sparse Mayer pairs. Native topology overrides cover geometric
candidates, including their exact zero values, without expanding every
molecular pair or repeatedly densifying a lazy matrix.

Cache keys separate geometry, electronic state, method and executor settings.
The memory cache works without a disk cache. Nonconverged, nonfinite,
incomplete or state-inconsistent populations are rejected; a changed cached
request is rejected. Rigid rotations preserve saved populations. Geometry
projection requires recomputation or an explicit fresh electronic request.
Enriched XYZ reads charge and multiplicity from its authoritative BASIC
section, including GUI reanalysis after an edited geometry is imported.

## Derivatives, solvent and sparse calculations

- The spin gradient is analytic and includes the spin Pulay contribution.
- The complete Hessian is analytic. It includes explicit nuclear curvature,
  coupled charge/multipole/spin response, and separate alpha/beta chemical
  potential and occupation response at finite temperature. It reuses the
  resident explicit nuclear kernels and matrix-free GMRES implementation.
- ALPB enters the SCF, energy, gradient and complete Hessian through the
  existing solvent owners. Differences of gradients are validation only.
- Sparse SP2 uses two separate certified projectors. A failed projector is
  reported. Sparse iterative diagonalization (`sparse-eigsh`) is separately
  selectable and supports cases where intermediate SP2 purification fails.
  At this initial qualification both sparse methods required zero temperature;
  [the subsequent five-improvement pass](oracle-spin-improvements-20261126.md)
  adds certified finite-temperature sparse eigsh and persistent checkpoints.
- Sparse SCF and analytic gradients do not materialize a dense AO matrix.
  Iterative Ritz vectors retain O(nao*nocc) storage; this is not an assertion
  of linear scaling. A full Cartesian Hessian has an independently budgeted
  dense AO response workspace. Sparse references must certify their projector
  and Fock in that response metric before curvature is returned; no replacement
  SCF is silently run.

The audit found a real dense/sparse Hamiltonian mismatch: the automatic dense
integral cutoff and the sparse integral support differed. The spin variant
now uses a shared explicit 20-bohr AO cutoff, separate from its sparse algebra
halo. Ordinary GFN2 keeps its existing automatic default. An explicit cutoff
takes precedence over the experimental environment variable. A regression
test compares dense and sparse overlap/core matrices with that environment
variable deliberately set to a conflicting value.

Existing PBE0/CM5 L0 hydrogen-bond and ZAFF0 calibrations remain separate.
Native SCC data do not enter their CM5-only training contract. NN/alternate
parameter overlays, external embedding and a fully sparse Cartesian Hessian
response are not claimed by this spin implementation.

## Qualification

Numerical work ran only on verified `oracle.sns.it`, Linux x86_64, Python
3.11.15, with one BLAS/OpenMP thread. The laptop received source changes,
static checks, import and parser checks only. Mac Studio refused SSH; no
numerical qualification on that host is claimed.

Tests cover closed shells, radicals, positive and negative ions, Fe(II),
broken-symmetry initialization, charge/spin conservation, cache separation
and rejection, serialization, downstream capture perception, the actual Qt
selector, and the standard GFN2/ORACLE regression paths. Independent tblite
comparisons include energies, charges, Mayer orders and analytic gradients.
Complete spin Hessians are checked against directional differences of analytic
gradients for OH and a distorted methyl radical, in gas and ALPB water.
Checks include raw reciprocity, translational invariance and CPSCF residuals.
Sparse gas/ALPB comparisons also forbid dense AO materialization during SCF
and gradients and compare complete analytic curvature with the dense reference.

On C64H129 (193 atoms, 64 heavy atoms), the zero-temperature sparse iterative
solver and the dense spin solver, using the shared cutoff, differed by:

| Quantity | Maximum difference |
| --- | ---: |
| Total energy | 7.38e-11 Hartree |
| Atomic charge | 8.25e-9 electron |
| Atomic spin population | 5.15e-9 electron |

The total sparse charge was approximately -1.75e-10 electron and the total
spin was 0.9999999999998 electron. Completed dense results were reused from
cache during diagnostics. The reported smoke-call timings include cache I/O
and are not a dense/sparse speed comparison. SP2's failed large-system
intermediate was retained as a diagnostic finding, not counted as a success
or hidden by relaxing a convergence threshold.

Detailed JUnit, logs, source hashes and compact numerical evidence are stored
outside the repository in `nano-matrix-oracle-audit-20261126` alongside this
working repository. No large archives or numerical checkpoints enter Git.
Publication remains deferred. The user requested a local commit and then
explicitly authorized synchronization of the clean Oracle checkout at
`/home/enzo/Documents/nano-matrix-cleanup-20261120`. This synchronization uses
a local Git bundle and a fast-forward update; no GitHub push is authorized.
The final targeted suite passed 92 tests with zero failures, errors or skips.

## Literature-informed next improvements

The subsequent [five-improvement pass](oracle-spin-improvements-20261126.md)
implements the confidence, stability, spin-screening and delocalized-radical
items below. Fukui and spatial spin-map acquisition remain proposals:

1. Condensed Fukui indices from a fixed-geometry N/N±1 acquisition with explicit
   spin/solvent contracts and a declared calculation budget; reuse this
   population owner instead of adding another electronic parser.
2. Confidence reporting from frontier gaps, response conditioning, spin
   localization and SCF stability; distinguish a converged solution from a
   reliable spin-state ordering. Delocalized radicals also warrant reviewing
   the existing fixed threshold used by capture-site heuristics.
3. Controlled spin-state screening, followed by higher-level confirmation for
   close states. Keep the published generic spin constants as the default;
   property-specific refits require their own profiles and qualification.
4. Export the actual two-channel density through the existing density-analysis
   owners for spatial spin maps, rather than calling an atomic population a
   three-dimensional spin density.

Primary sources:

- [GFN2-xTB original method](https://doi.org/10.1021/acs.jctc.8b01176).
- [Spin-polarized GFN methods and spin-state screening](https://doi.org/10.1002/jcc.27185).
- [Official xTB spin-polarization documentation](https://xtb-docs.readthedocs.io/en/latest/spgfn.html).
- [Pinned tblite atomic spin constants](https://github.com/tblite/tblite/blob/66175172f1e80b899fd67f79128ee27b2be8dafa/src/tblite/data/spin.f90).
- [Spin parameter optimization and transferability](https://doi.org/10.1002/jcc.27482).
- [Official xTB Fukui calculation documentation](https://xtb-docs.readthedocs.io/en/latest/sp.html).
