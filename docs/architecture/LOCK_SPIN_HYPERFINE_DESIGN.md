# LOCK spin and hyperfine design

## Scope

LOCK adds field-free fine and hyperfine structure to the coupled
rovibrational Hamiltonian. The current implementation targets isolated,
nondegenerate electronic states of linear, symmetric-top and asymmetric-top
molecules. It supports an arbitrary number of nuclear spins and quadrupolar
nuclei, followed by electron-spin and electron-nuclear interactions.

External electric and magnetic fields, strongly coupled electronic states and
case-(a) electronic orbital angular momentum are later extensions. Their data
contracts must remain representable by the operator model selected here.

## Literature basis

The design combines three established approaches.

1. Pickett's SPFIT/SPCAT formulation uses a modified Wang rotational basis,
   general spherical-tensor operators and configurable spin-coupling schemes.
   The production programs support up to nine spins and use the common
   `N + S = J`, followed by nuclear-spin coupling, convention.
2. The variational polyatomic treatment of Yachmenev and Küpper first solves
   the spin-free rovibrational problem, stores reduced matrix elements of each
   molecular rank-2 tensor, and assembles the quadrupole Hamiltonian on demand.
   Its collective nuclear-spin basis has no intrinsic limit on the number of
   quadrupolar nuclei and preserves molecular symmetry.
3. Modern variational hyperfine treatments express Fermi-contact,
   electron-nuclear dipolar, nuclear spin-rotation and electric quadrupole
   interactions as scalar products of irreducible tensors. PGOPHER and the
   effective-Hamiltonian work on open-shell asymmetric tops demonstrate the
   need for electron spin, multiple states, symmetry and mixed intensities in
   the same diagonalization.

Primary references:

- H. M. Pickett, *J. Mol. Spectrosc.* **148**, 371 (1991),
  <https://doi.org/10.1016/0022-2852(91)90393-O>.
- C. M. Western, *J. Quant. Spectrosc. Radiat. Transfer* **186**, 221 (2017),
  <https://doi.org/10.1016/j.jqsrt.2016.04.010>.
- A. Yachmenev and J. Küpper, *J. Chem. Phys.* **147**, 141101 (2017),
  <https://doi.org/10.1063/1.5002533>.
- Q. Qu, S. N. Yurchenko and J. Tennyson, *J. Chem. Theory Comput.* **18**,
  1808--1820 (2022), <https://doi.org/10.1021/acs.jctc.1c01244>.
- J. M. Brown and T. J. Sears, *J. Mol. Spectrosc.* **75**, 111 (1979),
  <https://doi.org/10.1016/0022-2852(79)90153-X>.
- J. Liu, *J. Chem. Phys.* **148**, 124112 (2018),
  <https://doi.org/10.1063/1.5021946>.

## Architecture decision

Three implementations were compared.

| Candidate | Numerical properties | Cost | Decision |
| --- | --- | --- | --- |
| Explicit formulas for one or two nuclei | Fast for the cases already coded, but every new coupling scheme requires new formulas and phase-sensitive branches | Small only for the present scope | Qualification adapter only |
| Fully uncoupled product basis in all magnetic quantum numbers | Simple and independent of a coupling convention | Basis size contains all `M` degeneracies and grows prohibitively with every spin | Small-system reference only |
| Symmetry-blocked coupled basis with irreducible tensors and spin-free contraction | Exact in the retained contracted space; all spins and interactions share one recoupling engine | Small field-free blocks, reusable tensor elements and efficient partial diagonalization | Production implementation |

The selected design is the third candidate. It combines the generality of the
variational tensor formulations with the small block structure of effective
Hamiltonian programs. The first two candidates remain independent numerical
oracles, so optimization never removes the ability to detect phase, sign or
indexing errors.

## Selected representation

### Spin-free contraction

LOCK first solves the existing rotational, LAM-rotation or rovibrational
Hamiltonian. For every retained state it stores energies, symmetries and
reduced matrix elements of the molecular tensors needed by the spin terms.
Spin is then added in this contracted basis. This preserves the current fast
rotational and DVR solvers and prevents multiplication of the primitive DVR
dimension by every spin degeneracy.

### Coupling tree

The current field-free coupling tree is

```text
N + S -> J
I1 + I2 -> I12; I12 + I3 -> I123; ... -> I
J + I -> F
```

For closed-shell molecules `S=0` and `J=N`. The nuclear branch is generated
recursively, so the number of spins is unrestricted by the data structure.
Catalog assignments use the stored sequence of intermediate nuclear angular
momenta.

All angular momenta are stored as doubled integers (`two_N`, `two_S`,
`two_J`, `two_I`, `two_F`). Triangle rules therefore use exact integer
arithmetic, including half-integer spins.

### Symmetry and blocks

In zero field the Hamiltonian is scalar and explicitly block diagonal in total
`F`. `M_F` is omitted from the energy basis and contributes its exact `(2F+1)`
degeneracy. Molecular and torsional symmetry are inherited from the contracted
spin-free matrix elements. Torsional nuclear-spin weights carried by those
states enter the partition function and line intensities.

The rotational functions use the existing LOCK representation with an
optional modified Wang transformation for symmetry blocks. Complex Hermitian
storage remains supported because odd-rank and off-diagonal tensor components
need not be real in every representation.

## Operator model

Every contribution is represented as a scalar contraction of molecular and
spin irreducible tensors. A term records its rank, acting leaves in the
coupling tree, units, symmetry and reduced-matrix-element provider.

The supported field-free Hamiltonian is

\[
H = H_0 + H_{\mathrm{sr}}^{e} + H_{\mathrm{zfs}}
  + \sum_n \left(H_Q^{n}+H_{\mathrm{sr}}^{n}
  +H_{\mathrm{fc}}^{n}+H_{\mathrm{dip}}^{n}\right)
  + \sum_{n<m} H_{\mathrm{ss}}^{nm}.
\]

The terms are:

- electron spin-rotation, `N . epsilon . S`;
- electron zero-field splitting for `S >= 1`;
- nuclear electric quadrupole coupling for every `I >= 1` nucleus;
- nuclear spin-rotation;
- electron-nuclear Fermi-contact and anisotropic dipolar coupling;
- nuclear spin-spin scalar and anisotropic dipolar coupling.

Cartesian input tensors are represented by their six symmetric components.
Isotropic terms are kept separately and the tensor conversion takes the
traceless rank-2 projection. Phase conventions, Cartesian-to-spherical
transforms and Wigner symbols are implemented in one shared module.

Matrix elements are assembled with Wigner-Eckart reduction and cached Wigner
3-j, 6-j and 9-j symbols. Line strengths use the same reduced dipole matrix
elements and final mixed eigenvectors; hyperfine intensities are not attached
after diagonalization as scalar correction factors.

## Production execution

The public Python layer validates the physical model, evaluates and caches the
angular-momentum factors, and builds immutable block terms. A C++17 kernel in
`matrix_rovib._lock_native` assembles those terms without Python callbacks.
Coordinate contraction uses optimized NumPy/BLAS `einsum` operations and does
not materialize primitive DVR Kronecker matrices.

For each `two_F` block the planner:

1. enumerates only basis functions that satisfy exact integer triangle rules;
2. groups operator contributions by tensor rank and by the spins on which they
   act;
3. caches Wigner symbols and phase factors with doubled-integer keys;
4. contracts coordinate-dependent molecular tensors with retained spin-free
   eigenvectors once and reuses them across all compatible spin blocks;
5. assembles each Hermitian block with a selectable compiled or Python backend;
6. chooses dense LAPACK diagonalization for small or nearly full spectra and a
   matrix-free Hermitian operator with ARPACK for a small low-energy fraction.

The planner selects the solver from measured block dimension, requested level
count and an explicit memory budget. Sparse coordinate storage is used only
when an assembled block is demonstrably cheaper than dense storage; otherwise
the direct dense kernel avoids sparse bookkeeping. Independent blocks can be
scheduled in parallel, while each block is deterministic for a fixed thread
count.

Robustness checks run before diagonalization: every tensor is finite and in the
declared frame, each Hamiltonian block is Hermitian within a scaled tolerance,
all basis states obey the coupling tree, and every iterative eigenpair passes a
residual and orthogonality test. Failed iterative solves retry with a larger
Krylov space and then fall back to dense diagonalization when the memory budget
allows. Eigenvectors in degenerate clusters are canonicalized by symmetry and
parent-state overlap so assignments do not change between solvers.

Qualification combines analytic angular-momentum limits, the existing
quadrupole reference engine, Python/C++ assembly parity and literature spectra.
This keeps independent checks outside the optimized assembler.

## Data contract

The first schema is `matrix.lock.spin_hyperfine.v1`. Its `xyzin` projection is
the `#SPIN_HYPERFINE` section. It contains:

- electronic spin and electronic-state identity;
- selected coupling tree;
- one stable atom/isotope identifier for every nuclear spin;
- nuclear spin as `two_I`;
- quadrupole and nuclear spin-rotation tensors in MHz;
- electron spin-rotation and zero-field-splitting tensors in MHz;
- per-nucleus Fermi-contact and electron-nuclear dipolar tensors in MHz;
- pairwise nuclear spin-spin tensors in MHz;
- tensor frame, axis convention, source and uncertainty metadata.

The format uses arrays of nuclei and interactions. It has no numbered
`nucleus_1`/`nucleus_2` fields and therefore no structural limit on the number
of spins.

LAM-dependent rank-2 tensors are stored in
`matrix.lock.lam_rotation_surface.v5` as named arrays with trailing dimension
six. Their names contain the electronic term, stable isotope label or stable
pair of isotope labels. Missing arrays fall back to constants in the spin
model.

## Implementation sequence

1. **Complete:** implement the coupling tree, doubled-integer quantum numbers,
   Wigner cache, tensor conversion and independent scalar reference checks.
2. **Complete:** add arbitrary multi-nuclear quadrupole coupling to the native rigid rotor.
3. **Complete:** add isotropic and anisotropic electron spin-rotation for isolated case-(b) states.
4. **Complete:** add zero-field splitting, Fermi contact and electron-nuclear dipolar terms.
5. **Complete:** add nuclear spin-rotation and nuclear spin-spin interactions.
6. **Complete:** generate mixed fine/hyperfine line strengths and assignments.
7. **Complete for DVR/LAM:** contract rank-2 operators and dipoles over LAM and LAM--rotation wavefunctions.
8. **Complete for the current workload:** retain the compiled block assembler;
   direct NumPy/BLAS contractions avoid primitive DVR Kronecker matrices. Move
   a contraction to C++ only when a recorded profile shows a material gain.

The coupled field-free builder is the production path because it removes
`M_F` degeneracy and produces much smaller blocks.

## Qualification

The implementation must satisfy the following gates.

- `S=0` with no nuclear interactions reproduces current LOCK energies and
  intensities bit for bit.
- One- and two-quadrupole cases reproduce the existing reference engine and
  independent SPFIT/SPCAT catalog examples.
- Three-or-more-spin synthetic cases agree between coupled and uncoupled
  builders and are invariant under unitary changes of coupling tree.
- Equivalent-nucleus permutations give the expected allowed spin symmetries
  and statistical weights.
- The published HO2 `1_01 <- 0_00` microwave multiplet is reproduced from the
  reported fitted constants without refitting: six assigned components give
  an RMS residual of `0.0752 MHz` and maximum absolute residual of
  `0.1672 MHz`.
- A system with `S >= 1` verifies zero-field splitting and electron-nuclear
  hyperfine mixing against an independent variational reference.
- Transition-strength sums are invariant under coupling-tree recoupling and
  satisfy the spin-free sum rule.
- Python and C++ Hamiltonians agree to near machine precision for every term.
- Every returned eigenpair satisfies a scaled residual below `1e-11`, and the
  eigenvector Gram matrix differs from identity by less than `1e-10`.
- Dense, sparse and matrix-free paths produce the same selected eigenvalues to
  `1e-9 MHz` or better and preserve transition-strength sums.
- Performance reports record wall time, peak memory, block dimensions, density,
  solver and backend on Linux and macOS. The compiled production builder must
  be at least five times faster than the coupled Python reference on the
  agreed multi-spin benchmark and must never use more memory than the planner's
  declared budget.

## Architectural consequence

The present two-nucleus compatibility implementation is retained only as a
qualification source. Production fine and hyperfine calculations will use the
general tensor and coupling-tree engine. This same engine becomes the spin
layer of the later LAM-SAM-rotation Hamiltonian, avoiding a second rewrite when
coordinate-dependent spin tensors are introduced.

## Implementation status

The native increment now provides:

- sequential coupling paths for an arbitrary number of nuclear spins;
- exact doubled-integer Clebsch--Gordan and Wigner algebra;
- multinuclear electric-quadrupole coupling in field-free `F` blocks;
- isolated case-(b) electron spin with isotropic and anisotropic electron spin
  rotation and zero-field splitting;
- per-nucleus Fermi-contact, electron-nuclear dipolar and isotropic nuclear
  spin-rotation coupling;
- isotropic and dipolar nuclear spin-spin coupling;
- mixed-state hyperfine intensities and full lower/upper assignments;
- contraction of scalar and rank-2 spin surfaces over DVR/LAM wavefunctions;
- Hermitian rank-1 spin--LAM momentum surfaces
  `1/2 {e_mu_alpha(q),p_mu} S_alpha` for one to four LAM coordinates;
- Abelian permutation--inversion species products, nuclear-spin statistical
  weights and optional removal of symmetry-forbidden rovibrational states;
- compiled C++ block assembly with an independently selectable Python path;
- JSON and `#SPIN_HYPERFINE` model contracts, a resolved-level artifact and the
  `matrix lock spin-hyperfine` command;
- eigensystem residual, orthogonality and Hermiticity qualification;
- a literature fixture and deterministic HO2 validation report in
  `docs/reports/lock_ho2_literature_validation_20261015.json`.
