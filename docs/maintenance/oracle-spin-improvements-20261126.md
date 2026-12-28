# ORACLE and resident spin GFN2: five improvements, 26 November 2026

This implements the first five accepted improvements. Fukui acquisition is
excluded. Scientific calculations run on verified Oracle, not the laptop.

## Fragment spin and capture sites

Capture perception now also accepts a fragment whose absolute saved atomic
spin populations sum to at least 0.15 electron although every atomic value
is below 0.15. In that delocalized case, candidate atoms have at least 45% of
the fragment's largest absolute population. The existing localized threshold
and evidence are preserved. Delocalized evidence is explicitly distinguished.
These thresholds are perception conventions, not a new electronic observable
or an estimate of the number of unpaired electrons. Signed spin populations
and their molecular conservation are retained unchanged.

## Persistent electronic and response state

`SpinPolarizedGFN2Calculator.evaluate(..., checkpoint_path=...)` saves one
compressed, atomically replaced numeric NPZ snapshot. It uses no pickle or
executable object deserialization. Scientific identity includes exact geometry,
charge, multiplicity, constructor options, locality, relevant environment,
source/parameter content hashes and an optional explicit spin-seed hash.
Checksums validate every array; incompatible identity and corrupted data fail
explicitly. Portability does not depend on hostnames, hardware or Python ABI.

Incomplete SCF checkpoints retain densities or orthogonal sparse projectors,
iteration number, energy history and bounded DIIS state. Converged checkpoints
retain the two-channel stationary state and available properties. They resume
without new SCF iterations; a subsequently requested gradient or Mayer analysis
uses that stationary state directly. Stability results are retained separately
from convergence. An explicit initial seed must be supplied consistently when
reopening its checkpoint. `resume=False` deliberately starts a fresh snapshot.

Use both electronic and response checkpoints for resumable full curvature:

```python
result, hessian = calculator.evaluate_hessian(
    xyz,
    checkpoint_path="OH.scf.npz",
    response_checkpoint_path="OH.response.npz",
)
```

The response snapshot is additionally bound to the actual stationary density.
It saves completed Cartesian columns and their CPSCF residuals, not a large
archive of AO response tensors. Unfinished directions resume; completed
columns are never solved again. A single unfinished GMRES direction is solved
afresh from the persisted reference. Checkpoints are runtime data outside Git.

## Direct analytic Hessian-vector products

`calculator.hessian_operator(xyz, checkpoint_path=...)` prepares a reusable
operator; `operator.apply(direction_bohr)` returns total, explicit and response
products in Hartree/bohr², plus the CPSCF residual. The direction has shape
`(natoms, 3)`. `evaluate_hessian_vector_product` is the one-shot convenience
entry point. No nuclear finite differences or full Cartesian derivative tensor
are used. Full Hessians assemble columns through this same operator.

The implementation reuses directional overlap/Fock derivatives and existing
coordinate VJP/explicit nuclear owners. The remaining spin metric terms are
contracted through the same coordinate VJP. AO response is still dense and
memory-budgeted; it is not a fully sparse CPSCF solver. Sparse stationary
references must certify against the dense response functional before use.

## Sparse finite-temperature occupations

`sparse-eigsh` now supports independent fixed-count Fermi occupations in both
spin channels and includes the electronic entropy in the Mermin free energy.
An adaptive lowest-energy Ritz window bounds omitted occupation by 1e-12;
eigenpair residuals must be below 1e-9. Expanding the window never densifies
AO Fock/overlap matrices. A complete vector basis may be needed at high
temperature; its memory is explicitly budgeted. This is not a claim of linear
scaling or lower wall time than dense diagonalization.

`auto` routes a sufficiently large finite-temperature problem to sparse eigsh.
SP2 remains explicitly zero-temperature and must certify idempotency; known
failures in degenerate/intermediate projectors are reported, with no silent
solver replacement or relaxed acceptance. Sparse finite-temperature Hessian
response reconstructs Fermi occupations at the same temperature and validates
the stationary density/Fock before differentiation.

## Electronic quality and requested spin sectors

Each native spin result includes `electronic_quality`: actual convergence
residuals, frontier gaps when available, fractional occupations, separate
channel electron counts, occupation-tail bounds, signed/absolute spin totals
and the atomic participation ratio `(sum(abs(spin)))² / sum(spin²)`. SP2 does
not invent orbital gaps that its projector calculation never computed.

`evaluate(..., analyze_stability=True)` optionally finds the lowest local
Mermin curvature, including orbital rotations and finite-temperature diagonal
occupation variations at fixed Nalpha and Nbeta. It reports stable, unstable,
inconclusive or not_checked, with the eigenpair residual and declared tangent
sector. This tests collinear local stability; it does not certify spin-flip
stability or a global spin ground state. In particular, convergence alone is
never labelled stability. Very stiff directions below the declared occupation-
derivative cutoff are excluded from the active tangent space.

`compare_multiplicities(xyz, (1, 3), checkpoint_directory=...)` explicitly
compares up to 16 allowed requested sectors, with the same geometry, solvent,
temperature and Hamiltonian. It validates the complete sector list before
launching and retains separate checkpoints. Failed sectors remain visible and
make `ordering_complete=False`; relative energies refer to converged requested
sectors only. Close generic-xTB spin-state orderings still require higher-level
confirmation; no parameter refit is introduced here.

ORACLE preserves quality in `#XTB_POPULATION` and its caches. API, batch, CLI
and GUI expose optional stability and the checkpoint directory. For example:

```bash
oracle analyze OH.xyz -o OH.xyzin --population-method matrix-spgfn2 \
  --multiplicity 2 --population-density-solver sparse-eigsh \
  --population-temperature 300 --population-stability \
  --population-checkpoint-directory ./spin-checkpoints
```

When an ORACLE cache directory is configured, its `spin-checkpoints` child is
the default persistent store. The configuration key
`population.analyze_stability` is boolean. Stability/checkpoint options require
an explicit native spin method; they cannot silently launch a calculation
under `auto` or change the standard CM5 calibration contract.

## Qualification

The targeted Oracle/Linux suite passed 124 tests with no failures, errors or
skips: the previous 92 cases plus 32 new cases. Eighteen existing Torch/ALPB
deprecation warnings remain. Tests cover interrupted SCF and Hessian recovery,
property upgrades without SCF, explicit broken-symmetry checkpoint identity,
array corruption, delocalized capture sites, finite-temperature sparse/dense
energies and analytic gradients (gas and ALPB water), positive/negative ions,
occupation tails and memory refusal, direct analytic HVP against one declared
gradient-difference stencil, automatic finite-temperature routing, CLI/Qt
controls and cache/serialization. Stability curvature also agrees with an
independent orbital-rotation energy difference; stretched symmetric H2 is
correctly diagnosed as unstable while its broken-symmetry solution is stable.

The C64H129 radical (193 atoms, 64 heavy atoms) also passed at 300 K:

| Quantity | Sparse/dense difference |
| --- | ---: |
| Mermin free energy | -7.38e-11 Hartree |
| Largest atomic charge difference | 8.25e-9 electron |
| Largest atomic spin difference | 5.15e-9 electron |

The separate Ritz windows retained 197 and 196 vectors. Their unequal lengths
exposed a native entropy-interface shape requirement; the sparse adapter now
pads only omitted zero occupations before calling that shared owner, with a
specific regression test. The previous completed dense reference was verified
and reused without SCF. Sparse acquisition and checkpoint recovery forbade AO
densification. Final snapshot sizes were 7.0 MB dense and 2.7 MB sparse. This
large molecule has effectively integer occupations at 300 K; fractional-
occupation response is independently tested on the small radical cases.

Compact JUnit, logs, source hashes and the large-system comparison are retained
beside the repository in `nano-matrix-oracle-spin-improvements-20261126`.
Only source, tests and documentation enter the local commit. Oracle's clean
checkout receives a fast-forward bundle; no push or publication is performed.

## Subsequent workflow pass

The [follow-up workflow qualification](oracle-spin-workflows-20261126.md)
adds instability following, geometry density transport, controlled SCF recovery
and sparse AO CPSCF. Its sparse response supersedes the dense-only response
limitation described in this initial report; the dense route remains available
as an explicit audit. It also adds independent radical/ionic/iron controls and
PBE0 spin-gap comparisons.
