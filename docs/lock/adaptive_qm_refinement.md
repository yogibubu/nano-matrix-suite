# Adaptive coupling selection, QM subspaces, and complete-fit benchmarks

This increment follows `1d3250a92`. It does not alter the frozen manuscript,
submission archives, or their scientific results.

## 1. Benchmark the full calculation

```python
from matrix_rovib.api import benchmark_lam_fit
report = benchmark_lam_fit(surface, request, worker_counts=(1, 2), repeats=3)
```

Every complete fit starts from the same declared inputs. Its statistical
stationarity, frequencies, Hamiltonian solves, Jacobian evaluations, elapsed
time and memory record are retained. A separate phase reads the accepted
native workspace and verifies the result without a new eigensystem solve.
Restart replay time is not described as fitting speedup. The benchmark writes
only temporary workspaces; input checkpoint and output paths are removed from
its private copy of the request. BLAS uses one thread under the outer worker
budget. Allocation tracing adds timing overhead and excludes uninstrumented
native allocations. The RSS measurement is the process lifetime high-water
mark, not a per-fit peak or an allocation limit.

`python tests/benchmarks/lock_full_fit.py`, from the configured source-tree
environment, compares frozen and current assemblers on complete synthetic
one- and two-LAM fits, including parallel runs and accepted-workspace replay.
It reports cross-version frequency differences and qualifies timing ratios
only when both solutions pass. Numerical kernel dependencies and the unchanged
serialized selector type are shared. Small cases are deliberately retained:
parallel overhead can exceed useful work. These are numerical benchmarks,
not fits to newly measured molecular spectra.

## 2. Select supplied n-mode couplings by their spectral effect

```python
from matrix_rovib.api import NModeCouplingBlock, select_nmode_couplings
blocks = [
    NModeCouplingBlock('coupling-A', active_pairs=active_terms_A,
                      estimated_cost=1.0),
    NModeCouplingBlock('coupling-B', contracted_pairs=pair_terms_B,
                      prerequisites=('coupling-A',), estimated_cost=2.0),
]
result = select_nmode_couplings(
    base_surface, fixed_coefficient_request, nmode_specification, blocks,
    frequency_budget_MHz=0.001, mandatory_names=(), maximum_evaluations=64,
)
selected_surface = result.surface
```

The implementation reuses GF/TRINITY's `contract_nmode_vscf_to_active_surface`.
Its active/contracted component tuples are unchanged. The specification
contains one-mode polynomial coefficients, powers, frequencies, the active
grid and VSCF controls. There is no dispatch on molecular name. The current
adapter represents a path followed by confined active coordinates sharing the
existing GF active grid. Periodic Fourier surfaces continue to use their
native producer; they must not be represented by an incompatible polynomial.

The base potential must be explicitly declared to include harmonic transverse
zero-point energy (`potential_reference='harmonic-transverse-zpe'`). The adapter
adds the VSCF energy minus that harmonic contribution exactly once, using the
sampled active surface rather than a new polynomial approximation. Supplied
SMITH/ORACLE kinetic, rotational and spin/dipole fields are retained.

Blocks are atomic: all physically inseparable or symmetry-related components
belong in one producer-defined block. Prerequisites and mandatory blocks are
preserved. The selector computes the full supplied model as a reference,
tracks assigned native states, and adds the block with the largest reduction
of frequency-budget error per declared incremental cost. Declared costs govern
ordering; measured wall times are reported but cannot change the selection.
The full-reference comparison captures collective effects that isolated-term
screening can miss. Evaluation budgets are enforced and exhausted runs are
not certified. Evaluated subsets, errors and coupled-mode indices explain the
selection. Experimental residuals do not enter the decision.

A successful result certifies compression only for the requested frequencies
and the available coupling set. It does not certify missing QC couplings,
VSCF correlation error, or basis/grid convergence. Apply the existing numerical
qualification and `fit_lam_model_hierarchy` before claiming a converged fit.
Isolated one-mode contractions remain present; coupled-mode indices do not
mean that other modes have been removed entirely.

## 3. Refine experimental and QM-supported combinations

```python
request['options'].update(
    method='qm_subspace',
    convergence={'mode': 'statistical'},
    max_nfev=100,
)
result = fit_lam_assigned_spectrum(surface, request)
```

The method uses the covariance-whitened experimental Jacobian and physical
parameter scales to find observable combinations by SVD. The default absolute
information floor is one experimental sigma per declared physical scale
increment. This prevents roundoff-sized responses from being counted as
experimental support. `minimum_experimental_singular_value` changes this
explicit floor; zero requests algebraic rank alone. Its orthogonal
complement contains experimentally weak directions. Declared Gaussian priors
and QM predicates must support that complement; otherwise the fit stops with
an explicit error instead of fixing a chosen constant.

All physical parameters are retained in an invertible, orthogonal rotation of
scaled coordinates. This rotation preserves the declared physical trust
metric. The implementation reuses the bounded SVD Levenberg--Marquardt kernel
shared with MORPHEUS and enforces bounds in the original physical coordinates.
Steps are reported in observable and QM-supported combinations. Inverse
experimental singular-value scaling is avoided because it can make curved
spectroscopic valleys arbitrarily thin in optimizer coordinates. The existing
full physical-Jacobian stationarity criterion remains mandatory.
The Hamiltonian, observations, predicates and their weights are
unchanged. Basis directions are local information, not globally identifiable
structural constants or evidence of a unique minimum.

The generic `fit_identifiable_qm_subspaces` API accepts whitened residual and
Jacobian functions, bounds, scales and the leading experimental row count.
Validation rows must stay out of these functions. The native method inherits
LOCK's role and covariance handling. Reports retain initial experimental/weak
directions, the transform, final information sources and accepted iterations.
The accepted linearization is retained when a rejected trial exhausts the
budget, so a final hidden residual evaluation is not needed.

Native accepted-workspace replay is supported. Inner LM state for this method
is not serialized; continuing a nonstationary fit resumes its accepted
physical state and rebuilds the local coordinate transform. Existing
`trust_region` optimizer-state restart is unchanged.
