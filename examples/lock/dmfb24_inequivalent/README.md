# 2,4-dimethylfluorobenzene: non-equivalent two-top qualification

The published system has two inequivalent methyl rotors and a particularly
low barrier for the para top.  `qualify.py` imports the published BELGI
rotational constants, rho-axis magnitudes and angles and exercises all five
reported torsional species.  It verifies Hermiticity, separation of the
non-equivalent species, and analytic derivatives for both rho axes.

`import_reference.py` checksum-verifies the archived RSC supporting PDF and
recreates `source/dmfb24_885_lines.csv`.  The frozen file contains every line,
the rounded XIAM and BELGI residuals, and a species-stratified 80/20 role.
`fit_network.py` performs a blind sparse term-value reconstruction using the
general LOCK assignment-network solver.  It predicts 145 connected validation
lines at 4.124 kHz RMS; disconnected validation edges are reported rather than
silently anchored.

`belgi_model.py` maps every published BELGI term into general product-DVR
operators.  In particular, `MultiLAMP1RotationAnticommutatorTerm` represents
the independent cubic family $p_\mu\{J_a^2,J_b\}/2$, so the $q_K$ and $r_K$
terms do not require a 24DMFB-specific implementation.  `qualify.py` retains
the independent effective-ERHAM derivative check.

`fit_hamiltonian.py` is the first end-to-end physical fit: it consumes all 885
assigned transitions, binds every repeated state to one persistent eigenstate,
tracks quasi-degenerate manifolds by adaptive continuation, evaluates the
hybrid exact/finite-difference Jacobian, and adds the published QM constants
and barriers as explicit predicates.  The published non-rigid `Ka,Kc` fields are
resolved with the general IDIAG energy-order mapper, and the production run
used a 15 by 15 product grid, 81 contracted LAM states, and 200
requested roots assembled directly in the exact product-symmetry sectors.  Run it
with

```console
python examples/lock/dmfb24_inequivalent/fit_hamiltonian.py --workers 4
```

The machine-readable result is written to
`docs/reports/lock_dmfb24_full_hamiltonian_20261018.json`.  A result whose
optimizer status is `failed` is deliberately retained as a negative
qualification: all lines were evaluated, but it does not establish BELGI
equivalence.  The 24-evaluation audit reduces the all-line RMS from 94.896 to
63.712 MHz but does not converge; its largest residual is 458.584 MHz.  The
assignment-only network result remains a separate diagnostic
and must not be interpreted as a Hamiltonian reproduction.

Primary source: S. Khemissi et al., *Phys. Chem. Chem. Phys.* **26**, 402
(2024), DOI `10.1039/D3CP04748B`.

## General manifest fit and numerical qualification

`fit_general_manifest.py` translates the Table 4 expansion into 50 generic
operator words and 30 fit parameters. The two fixed kinetic constants stay in
the geometric reference surface. All other changes are evaluated through the
general LOCK operator engine; no torsional species has an independent fitted
frequency correction. The 709 training and 176 validation roles are retained
from the frozen source CSV. Six QM predicates constrain rotational constants
and potential coefficients. Weak priors on the remaining coefficients are
explicitly recorded in the generated request.

The earlier 15 by 15 grid and 81-state contraction are not convergence
certificates. Grid convergence and LAM contraction convergence must be checked
separately, at the fitted parameter values. `validate_general_manifest.py`
performs those checks without refitting, preserves states by exact wavefunction
overlap, and embeds Fourier coefficients on a common grid when grids differ.

Use the sources from this checkout, especially when other nano-MATRIX
checkouts are also installed in editable mode:

```sh
export PYTHONPATH=packages/matrix-core/src:packages/matrix-chem/src:packages/matrix-dvr/src:packages/matrix-oracle/src:packages/matrix-smith/src:packages/matrix-rovib/src
python examples/lock/dmfb24_inequivalent/fit_general_manifest.py \
  --grid 39 --lam-states 401 --x-scale jac --max-nfev 100 \
  --output /tmp/lock-general-fit.json
```

Each improving evaluation writes an atomic `.checkpoint.json` containing the
coefficients, continued level indices, overlap diagnostics and history. Resume
with `--resume /path/to/file.checkpoint.json`. Increasing `--lam-states`
transfers the saved states by overlap before the fit starts. A frozen
`.request.json` records all observations, predicates, priors and optimizer
controls. `status` reports optimizer termination; the independent convergence
check is necessary before interpreting a small RMS as a physical result.

Operator-only fits prepare one reusable `LAMRotationWorkspace` automatically.
The workspace retains the geometric and generic-operator contractions. A
surface digest rejects reuse after any change to the geometric core. Gradients
are evaluated together within the same invariant product sectors as the
eigensolver. The eigensolver grows sector root counts until every omitted
sector eigenvalue is certified above the requested global energy cutoff.

```sh
python examples/lock/dmfb24_inequivalent/validate_general_manifest.py \
  --checkpoint /tmp/lock-general-fit.checkpoint.json --base-states 401 \
  --states-scan 481 --grid 39 --check-grid 45 \
  --output /tmp/lock-general-fit-convergence.json
```
