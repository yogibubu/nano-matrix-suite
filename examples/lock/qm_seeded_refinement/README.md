# QM-seeded experimental refinement: 2-methylfuran

This example starts from a single B3LYP/aug-cc-pVTZ description of
2-methylfuran and refines a compact LOCK torsion-rotation model against measured
lines. It uses three distinct inputs from the same open article:

- equilibrium rotational constants and the internal-axis direction;
- the computed one-dimensional torsional surface, represented by `V3` and
  `V6`, together with `F` and `rho`;
- 53 measured `vt=0,1`, A/E transitions selected deterministically from the
  published 17,894-line table.

The source is Bruckhuisen *et al.*, *Molecules* **27**, 3591 (2022),
[DOI 10.3390/molecules27113591](https://doi.org/10.3390/molecules27113591).
The supplement URL and SHA-256 identities of the archive and line-list PDF are
frozen in `experimental_lines.json`.

Run from the repository root after installing LOCK with its native extension:

```bash
python examples/lock/qm_seeded_refinement/run.py \
  --workers 4 \
  --out docs/reports/lock_qm_seeded_refinement_20261015.json
```

The same published inputs are also available through the general QM predicate
contract. This keeps a theoretical value usable as an initial value while a
glob predicate supplies a separately auditable soft constraint:

```bash
matrix lock qm-seed \
  examples/lock/qm_seeded_refinement/qm_predicates_seed.json \
  examples/lock/qm_seeded_refinement/qm_predicate_observations.json \
  --validation-fraction 0.25 --workers 4 \
  --out qm-predicate-fit.json
```

`qm_predicates_seed.json` applies predicates to the rotational tensor, the
torsional kinetic metric, rho coupling, and Fourier potential. The generated
request contains the exact expanded paths and the fit result reports each
standardized predicate residual and its contribution to chi square.

## What is fitted

The core variables are scales of `A`, `B`, `C`, `F`, the a-axis component of
`rho`, `V3`, and `V6`. The extended model also refines all nine higher-order
operators reported in Supplementary Table S1: `k5`, `Fv`, `c2`, `Delta_ab`,
`Lv`, `Gv`, `k4`, `Nv`, and `HK`. The variables begin at one, so the initial model is the
QM model. Gaussian priors keep the inverse problem tied to its theoretical
origin. Dimensionless multipliers convert the two Fourier scales to MHz inside
the Hamiltonian and improve trust-region conditioning.

Every fourth line in source order is excluded before fitting. The committed
run therefore uses 39 lines for refinement and 14 lines only for validation.
It reports data rank, augmented rank, covariance, boundary contacts, serial
versus parallel eigenvalue parity, Hermiticity, and backend identity.

## Result and scientific limit

On the committed Apple arm64 run, the training RMS decreases from 213.626 to
0.818 MHz and the unseen-line RMS from 414.078 to 2.000 MHz. Four worker threads
accelerate the `J=0...35` prediction benchmark by 1.30x, with zero
serial/parallel energy difference at printed precision.

This is a workflow and model-diagnosis example, not a replacement for the
published BELGI-Cs fit. The paper used 21 parameters plus fixed `F` and reached
about 0.109 MHz over 17,894 lines. The 16-parameter LOCK model contains the published higher-order operator
families, but it uses a small low-J subset and a direct PAS-to-DVR mapping rather
than reproducing every BELGI-Cs convention. Boundary contacts and the remaining
validation residual are retained as model-adequacy diagnostics.

## LOCK advantages exercised here

- One typed surface carries the QM potential, kinetic coefficient, `rho`, the
  rotational tensor, and centrifugal distortion into the experimental fit.
- Variational DVR treats A and E torsional functions in the same calculation.
- QM values can be starts, fixed predicates, or Gaussian priors.
- A holdout measures prediction instead of training agreement alone.
- The fit cache, normalized variables, forward Jacobian, compiled C++ assembly,
  and two-level parallel scheduler reduce repeated Hamiltonian work.
- The same contracted functions can continue into dipole intensities, multiple
  nuclear spins, electron spin, fields, and rovibronic coupling.
