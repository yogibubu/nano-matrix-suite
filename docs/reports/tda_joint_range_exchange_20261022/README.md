# Joint short-range exchange and 100% long-range tail

## Question and result

The user correctly pointed out that a 100% exchange tail must be tested with
a potentially **smaller** short-range coefficient, rather than holding the
constant-response scale 0.9 fixed. This Oracle study, completed 2026-10-22,
therefore varies both parameters. The ground-state reference and original
Ohno Coulomb interaction are unchanged.

**Compensation is observed, but it does not improve this benchmark over the
constant-exchange response.** As omega increases, the best sampled training
scale decreases from 0.886 to 0.832, 0.775, 0.644 and 0.316. Even after this
adjustment, both the training MAE and the external MAE increase. This result
applies to the defined model, scanned range and reused reference sets; it is
not a proof against long-range exchange in other models or CT benchmarks.

## Defined model

\[
g_K(R)=\gamma_0(R)\left[a_{SR}+(1-a_{SR})
\operatorname{erf}\!\left(\omega/\gamma_0(R)\right)\right],\qquad
a_{SR}=\lambda a_{GS},\quad a_{LR}=1,
\]

where `gamma0=1/sqrt(R^2+eta_AB^-2)` is the original Ohno function. Fractions
`a_GS` are 0.20 for B3LYP and 0.25 for PBE0. Lambda is a shared scale,
not an absolute HF fraction. The coefficient is included in `g_K`, so it is
not multiplied by `a_GS` a second time.

The LR interaction follows by integrating the Gaussian integral representation
of Ohno from zero to omega: `gamma_LR=gamma0*erf(omega/gamma0)`. The remaining
part is SR. For omega>0 the exchange tail tends to `1/R` with coefficient one.
For omega=0 the response is exactly constant-fraction Ohno. Onsite LR terms
are finite and retained; their effective fractions are
`a_SR+(1-a_SR)*erf(omega/eta_A)`. No backend two-electron integrals, new SCF
calculation or ground-state range-separated Fock is used.

## Results on common assigned states

The five profiles below were selected **only from training data**, one per
omega, by minimum molecule-weighted MAE after actual full-space
rediagonalizations. The table reports ordinary state-averaged MAE in eV.
All profiles have the same 30 training and 34 external assigned states.

| omega / bohr^-1 | SR scale lambda | Training MAE | External MAE | External accurate-state guard failures |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.88627826 | 0.4709 | 0.4435 | 2 |
| 0.005 | 0.83211561 | 0.4737 | 0.4672 | 2 |
| 0.010 | 0.77468241 | 0.4809 | 0.4928 | 2 |
| 0.020 | 0.64353106 | 0.5038 | 0.5461 | 2 |
| 0.040 | 0.31555378 | 0.5691 | 0.6502 | 3 |

For comparison, the user-proposed constant lambda=0.9 gives 0.4727/0.4466 eV
(training/external), and original lambda=1 gives 0.5273/0.5143 eV.
The constant 0.9 point is measured in the preceding fixed-SR study, not
interpolated from neighboring scales.

The training selection objective (equal molecule weights) also deteriorates:
0.4440, 0.4478, 0.4556, 0.4795 and 0.5463 eV at increasing omega.
Thus the trend is not an artifact of using a different selection objective
from the displayed pooled MAE.

For the first nonzero-tail profile, external family MAEs are 0.1393 eV
(n-to-pi*), 0.6372 (pi-to-pi*), 0.7990 (Rydberg), and 0.5855 (charge transfer).
The best sampled constant profile gives 0.1337, 0.6202, 0.7433 and 0.5299 eV,
respectively. The tail does not improve any of these pooled family means in
that comparison.

### Protecting originally accurate states

An additional profile was selected from all training trials that satisfy the
previous guard: original absolute error at most 0.15 eV must not increase by
more than 0.10 eV. The best feasible sampled profile also has **omega=0**, with
lambda=0.95631468. Its training/external MAEs are 0.4910/0.4742 eV and no
training or external guard fails. No external exception was used to set it.
The lower-MAE profiles around 0.9 retain several individual regressions.

## Selection and numerical checks

- Eighteen training pairs: omega values 0, 0.005, 0.01, 0.02 and 0.04;
  three SR scales around the training first-order weighted-MAE optimum,
  plus an interior guarded candidate where the linearized guard interval is
  nonempty. Actual spectra, not linear predictions, determine selection.
- Eight training species, each B3LYP and PBE0: 16 references and 288 solves.
- Six frozen profiles (five per-range candidates plus one guarded profile)
  then evaluated on eight external species, both functionals: 96 solves.
- Total 384 full-virtual-space TDA solves. No SCF is repeated. Lowest-root
  pools extend twelve ranks beyond the highest target, capped at 32 roots.
- All 64 previously assigned targets remain reliably matched for the external
  comparison profiles. Matching requires amplitude overlap >=0.7 and a
  two-sided margin >=0.1. No nearest-TBE-energy selection is used.
- Eight other external target assignments remain unresolved, as before.
- Maximum recomputed residual is 3.5092e-11 hartree; no negative excitation
  roots occur in this joint grid.
- Minimum effective atom-pair exchange eigenvalue is 0.002391 hartree in the
  sample. This finite check does not prove positivity for arbitrary systems.
- The study is a sampled two-parameter exploration, not a continuous global
  optimization. Omega below 0.005 is not resolved by this grid. The external
  set was already used in preceding studies and is not a fresh blind test.

## Interpretation

Lowering the SR coefficient is necessary to compare the tails fairly, and
the compensation is numerically clear. It is not exact: the LR contribution
and a change of SR exchange have different state dependence. In particular,
the leading small-omega LR kernel is nearly constant across atom pairs and
lowers all excitation energies, while reducing SR exchange raises them with
state-dependent slopes. Fixed imported orbital gaps do not supply a matching
ground-state response to this change.

The evidence therefore supports retaining the simple constant scale near 0.9
for further work, rather than adopting a 100% tail on this evidence. Production
defaults are unchanged by this diagnostic study. The existing API can express
the constant choice directly as `OhnoTDAParameters(exact_exchange=0.9*a_GS)`.

## Artifacts and reproduction

`protocol.json` contains the proposed training grid and formula;
`training_scores.json` all actual training scores; `frozen_pairs.json` the
selection frozen before joint-study external calculations; `training/` and
`holdout/` state-level results; `summary.json` all comparisons and guards.
Both `training_status.json` and `holdout_status.json` confirm successful
completion. QUEST provenance, geometry and CC BY-SA 4.0 attribution are in
`../tda_jk_finalization_20261022/protocol.json` and its `inputs/`.

Run `tools/qualification/qualify_tda_joint_range_exchange.py` with
`/example/compute-workspace/.venvs/matrix/bin/python` in the isolated Oracle root
`/example/compute-workspace/MATRIX-runs/tda-jk-qualification-20261022-v1`, followed by
`tools/qualification/summarize_tda_joint_range_exchange.py --plot`.
No production package source or default is modified for these scans.

The fixed-SR and onsite-preserving controls are documented in
`../tda_long_range_exchange_20261022/` and
`../tda_exchange_tail_control_20261022/`. Neither control is substituted for
the joint-parameter comparison above.

![Joint compensation and accuracy](joint_range_sensitivity.png)
