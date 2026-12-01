# Long-range exchange at fixed lambda=0.9: control study

This Oracle study on 2026-10-22 keeps the imported ground-state orbitals,
energies, full virtual spaces and original Ohno Coulomb interaction fixed.
It examines the user-proposed constant response scale 0.9 and a 100% exchange
tail. These fixed-short-range results are controls, not a joint optimization;
see `../tda_joint_range_exchange_20261022/` for the subsequent joint study.

## Defined range separation

Let `gamma0=1/sqrt(R_AB^2+eta_AB^-2)` be the original Ohno interaction and
`a_SR=0.9*a_GS`, where `a_GS=0.20` for B3LYP and 0.25 for PBE0. The exchange
interaction, including its coefficient, is

\[
g_K=\gamma_0\{a_{SR}+(1-a_{SR})\operatorname{erf}(\omega/\gamma_0)\}.
\]

This follows by splitting the Gaussian integral representation of Ohno at
`u=omega`: `gamma_LR=gamma0*erf(omega/gamma0)` and
`gamma_SR=gamma0-gamma_LR`. The SR coefficient is `a_SR`; the LR coefficient
is one. No backend ERIs are required. For every positive omega the exchange
tail tends to `1/R`, while omega=0 is exactly the constant-response model.

The finite onsite LR contribution is retained. Its effective coefficient is
`a_SR+(1-a_SR)*erf(omega/eta_A)`; it is not equal to `a_SR` when omega>0.
This is a semiempirical response model, not an ab-initio range-separated
ground-state HF/DFT calculation.

## Fixed-short-range results

Every row uses the same 30 training and 34 external assigned states, followed
by amplitude overlap. All energies below are MAE against frozen QUEST TBE,
in eV. Eight other external targets remain unresolved as before.

| omega / bohr^-1 | Training MAE | External MAE |
| ---: | ---: | ---: |
| 0 (constant lambda=0.9) | 0.4727 | 0.4466 |
| 0.005 | 0.4997 | 0.5026 |
| 0.010 | 0.5622 | 0.5835 |
| 0.020 | 0.7558 | 0.7735 |
| 0.050 | 1.3760 | 1.3958 |
| 0.100 | 2.4298 | 2.4008 |
| 0.200 | 4.1460 | 3.9779 |

The original lambda=1 constant model has training/external MAEs of
0.5273/0.5143 eV. Thus constant lambda=0.9 improves the external mean by
0.0677 eV, about 13.2%. Four training and two external originally accurate
states violate the previous 0.10 eV absolute-error regression guard. The two
external exceptions are cyclopropenone/PBE0 A2 n-to-pi* (0.0066 to 0.2245 eV)
and nitrobenzene/PBE0 A2 n-to-pi* (0.0024 to 0.2222 eV).

At fixed lambda=0.9 the LR contribution worsens the pooled MAE. This does not
answer whether a lower SR coefficient jointly fitted with omega can improve
the response; that question is tested separately, without holding 0.9 fixed.

### Why the small-omega shift is nearly uniform

For small omega,

\[
\gamma_{LR}=2\omega/\sqrt\pi+O(\omega^3d_{AB}^2),
\qquad d_{AB}=1/\gamma_0.
\]

Because the sums of occupied-occupied and virtual-virtual Löwdin charges are
the respective identity matrices, the leading additional exchange contributes
`-(1-a_SR)*2*omega/sqrt(pi)` to every excitation energy (Hartree).
At omega=0.005 this is approximately -0.126 eV for B3LYP and -0.119 eV for
PBE0. The measured pooled shift is about -0.1224 eV. The fixed imported
ground-state Fock is not recomputed to compensate this response contribution.

## Diagnostics and reproduction

- 32 references, 224 new full-virtual-space TDA solves. All 64 assigned states
  remain reliably matched at all seven omega values.
- Maximum eigenvector residual: 3.0076e-11 hartree.
- At omega=0 the diagnostic operator agrees with the production constant
  exchange operator within 1.4211e-14 hartree on the comparison vectors.
- Effective exchange atom-pair matrices remain positive definite in these
  calculations; the minimum eigenvalue is 0.00913 hartree. This finite sample
  check is not a proof for arbitrary elements/geometries.
- Negative excitation roots occur in four reference/profile cases at
  omega=0.1 and twenty at omega=0.2. They are reported without clipping.
- These are exploratory reused QUEST samples, not a fresh blind test.

`protocol.json` defines the model; `cases/*/result.json` contains state-level
energies, overlaps, residuals and onsite fractions; `summary.json` aggregates
the common-state comparisons. QUEST provenance and CC BY-SA 4.0 attribution
are in `../tda_jk_finalization_20261022/protocol.json` and `inputs/`.

Run `tools/qualification/qualify_tda_long_range_exchange.py` in the isolated
Oracle root `/example/compute-workspace/MATRIX-runs/tda-jk-qualification-20261022-v1`, using
`/example/compute-workspace/.venvs/matrix/bin/python`. Then run
`tools/qualification/summarize_tda_long_range_exchange.py --plot`.
`source_initial.py` preserves the source matching the original protocol hash;
the later script adds the independent `--tail-only` diagnostic mode without
changing this default formula. Production source/defaults are unchanged.

![Fixed-SR sensitivity](long_range_sensitivity.png)
