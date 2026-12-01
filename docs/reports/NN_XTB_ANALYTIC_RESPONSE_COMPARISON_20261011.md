# NN-xTB response status and independent comparison (2026-10-11)

## Current result

The complete molecular NN Hessian is assembled analytically, including all
geometry/parameter, parameter/parameter and neural-curvature terms. The
production Hessian routes perform no displaced SCF evaluations. Existing
CPSCF, AO integral, CAMM and D4 kernels are reused.

Full-matrix gradient-difference checks pass for H2O, CH2O, H2S, NH3 and
tiopronin. The largest tiopronin discrepancy is **6.30e-7 Eh/bohr²** across
all **3,249 entries** of its 57-by-57 matrix. The independent provisional
Rust water Hessian agrees within **1.39e-8 Eh/bohr²**. The development-history
section below records earlier limitations, not remaining missing blocks.

## Scope and provenance

This audit concerns the **molecular closed-shell** MATRIX-GFN2 NN overlay and
the independent, explicitly experimental `gfn2-rs-python` **0.6.1** Rust
implementation. The compared provisional model is
`nnxtb-v0.6.1-provisional.gfn2nn`, SHA-256
`ccd73e3e18c28559ba816dba59ea63d1fae5bb4c5ccc330de459ad7b64a4c339`.
It is **not** the authors' published NN-xTB model. The Rust source was used as
an independent numerical oracle and for identifying response terms, not copied.

## Implemented and checked in MATRIX

All **33 active molecular head-energy adjoints** now use analytic stationary
SCC contractions: H0, repulsion, third-order and hardness SCC, coordination
radius coupling, AES/CAMM, D4 pair/ATM globals, and the basis-moving
`shell.exp` head. The latter differentiates normalized STO-nG overlap,
dipole, quadrupole and H0 exponent scaling, then contracts shell/atomic
charge and multipole responses together with the energy-weighted-density
Pulay term. There is no hidden converged-SCC finite-difference fallback:
unknown heads raise `NotImplementedError`.

The STO integral exponent derivatives agree with independent native AO
integral differences for s, p and Cartesian d contractions. Converged-SCC
head adjoints agree with central energy differences for the active heads on
water; the exponent check covers O 2s/2p and both H 1s shells. The NN test
module passed **36/36** with the provisional model before adding the final
extra exponent-shell assertions; that extra targeted test is run separately.

An independent `gfn2_rs` 0.6.1 executable with fallback disabled on
`validation/references/h2o.xyz` reported:

| Quantity | Independent Rust reference | MATRIX comparison |
| --- | ---: | ---: |
| NN total energy (Eh) | -4.8381177597326355 | -4.838117759732389 (difference 2.5e-13) |
| Largest Cartesian gradient difference (Eh/bohr) | — | 8.5e-9 |
| Largest Cartesian Hessian difference (Eh/bohr²) | — | 1.19e-6 |

That earlier Hessian comparison used MATRIX's **semi-analytic directional**
`evaluate_nn_hessian_mixed_response`, versus the Rust implementation's
`--hessian-mode analytic`. It validates the assembled surface within that
tolerance; it did **not** certify MATRIX's Hessian as fully analytic. The
completed analytic implementation described below agrees with the stored
independent water-Hessian reference within **1.39e-8 Eh/bohr²**, without
displaced SCF evaluations (the test tolerance remains `3e-6 Eh/bohr²`).

## Analytic Hessian development history

The intermediate limitations in this section describe the earlier staged
implementation. The completed assembly and its validation are recorded below.

For learned parameters `p(R)`, the exact molecular Hessian is

`E_RR + E_Rp p_R + p_R^T E_pR + p_R^T E_pp p_R + Σ_i E_p_i (p_i)_RR`.

MATRIX has analytic neural `p_R`, neural curvature `(p_i)_RR`, and all first
parameter adjoints `E_p`. The standalone
`evaluate_nn_fixed_parameter_hessian(...)` now supplies an analytic CPSCF
`E_RR` on the overlaid state; on water its maximum difference from a
`1e-4`-bohr central difference of the frozen-parameter gradient is below
`5e-6 Eh/bohr²`. This does **not** make the total NN Hessian analytic: the
existing four-block assembler still uses directional SCC probes. A complete
analytic replacement needs (1) parameter-direction AO overlap/Fock sources for every head,
including exponent-moving integrals, AES/CAMM and D4/ATM charge response;
(2) coupled CPSCF solutions for these sources; and (3) explicit mixed and
second parameter derivatives of the stationary functional. Validate each
block independently, then total reciprocity, acoustic sum rule, finite
differences of the analytic NN gradient, and the Rust analytic matrix on
water, ethane and tiopronin. Do not label the route fully analytic before
those checks pass.

The pair repulsion now has analytic directional `E_pR` and `E_pp` rules,
including the light–light exponent branch and clamped `repa` shifts.
`evaluate_nn_repulsion_chain_hessian(...)` combines these with the existing
pair `E_RR`, neural Jacobian and neural curvature into a fully analytic
**repulsion-only** NN Hessian. Its water columns agree with central differences
of the full repulsion NN gradient and satisfy reciprocity. For the
basis-preserving H0 heads, the analytic `dH0/dp` tensors can now be contracted
with a CPSCF `dP/dp` to obtain the orbital-relaxation part of `E_pp`; the
level–level slice agrees with converged-density differences. A zero-density
guard that had incorrectly suppressed off-diagonal H0 Fock sources was fixed.
These were components, not a replacement for the semi-analytic total NN
Hessian. The missing SCC, AES/D4 and basis-exponent CPSCF sources were then
addressed as described below.

Subsequent implementation added analytic parameter-direction Fock sources
for the SCC hardness/cubic heads and analytic AES moment-potential and D4
charge-potential sources. The latter includes ATM. The basis-moving
`shell.exp` direction now supplies both AO overlap and complete fixed-density
Fock sources (H0, SCC, CAMM/AES and D4/ATM). Each source is passed to the
same converged GFN2 CPSCF kernel. A combined-direction test across H0, SCC,
AES, D4 and `shell.exp` agrees with converged-density differences. The D4
global-head fixed-charge `E_pp` action is also analytic and independently
checked. These tests use finite differences only as an external reference.

The explicit fixed-geometry `E_pp` actions for SCC, AES and D4 now include
the cross-family CPSCF response of shell charges, atomic multipoles and D4
charges. A combined H0/SCC/AES/D4/`shell.exp` direction agrees with
converged-SCC differences of the SCC and AES/D4 head adjoints. Exact second
STO-nG AO overlap, dipole and quadrupole derivatives with respect to shell
exponents (bra–bra, bra–ket and ket–ket) have been implemented and checked
against differences of the existing analytic first derivatives.

The existing H0 head-adjoint directional contraction now accepts a geometry
direction and reuses the ground-state coordinate CPSCF and coordination-number
derivative kernels. Its `E_pR` result agrees with frozen-shift converged-SCC
differences on water. At fixed geometry, its H0 `E_pp` action agrees with the
corresponding converged-SCC head-adjoint differences. The second AO exponent
integrals are now contracted with the full stationary H0/SCC/AES/D4 functional,
including the CPSCF density and energy-weighted-density responses. The
`shell.exp` row of `E_pp` agrees with converged-SCC head-adjoint differences
for a cross-family direction on water.

The `shell.exp` geometry–parameter action `E_pR dR` is now analytic and
individually callable. It reuses the ground-state coordinate CPSCF,
CAMM directional response, and H0 derivative kernels, with a new exact
STO-nG coordinate–exponent AO integral contraction and a D4 pair/ATM
charge-potential geometry direction. The complete stationary H0/SCC/AES/D4
contraction agrees with frozen-shift converged-SCC head-adjoint differences
on water; a rigid translation gives zero. The coordinate CPSCF reference
uses the already certified dense AO derivative matrix route: the separate
sparse directional Fock source was not used as the NN qualification path.

## Completed total analytic Hessian

`GFN2Calculator.evaluate_nn_hessian_analytic(...)` now assembles

`H = E_RR + E_Rp J + J.T E_pR + J.T E_pp J + sum_i(E_p_i * p_i,RR)`.

The new assembler in `matrix_gfn2/nn_xtb_hessian.py` reuses the resident
ground-state Hessian, coordinate CPSCF, parameter CPSCF, normalized STO-nG
exponent derivatives, CAMM responses and neural JVP/VJP/curvature routines.
The remaining explicit SCC geometry terms, AES geometry/CN terms and D4
pair/ATM global-head geometry terms are differentiated analytically.
`atom.rcov` has an analytic CN Jacobian and its directional derivative.
Its CPSCF source is resolved into the existing H0 level and AES valence-CN
sources, including cross responses of the exponent adjoints.

Both `E_pR` and `E_pp` contain the stationary density, energy-weighted density
and moving-basis responses. The two mixed contributions are assembled as
`J.T E_pR + (J.T E_pR).T`; the parameter block is `J.T E_pp J`.
The raw matrix reciprocity is measured before symmetrization. The result
also reports the separate pre-symmetrization reciprocity of the resident
fixed-parameter block, translation and CPSCF residuals. Both reciprocity
checks fail explicitly above 2e-6 Eh/bohr². A bounded cache reuses exact,
immutable exponent AO derivatives across columns; centers, exponents and
contractions are part of its keys.

The tiopronin check exposed missing dispersion connections in the resident
fixed-parameter block: the radial derivative of the pair charge potential,
the ATM charge/geometry and charge/charge responses, and the use of neutral
instead of instantaneous charges in the explicit ATM Hessian. These are now
connected using the existing D4 coefficient derivatives, ATM Hessian-vector
kernel and charge Hessian. The NN surface retains a dense, charge-dependent
ATM graph; the baseline non-NN neutral-ATM convention is unchanged.

`evaluate_independent_hessian` selects the analytic GFN2 or analytic NN
route according to `nn_enabled`. The compatibility method
`evaluate_nn_hessian_mixed_response` and NN branches of `numerical_hessian`,
`sycart_numerical_hessian` and `hessian_vector_product` now use the analytic
matrix. The displaced-SCC implementation is retained only as the explicitly
named `evaluate_nn_hessian_mixed_response_audit`. The legacy analytic-result
`chain_rule_error` property denotes block-sum rounding, not an independent
numerical error estimate.

Validation uses the provisional model identified above. Full Cartesian
matrices were compared against central differences of the complete analytic
NN gradient at a 2e-4 bohr displacement, with new tests that prohibit every
SCF call at displaced geometry or shifted parameters during analytic assembly.
Separate tests compare all active head responses against reconverged
stationary adjoints, check rotational covariance at a nonstationary geometry,
and prohibit numerical fallbacks in the public APIs.

| Molecule | Largest full-matrix difference (Eh/bohr²) | Raw reciprocity (Eh/bohr²) | Translation residual (Eh/bohr²) |
| --- | ---: | ---: | ---: |
| H2O | 2.13e-7 | 1.22e-13 | 6.41e-14 |
| CH2O | 6.61e-7 | 3.76e-13 | 1.66e-13 |
| H2S | 2.02e-8 | 5.02e-14 | 4.22e-14 |
| NH3 | 1.15e-7 | 2.60e-13 | 1.74e-13 |

For tiopronin (`tests/fixtures/nn_xtb_tiopronin.xyz`, 19 atoms), the complete
57-by-57 matrix was compared with independently computed central differences
of all 57 Cartesian gradient columns (2e-4 bohr). All 3,249 entries pass the
unchanged 5e-6 absolute / 5e-5 relative tolerance: maximum error 6.29825e-7,
RMS error 4.86707e-8 Eh/bohr². The translation residual is 5.97097e-13 and
the chain-rule block reconstruction residual is 5.55e-17 Eh/bohr².
The separate fixed-parameter pre-symmetrization reciprocity residual is
9.03319e-7 Eh/bohr²; it is exposed and checked, not hidden by symmetrization.
The tiopronin reference and analytic calculation use SCF energy tolerance
1e-14 Eh, wavefunction tolerance 1e-12 electrons and mixer tolerance 1e-11.
The numerical audit was partitioned into eight independent column groups;
it is not part of the production Hessian implementation.

The final ordinary NN suite reports **71 passed, 1 deselected** (the
opt-in tiopronin Hessian calculation). Three non-NN Hessian regressions also
pass: analytic directional derivatives, independent-SCF retained Hessian,
and matrix-free versus dense Hessian consistency. The slow tiopronin test
also passes: its three independent random-direction errors are 1.68e-7,
1.01e-7 and 1.28e-7 Eh/bohr², its NN-chain reciprocity residual is 4.63e-13,
and the largest CPSCF residual is 3.23e-10. It is enabled with
`MATRIX_NNXTB_TEST_LARGE=1`; all NN tests require
`MATRIX_NNXTB_TEST_MODEL` to point to the provisional model. The ordinary
suite is reproducible with:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=packages/matrix-gfn2/src \
  pytest -p no:cacheprovider -q tests/test_matrix_gfn2_nn_xtb_model.py \
  tests/test_matrix_gfn2_nn_analytic_hessian.py -k 'not tiopronin_full'
```

The supported qualification domain is the molecular closed-shell surface
with integer final occupations; embedding and frozen symmetry remain outside
the NN calculator contract. The analytic derivative qualification does not
change the provisional status or training provenance of the model.

## Scientific reference boundaries

- [Bannwarth, Ehlert and Grimme, *GFN2-xTB* (2019)](https://doi.org/10.1021/acs.jctc.8b01176)
  specifies the baseline self-consistent Hamiltonian, multipolar electrostatics
  and density-dependent dispersion. It does not define the NN parameter
  overlay or provide an NN Hessian.
- [Xia et al., *NN-xTB* (2026)](https://doi.org/10.1038/s41467-026-73184-z)
  describes bounded environment-dependent Hamiltonian parameter shifts and
  reports energy, force and vibrational-frequency results. Agreement with the
  provisional `gfn2-rs` model is **not** a scientific-equivalence claim for
  the published model or its training set.
- [Batatia et al., *MACE* (2022)](https://papers.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html)
  supplies the equivariant message-passing architecture; it is not a
  reference for GFN2 SCC or CPSCF derivatives.
- [Alizadeh et al., *Periodic GFN2-xTB in CP2K* (2026)](https://doi.org/10.26434/chemrxiv.15003939/v1)
  addresses periodic Ewald and k-point aspects cited by `gfn2-rs`; it does
  not validate this molecular NN Hessian. ASE and spin-polarized/Ln-xTB
  references cited by `gfn2-rs` are similarly outside this closed-shell
  molecular comparison. The cited [divide-and-conquer xTB study
  (2025)](https://doi.org/10.1002/jcc.70255) concerns SCC scaling, not the
  molecular NN derivative identities.
- [`gfn2-rs-python` 0.6.1](https://pypi.org/project/gfn2-rs-python/0.6.1/)
  calls its NN implementation experimental and reports a fully analytic
  molecular NN Hessian. Its source documentation distinguishes the provisional
  retrained model from the published NN-xTB model and records its current
  accuracy limitations; derivatives of its own PES can be correct even when
  that PES is not uniformly better than plain GFN2.
