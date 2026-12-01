# KEYMAKER toolchain audit — 2026-10-04

## Scope and authority

The runtime source of truth is the `nano-MATRIX` monorepo. The `morpheus`
directory under `Documents/git/manuscripts` contains manuscript data and an
older standalone source snapshot; the latter is not used as a runtime package.
The resident FAST_XTB implementation is `matrix_gfn2.GFN2Calculator` from
`matrix-gfn2`. Its `tblite` SCF mode is a local convergence criterion, not an
import or package dependency on TBLite.

## Implemented and checked

- The packaged KEYMAKER protocol library and calculation atlas have pinned
  SHA-256 identities. The library contains versioned routes for SWITCH,
  ORACLE, LINK, APOC, MORPHEUS, FAST_XTB and SF-TDA alongside the existing
  SMITH, ARCHITECT and TRINITY protocols.
- The canonical plan binds protocol versions, hashes and source bytes, rejects
  changed inputs, and records stage artifacts in order. KEYMAKER can execute
  the SWITCH → ORACLE → SMITH foundation through owner APIs. CLI entry points
  expose this foundation and its status. Repeating a plan with another source
  is rejected.
- KEYMAKER can evaluate FAST_XTB energy/analytic gradient, native GFN2 SCC
  charges and bond orders from one converged GFN2 state. It does not recalculate
  them through APOC or CM5. The resident GFN2 bond-order implementation uses a
  Mayer AO expression internally; KEYMAKER returns those exact GFN2 values.
  SF-TDA roots/analytic gradients and the existing LINK SF-TDA optimization
  route are also callable with the resident calculator.
- A water geometry completed the real SWITCH → ORACLE → SMITH → LINK handoff
  through the KEYMAKER CLI. LINK used the resident GFN2 backend, converged,
  retained native SCC charges/bond orders and triggered final ORACLE reanalysis.
  Scoped scientific and KEYMAKER regressions pass.
- With a separately frozen water FCHK, the same plan completed APOC analysis.
  The LINK result retained GFN2-SCC observables while APOC recorded its own
  CM5/Mayer analysis from the FCHK; neither output overwrote the other.
- The ARCHITECT diagonal harmonic owner no longer hard-codes the saccharin
  primitive count of 72. The initial water FCHK is an RHF/STO-3G test file
  with H–O–H order, and its correct pool is R(1,2), R(2,3), A(1,2,3). A
  purported positive fit was an error caused by using R(1,3), the H–H
  distance, and is withdrawn. Recalculation with the LCB26 MP2/def2-TZVP
  water Hessian gives 1613.479 (bend A1), 3818.856 (symmetric stretch A1),
  and 3946.010 cm-1 (antisymmetric stretch). The all-mode diagonal fit gives
  49.819 cm-1 frequency RMS and 0.99886 mean assigned-mode overlap. Its
  frequency gate fails, so ARCHITECT is not admitted. The default exclusion
  of mode 0 has been removed: the water bend must not be silently classified
  as a large-amplitude mode. Repeating the 17-atom saccharin fit with all 45
  vibrational modes and 72 primitives gives 7.000 cm-1 RMS and 0.78356 mean
  overlap. For a fully diagonal field the 0.80 overlap target is advisory;
  the all-mode frequency criterion passes, so this fit is eligible for
  ARCHITECT admission. The overlap and the owner's combined Pareto flag remain
  visible in its report and are not relabeled as passes.
- The archived immutable KEYMAKER route for the symmetric triatomic stretch-coupled
  fit uses one shared O–H diagonal curvature, one H–O–H bending curvature,
  and the explicit O–H/O–H cross curvature. With all three MP2/def2-TZVP
  water modes included it gives a stretch cross curvature of -0.01700307
  hartree per bohr squared, frequency RMS below 1e-9 cm-1, and mean assigned
  overlap 0.998876. The earlier CLI selected it with `--fit-validate-zaff
  --zaff-model stretch-coupled --zaff-engine xyzin`; the current CLI selects
  the general geminal route. The charge input is the
  PCS2 APOC CM5 record, whereas the Hessian is at the nearby MP2 stationary
  geometry (0.00363 Å aligned RMS displacement); this is an explicitly mixed
  provenance technical fit, not a same-geometry electronic calculation.
  Historical canonical plans can select this coupled ARCHITECT branch and
  KEYMAKER runs it after APOC only when a frozen Hessian, ZAFF seed and
  compatible SMITH/APOC outputs exist. It records only an all-mode accepted
  result. A co-located RHF/STO-3G water FCHK technical fixture completed the
  actual SWITCH → ORACLE → SMITH → LINK → APOC → coupled ARCHITECT plan with
  frequency RMS 5.25e-13 cm-1 and overlap 0.99815. This is a plumbing check,
  not the MP2 scientific benchmark. The complete canonical run onward to
  MORPHEUS still needs compatible co-located electronic and rovibrational
  inputs.
  The canonical plan omits ARCHITECT by default. The archived diagonal stage
  required an all-mode frequency pass and reported overlap as advisory; the
  coupled stage required its separate frequency/overlap gates.
- The current KeyMaker ARCHITECT route is now
  `zaff-geminal-coupled-harmonic-fit.v1`. It includes one fitted cross curvature
  for every X–H pair sharing a heavy atom, beyond the old water-only coupled
  route. The general ZAFF field stores these coefficients and uses two
  fourth-power exponential distance switches, so the cross term tends to
  zero if either X–H bond dissociates. Existing seed fields have zero geminal
  cross curvatures until an accepted Hessian fit supplies them. The older
  diagonal and triatomic protocols remain frozen for historical audit; the
  current KeyMaker fit command launches the geminal route.
  A diagnostic attempt on the `oracle` Glycine II Hessian identifies two
  geminal X–H pairs (one C-centered and one N-centered), with full design
  rank 29/29 and mean mode overlap 0.844, but frequency RMS 36.650 cm-1.
  It is rejected by the 10 cm-1 admission gate; its candidate Kij values
  remain diagnostics and are not installed in a usable ZAFF field.
- The manuscript Glycine II \(r_s\) MSR input parses with 12 isotopologues.
  Its previous 0.0210928 Å maximum aligned atom shift was judged against an
  inapplicable universal 0.003 Å limit. This result needs parameter-specific
  review; it is neither certified nor rejected by that Cartesian diagnostic.
- Earlier KeyMaker runs of Glycine I Cs, Glycine II \(r_0\) Fit B, and Glycine
  II DPCS3 reported maximum aligned atom shifts of 0.018263, 0.016366, and
  0.035534 Å, respectively. Those runs used automatic parameter classes and
  the same inapplicable universal limit. They must not be used as negative
  reliability controls. With the five declared constraints and no extra
  automatic classes, Glycine II DPCS3 has rank 19 and rotational RMS 0.249115
  MHz, matching the manuscript's 0.2491 MHz benchmark; the aligned maximum
  shift is 0.065850 Å. Delivery remains pending review of individual geometric
  parameters and fit diagnostics. The same fit has reduced chi-square 48.708;
  the largest bond change is O-H 0.011791 Å and a C-N-H angle changes by
  6.390919 degrees. These values are diagnostics, not automatic acceptance
  thresholds.
- The accepted diagnostic delivery is preserved under
  `docs/reports/morpheus_glycine_II_dpcs3_20261004/` with the original MSR,
  fitted structure, parameter changes, safety status, HTML, LaTeX, and PDF.
  Its recorded status remains `parameter_review_required`.
- For an MSR with an explicit fit model, KEYMAKER now requests
  `--preserve-explicit-model`. MORPHEUS retains the legacy numerical robust
  profile while suppressing automatic parameter classes, fixed patterns, and
  advisor predicates that would change the declared fit model.
- KEYMAKER now executes the pinned TRINITY harmonic owner transform from one
  frozen Hessian and the actual frozen SMITH SONIC B rows. It checks atom
  order, geometry compatibility, full vibrational rank, matrix symmetry, and
  the Cartesian/internal representation round trip before recording the stage.
  The owner artifact binds the exact Hessian, SMITH, and protocol hashes.
- On the `oracle` host, `/example/compute-workspace/glycine/gly_II.fchk` is a completed
  revDSDPBEP86D4-FC/Gen frequency calculation with a 30-by-30 Cartesian
  Hessian and 24 positive vibrational frequencies (lowest 87.043 cm-1). Its
  atom order matches the Glycine II DPCS3 MSR input and its optimized geometry
  agrees within about 1e-6 Å after alignment. The source SHA-256 is
  `2457873af12cbf5dc8583952bce548b72f88efd4889909640648122e248afe29`.
  The B3LYP FCHK differs by 0.037933 Å aligned RMS; the two `Cs` FCHK files
  contain imaginary frequencies. No separate anharmonic or cubic data were
  found in `/example/compute-workspace/glycine`.
- A distinct pinned `morpheus-msr-cached-refinement.v1` branch consumes the
  isotope corrections already declared in the MSR. Every isotopologue must
  have an explicit `dbvib`/`dvib` row; missing rows are not silently treated
  as zero corrections. It requires the frozen
  TRINITY harmonic result and a co-located Hessian, and records the MORPHEUS
  geometry and reliability result with source, stage, and report hashes. It
  does not claim that the cached corrections are a newly computed anharmonic
  field. The actual Glycine II run completed a single KEYMAKER plan through
  SWITCH → ORACLE → SMITH → LINK → APOC → TRINITY harmonic → MORPHEUS. LINK
  converged in 13 iterations; TRINITY's 24-dimensional transform has rank
  24/24 and round-trip error 1.05e-15 hartree/bohr². MORPHEUS reproduced rank
  19 and 0.249115 MHz rotational RMS. The plan's scientific status is
  `REVIEW_REQUIRED`, consistent with its DPCS3 geometry policy and high
  reduced chi-square. The GFN2 LINK minimum differs from the FCHK/MSR reference
  by up to 0.221926 Å in pairwise distances; the FCHK APOC and TRINITY values
  remain tied to the DPCS3 reference, and the LINK native GFN2 observables
  remain separate. This is a complete technical routing collaudo, not a
  same-geometry scientific certification of every stage.
- The dedicated KEYMAKER water MSR fixture completes the MORPHEUS delivery
  contract with a reliable result under its PCS2-tagged technical input,
  structural-displacement limit 0.003 Å,
  free/constrained comparison, and the complete coauthor delivery files.
  This is a synthetic technical fixture; it does not certify a manuscript
  molecular result or the full canonical single-plan chain.
- A separate computed TRINITY route now freezes a full-rank, nonredundant
  SONIC F2/F3 job together with its same-method E/G QFF diagnostics, analytic
  Hessian identity and method artifact hash. TRINITY recalculates each
  isotopologue's curvilinear DeltaBvib; MORPHEUS receives a new observations
  CSV, so cached `dbvib` rows in the original MSR cannot override those
  values. KeyMaker records the computed field, corrected observations, fit
  and reliability hashes under the existing immutable protocol versions. A
  technical water test exercised the full owner chain using resident GFN2
  energy, gradient and analytic Hessian, including nonzero isotope-specific
  corrections. Its MORPHEUS result is `REVIEW_REQUIRED` because the synthetic
  experimental constants and GFN2 corrections do not define a scientific
  reference fit.
- The Glycine II computed route also completed. ARCHITECT first regenerated
  an accepted primitive GFN2-XTB+Delta(ZAFF) residual under the currently
  pinned protocol hash. Its own analytic composite Hessian and 97 displaced
  analytic Hessians supplied TRINITY's 24-dimensional F2/F3 field. The
  half-step stencil differs by 0.000639 in relative tensor norm before
  Richardson extrapolation. All 10 MSR isotopologues received calculated
  DeltaBvib values. MORPHEUS obtained rank 19/19 and 0.261539 MHz rotational
  RMS, versus 0.249115 MHz with stored MSR corrections. Its status remains
  `REVIEW_REQUIRED`; the largest effective rotational-shift difference is
  42.283 MHz and needs scientific examination. The inputs, field, corrections
  and fit summary are preserved in
  `docs/reports/glycine_II_computed_trinity_20261004/`.

## Outstanding integration gates before simulation tools

1. Validate the calculated Glycine II isotope corrections against an
   independent rovibrational reference, especially the A-axis terms. The
   original FCHK contains only F2, but a same-method composite F3 has now
   been acquired and delivered for this comparison.
2. Validate a complete scientific case through the MORPHEUS reliability gate.
   The Glycine II chain is technically complete and delivered for review, but
   its parameter-specific geometry status is not an automatic certification.

Protocol hashes protect the declared contract and recorded file bytes. A stage
record by itself does not certify the scientific content of an arbitrary file;
owner-specific readers and gates are required before marking that stage complete.
