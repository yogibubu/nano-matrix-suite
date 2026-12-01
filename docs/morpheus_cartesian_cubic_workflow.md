# MORPHEUS microwave workflow with paired Cartesian and SONIC representations

The workflow deliberately separates three structures that must not be
silently identified with one another.

1. **L0 rovibrational geometry.** Gaussian `Freq=Anharm` is normally run at an
   affordable level such as B3LYP/6-31+G(d) with D3BJ (or a validated D4
   alternative). It supplies the complete cubic field in parent normal modes
   and the quartic subset required for the parent's VPT2 frequencies.
2. **R0 diagnostic structure.** As soon as the experimental ground-state
   rotational constants are confirmed, MORPHEUS can fit them with zero
   vibrational correction. This preliminary fit runs concurrently with the
   expensive cubic calculation and exposes missing isotopic information,
   rank deficiency, ill conditioning and weakly determined parameters. R0 is
   not reported as the final equilibrium structure.
3. **Structural reference.** Predicates and structural priors are built from a
   separate PL1, PL2 or L2 geometry. If the supplied structure is labelled L1,
   Keymaker invokes ORACLE's validated L1-to-PL1 refinement before SONIC are
   constructed. The L0 frequency geometry is never substituted for this
   reference implicitly.

The parent result is never collapsed to a single representation. One immutable
record retains two complementary channels:

- the **Cartesian/3N channel** stores Cartesian force and property derivatives.
  It supplies IR/Raman and related intensities, provides an independent audit
  path, and supports backends whose anharmonic result is available only in
  Cartesian normal modes;
- the **curvilinear SONIC channel** stores the nonredundant potential field,
  the Wilson kinetic metric and its required derivatives. GF gives normal modes
  based on these curvilinear coordinates; this is the preferred channel for
  VPT2 and isotope-specific vibrational corrections because the anharmonic
  couplings are generally more compact.

Both channels share the same equilibrium geometry, electronic field and
provenance. Selecting the SONIC route for VPT2 never discards the Cartesian
property derivatives required for intensities.

## Cartesian/3N channel

For isotopologue `s`, MATRIX forms

```text
F2_MW(s) = M(s)^(-1/2) F2_cart M(s)^(-1/2)
```

and rebuilds the translation/rotation projector, normal modes, principal axes,
inertia derivatives and Coriolis constants with the exact isotope masses.

The parent normal-coordinate F3 is first returned to Cartesian space with the
linear 3N transformation of Mackie et al. (J. Chem. Phys. 142, 244107, 2015).
The translational and rotational eigenvectors are explicitly restored with zero
potential derivatives. The Cartesian F3 is then contracted into each
isotopologue's independently constructed Eckart/normal-coordinate basis. This
is not a naive linear map between two truncated vibrational spaces.

The partial quartic field from `Freq=Anharm` is retained for parent VPT2 only.
It is not transferred to isotopologues because the missing general four-index
terms make such a transformation incomplete. MORPHEUS needs the full cubic but
not a full quartic field for isotope-specific DeltaBvib.

## Curvilinear SONIC channel

The internal route uses exactly `3N-6` nonredundant SONIC coordinates;
redundant primitive internals and pseudoinverse gauges are not admitted. The
equilibrium Wilson `G F` problem defines the isotope-specific curvilinear
normal modes. The potential derivatives and the first and diagonal-second
derivatives of the rovibrational kinetic metric are transformed with the
corresponding Duschinsky matrix. Both sectors are required: transforming the
potential alone is insufficient for curvilinear VPT2 or DeltaBvib.

The equilibrium `B` matrix maps Cartesian displacements to SONIC changes.
`B-prime` supplies the curvature needed when transforming an off-equilibrium
Hessian and when constructing the metric derivatives. A rank-deficient SONIC
Jacobian is a hard error; the workflow does not hide it with a pseudoinverse.

This calculation is implemented in TRINITY, not inside MORPHEUS. Starting from one
mass-independent `NonredundantInternalCubicField`,
`curvilinear_deltabvib_from_definitions` applies the requested chemical isotope
substitutions, solves a new Wilson GF problem, constructs orthonormal
mass-weighted Cartesian modes, rebuilds the principal-axis inertia derivatives
and Coriolis matrices, transforms F3 with the exact `B`/`B-prime` curvature
term, and returns the mode-resolved metric, Coriolis and potential alpha
constants. The complete audit artifact can be serialized as
`matrix.trinity.curvilinear-deltabvib.v1`; the operational handoff writes the
contracted values and provenance into `DELTAVIB_MHZ` in the XYZin
`#ISOTOPOLOGUES` records.

MORPHEUS resolves this prerequisite lazily. `resolve_xyzin_deltabvib` first
checks every requested XYZin isotopologue. If all `DELTAVIB_MHZ` triplets are
present, including explicit zero triplets, it proceeds without invoking
TRINITY. If one or more are absent, MORPHEUS constructs definitions only for
the missing labels, calls the attached TRINITY `CurvilinearDeltaBVibJob`, lets
TRINITY update the same XYZin, rereads the records and then continues. A
missing value without an available TRINITY job is a hard prerequisite error,
never an implicit zero correction.

The attached object may instead be a `TrinityDeltaBVibService` with several
providers. TRINITY records two independent method dimensions: derivative
source (gradient or Hessian) and normal-mode basis (Cartesian or SONIC GF).
The request also carries its downstream purpose. Semiexperimental structure
prefers a SONIC provider, whereas independent representation validation
prefers a Cartesian provider; availability of the required field or stencil
then determines which configured kernel can run. This policy lives in TRINITY,
so MORPHEUS never selects a differentiation formula or normal-coordinate
representation itself.

Cartesian and curvilinear DeltaBvib values are retained together as a
representation check for rigid molecules. For intensities the Cartesian
property-surface result remains authoritative until an equivalently complete
curvilinear property transformation is available.

The normative equations for this route are Mendolicchio and Barone, JCTC 2024,
DOI `10.1021/acs.jctc.4c00857`: Eqs. 46-50 define the vibration-rotation
interaction constants and DeltaBvib, while Eqs. 74-76 define the isotope
Duschinsky transformation of potential and kinetic derivatives. The
thermochemical continuation is Mendolicchio and Barone, JCP 2025, DOI
`10.1063/5.0252006`: its curvilinear ZPVE, partition-function and thermodynamic
expressions are the TRINITY reference for the thermochemistry branch. The
spectroscopic GVPT2 polyad branch follows the subsequent curvilinear
Fermi/Darling-Dennison derivation archived with the TRINITY manuscript.

The Cartesian cubic tensor is retained as its unique `(i,j,k), i>=j>=k`
elements. Zero/symmetry-forbidden terms are removed with a recorded tolerance.
At runtime MATRIX chooses among a SciPy COO sparse contraction, NumPy/BLAS dense
contraction, and a float64-capable GPU contraction according to tensor density,
problem size and the machine capability profile. CPU is the deterministic
reference; Apple MPS is not selected for this float64 operation merely because
a GPU is present.

The contraction itself is staged. First, one Cartesian index is contracted
while the unique symmetric tensor is still sparse. MATRIX measures the density
of this intermediate rather than assuming that an orthogonal transformation
will preserve sparsity. The remaining diagonal contraction uses sparse-aware
blocks when advantageous and BLAS/GPU after densification. The default path is
exact: no intermediate threshold is allowed to change DeltaBvib silently.

Typical commands are:

```bash
# Immediate diagnostic fit while Freq=Anharm is running
matrix semiexp --geometry reference.xyzin --observations microwave.toml \
  --outdir run/r0 --r0-preflight

# Reuse the completed parent field for all listed isotopologues
morpheus anharm-deltavib l0_freq_anharm.log --fchk l0_freq_anharm.fchk \
  --observations microwave.toml --output run/isotopologues_corrected.csv

# Final fit uses the corrected observations and the independent reference
matrix semiexp --geometry reference.pl1.xyzin \
  --observations run/isotopologues_corrected.csv --outdir run/final
```

## XYZin cache and MORPHEUS--TRINITY handoff

The programmatic final-fit path follows a strict cache-or-calculate rule. MORPHEUS first
inspects every `#ISOTOPOLOGUES` record in XYZin. If all records contain `DELTAVIB_MHZ`,
the ordinary fit starts without invoking TRINITY. If one or more records are incomplete,
`resolve_xyzin_deltabvib` requests only those isotopologues from a
`TrinityDeltaBVibService`, writes the returned values and provenance back to XYZin, and
then starts the same ordinary fit through `fit_semiexperimental_with_trinity`. A missing
correction without a supplied TRINITY service is a hard error; zero is never inserted as
an implicit substitute.

The TRINITY job records two independent choices: gradient- or Hessian-based cubic-field
acquisition, and Cartesian- or SONIC-normal-mode construction of the parent field. The
isotopologue masses, Eckart frame, modes, Coriolis constants and inertia derivatives are
recomputed for each requested record. This separation lets the downstream task choose the
appropriate representation without moving vibrational-field construction into MORPHEUS.

Keymaker represents these operations as a dependency graph: the R0 and
`Freq=Anharm` branches start independently; the final fit waits for the
isotopologue corrections and the structural-reference branch. Experimental
records must retain DOI/citation, table or page, units, uncertainties and an
explicit user confirmation before either fit is authorized.

The final MORPHEUS report follows the structural information in the order in
which a spectroscopist uses it: input geometry, diagnostic `r0`, substitution
coordinates `rs` from the Kraitchman equations, and final semiexperimental
`reSE`. A single PIC table compares input, `r0` and `reSE`; both fitted columns
carry their propagated one-standard-deviation errors. The `rs` values remain a
separate principal-axis table, because absolute Kraitchman coordinates are not
a global molecular geometry and must not be presented as though they were PIC
fit parameters.

For a standalone Cartesian/curvilinear comparison, an explicitly exported
TRINITY audit artifact can still be supplied to the executable merge:

```bash
morpheus anharm-deltavib l0_freq_anharm.log --fchk l0_freq_anharm.fchk \
  --curvilinear-json run/curvilinear_deltavib.json \
  --comparison-tolerance-mhz 5 --report run/deltavib_dual.json \
  --observations microwave.toml --output run/isotopologues_corrected.csv
```

The corrected observations always contain the curvilinear SONIC result. The
Cartesian value is neither discarded nor averaged into it: it is serialized
as an independent representation check and remains the authoritative channel
for intensity/property derivatives.

As an independent fallback, TRINITY defines the normal-mode steps and obtains
Phi(j,k,k) from central second differences of analytic Cartesian gradients.
LINK realizes the +/- geometries and dispatches the independent backend jobs
with its normal batch/restart machinery. This needs at most `2(3N-6)+1`
gradient jobs rather than `2(3N-6)` Hessian jobs. The resulting semidiagonal
cubic sector is shared by improved VPT2 and DeltaBvib; MORPHEUS does not own or
duplicate its acquisition.

For asymmetric tops MORPHEUS orders A >= B >= C, computes Ray's kappa and uses
representation Ir on the quasi-prolate side (kappa <= 0) and IIIr on the
quasi-oblate side (kappa > 0), unless the user explicitly fixes a representation.
Gaussian's input orientation and internal spectroscopic representation are
never inherited silently.
