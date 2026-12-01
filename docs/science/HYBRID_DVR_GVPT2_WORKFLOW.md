# Hybrid DVR/GVPT2 spectroscopy

## Scope

This contract separates a large-amplitude vibrational subspace from the
ordinary transverse modes.  The large-amplitude block is solved
variationally by DVR/VCI; the complementary block receives a reduced
VPT2/GVPT2 treatment.  It is provider-independent and is not tied to H2CO, one
particular coordinate, or a fixed number of active modes.

The canonical Keymaker recipe is `hybrid_anharmonic_spectroscopy`:

```text
structure → ORACLE → SMITH → stationary Hessian
                               ↓
                     relaxed SONIC path
                       ↓             ↓
              path-mode block     DVR/VCI
                       ↓             ↓
                 reduced GVPT2 ── spectrum assembly
```

The expensive stationary/path and reduced-QFF stages have independent
confirmation gates.  A run may resume from immutable stationary and path
artifacts without repeating them.

## Path-block selection

Each pair of flanking geometries defines an aligned central tangent.  MATRIX
uses a mass-weighted Kabsch alignment to remove translation and rotation, then
forms the row space of all supplied tangents.  Singular values determine its
rank.  Linearly dependent tangents are rejected rather than silently reducing
the requested dimension.

MATRIX first verifies mass-metric orthonormality of the supplied normal modes.
For an orthonormal basis, the subset maximizing the sum of squared principal
overlaps is exactly the set of modes with the largest tangent-projection
scores.  The selection is consequently global, deterministic and linear in
the number of modes rather than combinatorial.  Principal angles make the
acceptance test invariant to rotations inside a coupled or nearly degenerate
block.

Default acceptance gates are:

- minimum principal overlap: 0.90;
- minimum projection-score gap between accepted and rejected modes: 0.10;
- maximum retained path projection in any transverse mode: 0.20;
- minimum relative tangent singular value: (10^{-6}).

The report records every mode projection, every principal overlap, the gap,
the tangent rank and both one-based mode lists.  Failure of any gate stops the
workflow.  Thresholds may be changed explicitly but are never relaxed by The
ONE as a recovery strategy.

## Provider boundary

`matrix_vpt2_vci.hybrid` owns alignment, subspace selection and spectrum
assembly.  A provider adapter owns only its input and output conventions.  The
Gaussian adapter currently:

- writes a checkpoint-based `Freq=(Anharmonic,SelectAnharmonicModes)` input;
- activates exactly the accepted transverse modes;
- refuses routes containing adapter-owned `Freq`, `Geom`, `Guess` or
  `SelectAnharmonicModes` keywords;
- maps Gaussian's printed mode order to the internal ascending order;
- validates every printed harmonic frequency against the stationary FCHK;
- verifies that path modes are inactive and all transverse modes are active.

Other electronic-structure providers may supply the same normalized harmonic,
mode and reduced-force-field contracts without changing the selection or
assembly algorithm.

## Variational boundary and assembly

The normalized DVR/VCI level table contains `state` and one of
`energy_above_ground_cm-1`, `energy_cm-1` or `energy_cm`.  The default spectral
transition is 0→1; additional transitions are explicit
`LOWER:UPPER[:LABEL]` requests.  Positive upper-minus-lower spacings are
required.

Assembly accepts perturbative fundamentals for every and only transverse
mode.  A missing transverse fundamental or a perturbative value for an
excluded path mode is a scientific error.  The output JSON schema is
`matrix.trinity.hybrid-vibrations.v1`; a complete calculation also writes one
flat CSV containing both perturbative and variational bands.

## Commands

Partition and optionally prepare a Gaussian calculation:

```bash
matrix hybrid-vibrations --fchk minimum.fchk \
  --path-pair lower.xyzin upper.xyzin \
  --gaussian-input transverse.gjf --checkpoint minimum.chk \
  --route 'TDA=(NStates=3,Root=2) B3LYP/6-31+G(d)' \
  --report partition.json
```

Assemble after the provider and variational calculations finish:

```bash
matrix hybrid-vibrations --fchk minimum.fchk \
  --path-pair lower.xyzin upper.xyzin \
  --anharmonic-log transverse.log --dvr-levels levels.csv \
  --report hybrid.json --csv hybrid.csv
```

Keymaker exposes the same inputs in its graphical project view and through
`matrix-keymaker --hybrid-*`.  Its state is stored atomically in
`state/hybrid-anharmonic.json` and the scientific job runner preserves a log,
manifest and provenance event for each attempt.

## Regression case

The H2CO S1 example in the excited-state manuscript is a regression case, not
an alternate implementation.  The general command selects internal mode 1
with principal overlap 0.999843785, leaves a maximum transverse path
projection of 0.000156078, reads five selective-GVPT2 fundamentals, and
combines them with the 186.047997 cm-1 DVR fundamental.  The example wrapper
contains no private alignment or selection formula.
