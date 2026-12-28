# Complementary ONIOM and local harmonic boundary corrections

Reference: V. Barone, L. Crisci, M. Mendolicchio, *Multilevel Fragmentation and
Boundary Corrections for Accurate Vibrational Spectra of Large Molecules*,
[JCTC, DOI 10.1021/acs.jctc.6c00816](https://doi.org/10.1021/acs.jctc.6c00816).
Implementation follows the supplied article, especially Sections 2.4--2.8.

## What was already present

LINK already evaluates capped `low(real)+high(model)-low(model)` energies,
gradients and Hessians with the same affine cap map in both fragment terms.
Its full Cartesian parent fields can therefore be used without reconstructing
independent fragment orientations. `assemble_fragment_oniom_evaluation` already
adds disjoint fragment corrections. The symmetric two-ONIOM block seed is an
optimizer seed, not the derivative of the additive multilevel energy.

## Complementary full-parent fields

`matrix_link.assemble_complementary_oniom` implements

```
E = E_LL + sum_k a_k (E_ONIOM,k - E_LL)
g = g_LL + sum_k a_k (g_ONIOM,k - g_LL)
H = H_LL + sum_k a_k (H_ONIOM,k - H_LL)
```

For two unit-weight partitions this is `ONIOM_A + ONIOM_B - LL`, not the
arithmetic average. Inputs are `CartesianEvaluation` objects for the complete
parent molecule; capped model derivatives must already have been projected by
LINK's existing ONIOM assembly. `ParentOniomField` binds each input to its parent
coordinates, domain declarations and constant coefficient. No automatic
alignment or rotation is performed. Coordinates must be in bohr in the same
atom ordering/frame; derivatives are hartree/bohr and hartree/bohr².

Example with complementary domains:

```python
from matrix_link import ParentOniomField, assemble_complementary_oniom

field = assemble_complementary_oniom(
    low_full, coordinates_bohr,
    [ParentOniomField('A', oniom_A, coordinates_bohr, ('A_local',)),
     ParentOniomField('B', oniom_B, coordinates_bohr, ('B_local',))],
    required_domains=('A_local', 'B_local'),
)
```

Coverage means `sum_k a_k 1(domain in k) = 1` for every declared interaction
domain. It is not an atom partition and not a proof of chemical accuracy. An
unrepresented boundary coupling remains an approximation. Overlapping domains
are rejected if counted twice. Signed inclusion/exclusion weights are supported
when explicitly specified. Coefficients are constant: geometry-dependent weights
would require additional derivative terms and are not implemented.

For excited states, match physical state identity across the parent partitions
before combination. Equal root numbers are insufficient. This function does not
replace APOC and does not change existing single-fragment optimizations.

## Local harmonic repair from an auxiliary system

`HarmonicBoundaryCorrection.from_auxiliary` forms the additive difference
`delta_F = F_aux,HL - F_aux,ONIOM` (Eq. 31). Calibration may include a single
stretch diagonal or a small local coupling block. Both auxiliary matrices must
use exactly the same coordinate definitions, normalization, units, order and
electronic state. A provenance string is mandatory; identify auxiliary system,
methods, state and coordinate convention. No universal fitted constant is supplied.

```python
from matrix_link import HarmonicBoundaryCorrection, apply_harmonic_boundary_correction

repair = HarmonicBoundaryCorrection.from_auxiliary(
    ('r(X,Y)',), auxiliary_high_block, auxiliary_oniom_block,
    provenance='auxiliary molecule; HL/LL; electronic state; coordinate definition',
)
corrected = apply_harmonic_boundary_correction(
    parent_internal_F, parent_labels, B_per_bohr, coordinates_bohr, repair,
)
# Updated internal field: corrected.force_constants
# Updated Cartesian field at this reference:
H_corrected = H_parent + corrected.cartesian_hessian_correction
```

The parent basis must be independent. Stretches are in bohr, angles in radians,
`B=ds/dx_bohr`. Coordinate labels refer to this basis, not to arbitrary redundant
primitive labels. The local repair has zero energy and gradient at the chosen
reference, so its Hessian there is `B.T @ delta_F @ B`; the gradient-times-coordinate-
curvature term vanishes for the correction. Existing nonstationary contributions
to the original parent Hessian must still be retained.

This is a harmonic postprocessing object, explicitly `harmonic_only=True`. It is
not connected as a moving PES/optimizer calculator. Recompute GF modes after the
repair. Cubic/quartic tensors, if reused, must be transformed to the updated
normal-mode basis before repeating VPT2; old modal tensors cannot simply be
combined with new frequencies. No automatic VPT2 recalculation is claimed here.

The paper motivates this option for electronically delicate boundaries. It does
not establish its necessity for uridine's uracil/sugar partition. Apply no
uridine correction without state-specific auxiliary evidence. An auxiliary ground-
state correction is not automatically transferable to an excited state.

## Frequency-level complementary spectra

`matrix_trinity.complementary_oniom_frequencies` implements

```
omega_i = sum_k p_ki omega_ki / sum_k p_ki
nu_i = omega_i + (nu_LL,i - omega_LL,i)       # optional
```

Inputs have shape `(partitions, modes)`. `p` is the model-system character from
one common convention, either percentages everywhere or fractions everywhere.
Every row requires identical, unique mode IDs established by physical mode
assignment. Frequency sorting is not mode matching. Imaginary frequencies,
zero-character modes and unmatched IDs are rejected. The result retains the
normalized weights to make the interpolation inspectable.

```python
from matrix_trinity import complementary_oniom_frequencies

spectrum = complementary_oniom_frequencies(
    matched_harmonics_cm, matched_model_characters, matched_mode_ids,
    low_harmonic_cm=matched_LL_harmonics,
    low_fundamentals_cm=matched_LL_fundamentals,
)
```

This is an approximate combination of scalar harmonic frequencies/fundamentals,
not a Hessian, a normal-mode/Duschinsky map, a resonance calculation or an
intensity model. It must not be used as a replacement for consistent two-surface
AH/VH/DVR force fields in the ongoing vibronic calculation.

## Execution status

These are opt-in local APIs exported by LINK and TRINITY. No backend route,
KeyMaker protocol, optimizer default, molecule-specific parameter or remote job
was changed. No new electronic calculation or numerical validation has been
performed for these additions. Molecular validation remains necessary before
using them for quantitative results.
