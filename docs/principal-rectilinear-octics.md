# Principal rectilinear octic constants

`matrix_rovib.rectilinear_octic_constants` computes the nine ordinary
asymmetric-top eighth-order centrifugal constants from the acquired molecular
field, at the principal Watson H08 order. It evaluates the direct primitive
sums and explicit rational angular maps shared with development `rotlib.F`.
There is no oscillator basis, effective-metric bank, resolvent calculation or
runtime angular linear solve in this production path.

The equations, source correspondence and all nine final rows for each reduction
are in [the equation note](science/principal_rectilinear_octics/principal_rectilinear_octics.pdf).
The complete arithmetic maps for the lower contacts and final reduction are
also provided as [expressions](science/principal_rectilinear_octics/octic_maps.json).
They are the expressions compiled into `RtO8Map`, rather than a prescription to
invert an input-dependent matrix during production.

## Inputs and LOCK use

```python
from matrix_rovib import (
    quartic_beta_primitives_from_normal_field, rectilinear_octic_constants,
)
p = quartic_beta_primitives_from_normal_field(
    xyz_angstrom, masses_amu, modes_mw, frequencies_cm, f3_cm, f4_cm,
)
octics = rectilinear_octic_constants(p, reduction="S", convention="native")
excited_or_ground_parameters = octics.apply_to_lock(existing_parameters)
# Existing LOCK Hamiltonian/spectrum consumes the returned parameters.
```

Inputs are raw dimensionless-normal-coordinate derivatives in cm^-1, with
q=(a+a†)/sqrt(2). Frequencies, mode phases/order and forces must describe the
same acquired normal field. Full or colex-packed symmetric forces are accepted.
The physical effective-inertia derivatives `m1`, `m2` and the kinetic constant
are required. The third inverse-inertia derivative is evaluated on demand;
no full rank-three mode/inertia bank is stored. Supplied four-distinct quartic
forces contribute with their full multiplicity and are never overwritten.

`octic_MHz` contains the nine signed energy multipliers. `apply_to_lock` updates
only that tuple; existing rotational, quartic, sextic and spin parameters are
preserved. `leading_parameters()` instead constructs the rotor with mutually
matched leading quartic, sextic and octic coefficients. Its quartics are signed
Hamiltonian multipliers, following LOCK's existing input convention.

For A/Ir, the native and Gaussian bases agree. For S, `convention="gaussian"`
uses the actual Fortran `RtRHam` operators; `convention="native"` retains the
Python owner's existing lower sextic convention when calculating the lower
contacts. Coefficients from the two conventions must not be copied silently.
The Python S octic operators now use all four required ladder channels:
Delta K=2,4,6,8. The previous repeated Delta K=4 forms did not span the nine
independent octic combinations. The lower sextic implementation is unchanged.

The leading octics are independent of vibrational occupation at this order.
Repeated harmonic frequencies are accepted. Axially invariant symmetric sources
have an exact five-coefficient invariant projection. Nonaxial symmetric-top
terms are retained as complete Weyl angular polynomials through degree eight,
including the Delta K=6 splitting of trigonal rotors. The same operator reaches
ground, coupled vibrational and hyperfine Hamiltonians; the existing ground
rotational and quartic corrections are preserved. Linear calculations use
`RtL8` and the physical operator X=J(J+1)-ell^2, including degenerate bends.

For symmetric tops the result is `SymmetricOcticResult`: `hamiltonian(J)`
and `leading_parameters()` retain the full nonaxial operator. The exposed
`octic_MHz` tuple is only the axial projection. `attach_to_coupled` adds
the complete H6/H8 operator to existing B0 and H24 blocks. Linear callers use
`linear_octic_constants`, returning `LinearOcticResult`, with explicit `ell`
in `hamiltonian(J, ell)` and `coupled_correction(J, ells)`.

## Gaussian integration and retained control

With the existing `IOp(7/294=1)` gate, the L717 entry calls `RtO8G` and `RtO8Pr`
for asymmetric and symmetric tops; linear systems use `RtOLin`. Output uses `SecHead` and `OutMtX`.
The Gaussian caller retains its mode-order mapping, ground-state rotational
corrections, degenerate-state and linear branches.

`RtOcti` is unchanged. `IOp(7/288=1)` explicitly requests the old general
contraction as a control; a control-only request leaves all production rotor
parameters intact. Its Taylor/formal-angular cutoffs are kept distinct from
the principal Watson grade when interpreting comparisons. The existing
quartic-response and ladder-control APIs are also unchanged.

New native Gaussian decks are compiled with O2, without fast-math, and with
bounds checking. Standalone packages include both Fortran source bundles and
use the existing content-keyed native loader; no compiler runs on import.

## Verification

Remote checks used Apple M3 Ultra hardware and macOS. They include independent
classical canonical construction, numerical angular reduction as a test-only
control, the preserved `RtOcti`, H2CO complete CCSDT(Q)/CBS, SO2 and
trifluoroethylene fields, the Aliev linear limit, four-distinct quartic terms,
and direct LOCK ladder-channel identities. Gaussian checkpoint replays terminate
normally for water, prolate CH3F, oblate NF3 and linear HCN, with ground and
coupled excited-state spectra for the latter three systems. The source checkpoints are unchanged.

The installed wheel passes 36 tests, including the previous beta and general
centrifugal-response regressions. The retained-control Gaussian replay preserves
the nine production octics. These are implementation checks, not new electronic
calculations or experimental fits. Detailed results are in the accompanying
`validation.json` and `symmetric_linear_validation.json`.

The many-mode Aliev Eq. (12) for the linear octic L agrees term by term
with the independent stationary-inertia derivation and with the HCN field.
The harmonic diatomic limit is L=-832 B^7/omega^6. The English printing
omission identified in Eq. (3) concerns the beta bending expression
(the missing C_n C_nprime factor), not Eq. (12). The Russian original
was not inspected, so no translation provenance is asserted.
