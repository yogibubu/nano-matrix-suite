# Local torsions and native scalar reconstruction for reaction kinetics

## Scope and qualification

This procedure separates a physical internal rotor before constructing the
conditional small-amplitude modes. It then reconstructs one scalar potential
from stationary quartic fields, the existing reaction path and five off-saddle
Hessians. A kernel fit alone does not qualify molecular rate constants.

The molecular qualification compares the same complete kinetic calculation on
the reconstructed potential and on the original analytical potential, when one
is available. It measures reconstruction error, not error against experiment
or an independent quantum-dynamical rate. The acceptance bound is 30% across
the declared temperature range. No reference rate enters the fit. Numerical
step changes must affect rates by less than 1%. A failed case remains failed;
changing the threshold or excluding its lowest temperature is not permitted.

## Fixed preparation

1. Freeze atom ordering, isotope masses, reaction direction, source files and
   their SHA256 identities. Use the lowest symmetry present in the channel at
   every stationary point and along the path. SMITH selects certified subgroup
   operations from their matrices, including polyhedral parent groups.
2. Identify ordinary acyclic covalent bridge rotors geometrically. Construct
   their relative rigid-top velocities, remove overall translation and rotation,
   and obtain local phase covectors by mass duality. Fix these phases before
   diagonalizing the conditional small-amplitude problem. Do not select an
   internal rotor from a low-frequency normal mode. Ring motions require their
   own specified coordinates and are outside automatic bridge-rotor discovery.
3. Retain the nonlinear coordinate realization and kinetic metric derivatives.
   Use the gradient contribution to the conditional Hessian and the shared
   kinetic scalar correction. Preserve signed eigenvalues: an imaginary
   conditional mode is a failed model, not a value to clip.
4. Bind the stationary cubic and quartic tensors to their actual signed mode
   frame. Complete the measured fixed-rotor section while retaining the full
   Cartesian energy, gradient and Hessian. Unmeasured mixed rotor terms retain
   the resident scalar closure and are identified as such.
5. Freeze the five off-saddle centers and the saddle before fitting. For a new
   finite plan use Architect's `select_five_hessian_centers` on the declared full
   channel geometry: three reactant and two product targets equally spaced in
   bounded inverse-fourth exchange progress. Select the nearest unused existing
   point, resolving a tie by increasing arc; require monotone chemical progress.
   The choice uses no Hessian, anharmonic derivative or reference rate. Preserve
   an already approved acquisition plan when replaying its existing comparison.
   No path geometry or angular observation is added by this selection.

## Scalar response

Use the bounded inverse-fourth breaking/forming-bond variable supplied by
Architect. Transport the six measured transverse kernels to one saddle-scaled
native frame. Every acquired kernel must already be positive.

The established global log-polynomial response and its exterior continuation
are retained as comparators. The bounded local alternative in Architect is
`blend_positive_native_hessians`. It whitens each kernel with the saddle kernel,
interpolates their matrix logarithms with the same scalar weight for all matrix
elements, and transforms back by a matrix exponential. Between two native
positions, with normalized progress t, the weight is

    w(t) = 126 t^5 − 420 t^6 + 540 t^7 − 315 t^8 + 70 t^9.

This weight lies between zero and one; its first four derivatives vanish at
both ends. A common scalar weight retains covariance under a rotation of the
transverse frame. The log kernel is constant outside the observed interval.
This exterior rule alone does not impose molecular asymptotes.

A second non-polynomial alternative is
`rational_positive_native_hessians`: a Floater–Hormann rational interpolant of
the six reference-whitened log kernels, with fixed local degree three. All five
off-saddle observations and the saddle enter this single response. It has no
real interpolation poles and does not reduce to a global polynomial at this
degree; see [Floater and Hormann (2007)](https://doi.org/10.1007/s00211-007-0093-y).
The matrix exponential retains positive curvature. Exterior saturation and
the scalar support enforce the declared channel closure; rational interpolation
alone does not guarantee a more accurate rate.

Compose the response as a transverse correction to the resident scalar field.
Use the existing native bond-support factor and a C4 window to remove the
correction at the outer source endpoints. Preserve stationary fourth-order
fields. At the other acquired centers preserve E, gradient and Hessian; do not
silently impose the resident cubic and quartic derivatives there. Preserve
reaction-path energies and gradients throughout. Check the resulting Cartesian
derivatives independently.

All original kinetic nodes must remain present. Derive their anharmonic fields
by differentiating this same scalar potential; do not independently interpolate
frequencies, zero-point energies or final rate constants. The five Hessians do
not independently determine purely transverse cubic and quartic derivatives:
those derivatives are a prediction of the scalar functional form.

## Statistics and transmission

- Use the full saddle normal form and the resonance-free anharmonic zero-point
  expression. Use regularized HDCPT2 for excited small-amplitude levels.
- Retain the largest *complete* positive saddle occupation shell. Every higher
  occupation enters the established disjoint positive last-gap reservoirs.
  No state is deleted and no reactive slope is sign-repaired.
- Sample the occupation measure with replica-exchange Wang–Landau. Size energy
  windows from the largest excitation using the shared sampler, rather than
  forcing windows that can disconnect a sparse spectrum. Retain adaptation and
  frozen-measurement checkpoints. A fixed sequence of at most three doubled
  work budgets may resume the same model and grid; it never changes the energy
  window or acceptance tolerance. Incomplete sampling blocks qualification.
- Reuse qualified analytic-fit DVR spectra for physical large-amplitude motions.
  A local phase covector is not a global torsional potential coordinate. Include
  each sector's ground energy and symmetry weight exactly once.
- Convolve small-amplitude, DVR and quantum rotational sectors with positive
  spectral weights. Use identical sectors and source saddle statistics on both
  sides of the reconstruction comparison.
- Compare standalone SCT, standalone SCTST, original Wagner and SCTST–SCT with
  the same populations and the same declared switch. A harmonic variational
  estimate is reported separately and is never fitted to reference rates.

## Execution and promotion

Molecular calculations and substantive tests run only on Oracle or Mac Studio,
after verifying the actual host identity. The laptop may inspect results and
orchestrate transfers. Resume completed acquisitions and numerical checkpoints.

Store preparation, stationary checks, kernel observations, source identities,
all retained path fields, sampling diagnostics and complete rate comparisons.
Record failed functional forms as failed controls. Promotion to a general
molecular protocol requires the complete gates above on ethane, ammonia and
methane; passing only the kernel or one reaction is insufficient.

The existing KeyMaker `zaff-positive-transverse-response.v1` remains a kernel-only
operation. It must not be interpreted as approval of a complete scalar or
kinetic reconstruction.

## Periodic torsion–SAM relaxation and separate evidence

Use `matrix_trinity.periodic_sam_relaxation.build_periodic_sam_relaxation`
for the periodic linear-force model and
`matrix_dvr.msr.periodic_rotor_levels_variable_inertia` for its induced
one-dimensional rotor. The adiabatic displacement is
`u*(phi) = -K^-1 g sin(m phi)/m`; its potential correction is
`-g^T K^-1 g sin(m phi)^2/(2 m^2)`. Include the derivative of that
relaxation and its mixed metric term in the inertia. Periodicity is an
input describing the actual angular coordinate, not a value inferred
solely from the nominal internal-rotation symmetry number.

Select complete degenerate SAM groups with omitted energy at most
10 cm-1 and omitted inertia, including the mixed term, at most 1%.
The constant-SAM-stiffness approximation must be identified explicitly.
Where finite-angle Hessians already exist, compare against their complete
quadratic SAM relaxation and the corresponding induced curve inertia.
An independent Fourier validation uses only the finite approved angular
observations; basis convergence evaluates that fitted function.

The two existing OH+CH4 sections (TS and s=-0.15 Angstrom sqrt(amu))
require no SAM under these bounds: the complete 13-SAM relaxation lowers
the periodic potential by at most 0.647 and 1.067 cm-1, with inertia changes
below 0.252% and 0.218%. The largest torsional partition changes are 0.310%
and 0.437% over 200–1000 K. These are same-level angular/statistical
controls, not complete molecular-rate errors or experimental comparisons.
The ethane complete-rate comparison separately gives a 1.1435% maximum
change between selected and all-SAM periodic relaxation.

## One shared qualification entry point

KEYMAKER resolves `kinetics-molecular-qualification.v1` to
`matrix_kinetics.molecular_qualification.run_molecular_qualification`.
It consumes completed calculations; acquisition, fitting, Wang–Landau,
DVR, transmission and convolution retain their existing scientific owners.
Invoke it with:

```
keymaker --kinetics-molecular-qualification REQUEST_JSON
```

The saved request declares the changed component (`sam_selection` or
`scalar_reconstruction`), both full temperature arrays, positive molecular
rates, source-bound identities and independent numerical controls at every
temperature. Shared potential-source, electronic-level, isotope, coordinate,
stationary-field, statistical, rotational and transmission identities must
match. No temperature interpolation or missing-point removal is performed.
The complete same-level rate gates are 2% for SAM selection and the already
specified 30% for scalar reconstruction; numerical changes must remain
below 1%. These rate gates supplement the energy/inertia selection bounds.
A torsional partition comparison alone cannot satisfy a molecular-rate gate.
Experimental or independent-dynamics comparisons are reported separately.

Approval of this validation procedure does not certify every input model.
The result records failed temperatures and never labels a component test as
absolute accuracy or universal transferability. If a global PES is available,
use it directly for the molecular calculation. A sparse scalar model is
promoted only for a declared domain with qualified comparisons; an unqualified
fit cannot replace the original PES silently. For applications without a
global reference, retain the calibrated model family and report the limits
of that qualification, together with the local coordinate, kernel, angular-fit
and numerical checks.

## Qualified scalar reconstruction scope

On the original-PES same-level comparisons over 200–1000 K, the existing
ammonia five-Hessian calculation has a maximum rate difference of 5.79%.
For ethane, the geometry-selected whole-channel centers are -1.00, -0.15,
-0.05, +0.15 and +1.40 Angstrom sqrt(amu), plus the saddle. The resulting
complete fixed-LAM comparison has a mean absolute difference of 4.46%
and a maximum of 22.17%; spatial and energy-step controls change rates
by at most 0.153%. Both pass the declared 30% criterion for their stated
Hamiltonians. The ethane comparison keeps identical fixed torsional spectra
on its two sides; it does not claim a newly calculated reconstruction
comparison with path-dependent torsion–SAM relaxation.

These qualifications are separate from experimental accuracy and from the
1.1435% same-level SAM-selection test. Earlier methane reconstruction data
do not qualify that reconstruction at all declared temperatures. Use the
available original PES for methane rates; do not extend a sparse-model
certificate to an untested channel or domain.
