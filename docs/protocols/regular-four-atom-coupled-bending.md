# Regular four-atom coupled bending

This is a geometry and conditional spectral component of the existing
`dvr-sparse-analytic-fit.v1` workflow. It authorizes no source acquisition and
does not change the immutable acquisition rule.

## Inputs and construction

1. Supply an already qualified analytic scalar potential, its source identity,
   a frozen four-atom SMITH contract, reference masses and the physical IRC
   normal. Reserve source validation data before fitting.
2. Construct `FourAtomBendingChart.from_smith_definition(definition)`. Two
   protected reaction distances identify the chain; an ordinary distance to
   the fourth atom identifies its reference plane. Ambiguous graphs are errors.
   An explicit a priori atom order is also supported. The chart is a physical
   integration map, not a modification of the SMITH reference selection.
3. Use three distances, one regular plane angle and two stereographic terminal
   bending components. With a local axis z pointing away from the axis origin,
   the terminal unit direction is

   n = (2u, 2v, 1 − u² − v²)/(1 + u² + v²).

   The straight reactive chain is u = v = 0 and has no angular-phase singularity.
   The reference-plane atom must remain off the axis; the full molecule must
   be nonlinear. The antipodal stereographic pole is outside a finite chart.
4. Pull back the physical IRC normal into the chart. Impose its transverse
   plane with the declared affine map. A changed finite curved section is a
   model choice and must not be presented as a gauge change of the older section.

## Quantization and controls

- Use `matrix_dvr.full_metric.cartesian_internal_rotation_metric` for the
  complete retained-coordinate/rotation mass metric, including its volume
  derivative. Keep both mixed bending kinetic terms.
- Use the existing `matrix_dvr.curvilinear_sine.CurvilinearSineDVR` for J = 0.
  The flat-measure connection is part of this operator; do not add a second
  volume factor to its wavefunctions.
- Use `dvr-eckart-coordinate-jet.v1` for differentiated local alignment and an
  independent value-only alignment for finite-geometry checks. Test coordinate
  jets, kinetic/volume covariance and nonstationary force-contracted Hessian
  pullbacks at the reference and at the straight-chain geometry.
- Generate every dense potential value from the qualified analytic model.
  Neither domain enlargement nor basis/quadrature convergence can call the
  source PES or electronic backend.
- Check basis, domain and quadrature independently. Check both populated
  excitation energies and free energies over the intended temperatures. Retain
  enough states to bound the omitted sum in the finite numerical basis. State
  explicitly that this bound does not certify the infinite Hilbert space.
- Numerical convergence is separate from independent source-potential accuracy.
  Failures do not authorize extra source points or frequency-sign repairs.

## Scope and assembly

This owner currently covers a nonlinear four-atom terminal bending block. A
conditional two-coordinate calculation freezes the remaining three transverse
coordinates. Its energy is neither the molecular ZPE nor a complete rate.
Incorporating the remaining SAMs and reactive-action couplings requires a
reference-consistent common Hamiltonian, including all coordinate/metric jets
needed by the chosen anharmonic treatment. Only then may the shared statistical
convolution and SCTST–SCT owners assemble the molecular rate.

The executable NN1 qualification is
`benchmarks/h2_oh_nn1/qualify_coupled_bend.py`, with separate coordinate and
convergence audits. It runs only on the verified Mac Studio and instantiates no
source potential evaluator.
