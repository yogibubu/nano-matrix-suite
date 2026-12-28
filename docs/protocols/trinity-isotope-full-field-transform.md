# Full isotope field transformation

KeyMaker protocol: `trinity-isotope-full-field-transform.v1`.

```sh
matrix-keymaker --trinity-isotope-field-request request.json
```

The JSON request contains exactly these fields (paths relative to the request):

```json
{
  "field": "cartesian_field.npz",
  "coverage": "complete_tensor",
  "isotopologues": {"parent": {}, "13C": {"1": 13}},
  "output_dir": "isotope_fields"
}
```

The NPZ source contains `symbols` (Unicode atom labels),
`coordinates_angstrom` (N × 3), and complete permutation-symmetric Cartesian
`F2`, `F3`, optionally `F1`, `F4`, and higher derivatives. Each rank-r tensor
has shape (3N)^r and units hartree/bohr^r. All derivatives and the geometry
must use the same Cartesian frame. Normal-mode phases must already be
consistent if the Cartesian field was reconstructed from a normal field.

Each supplied derivative order is transformed on every index into each
isotope's mass-weighted normal coordinates. The output retains every mode,
including imaginary modes, whose frequencies remain signed. Derivative units
are hartree/(sqrt(amu) bohr)^r. Source/request/output hashes, tensor orders,
and coverage are recorded in `isotope_fields.json`.

`explicit_zero_model` is accepted only as an explicit declaration that missing
source terms were modelled as zero upstream. Its output remains labelled as
that model. An incomplete semidiagonal array is rejected; it cannot be
transformed as a complete tensor. No missing source derivatives are inferred.

## Parent normal field input

The same KeyMaker command also accepts an NPZ containing `symbols`,
`coordinates_angstrom`, `masses_amu`, `normal_modes_mw`,
`hessian_cartesian`, and complete normal `F3`, `F4`, ... tensors.
Normal modes have shape nvib × N × 3 and unit mass-weighted norm.
Normal derivatives use hartree/(sqrt(amu) bohr)^r; the Cartesian Hessian
uses hartree/bohr². All phases must match the force field.

The normal source is converted in the full 3N metric. Mixed rotation terms
are reconstructed recursively from rigid-rotation identities and the lower
order field. Setting that complement to zero is incorrect for isotope
transport. Normal derivative orders must be consecutive starting at F3.
A nonlinear stationary geometry is required for this reconstruction.

Gaussian phase alignment is provided by
`matrix_gaussian.normal_field_gauge.align_gaussian_normal_field`.
It uses signed inertia derivative anchors and archived Hessian stencils,
verifies input/standard Cartesian frames, and rejects unresolved phases
that would change any supplied tensor. It never evaluates electronic points.

## Separate observable operation

This protocol has no excluded-mode or DVR option. The complete isotope field
is retained for subsequent calculations. For hybrid DeltaVib, calculate the
isotope-specific VPT2 contributions, remove only the selected diagonal
contribution from the observable sum, and add the requested DVR correction.
Mixed anharmonic couplings remain in the field and in the retained VPT2
contributions. Reusing the parent DVR for every isotope is an explicit
observable policy; it is not a field-transformation rule.

`matrix_trinity.rectilinear_rovibrational.rectilinear_alpha_constants`
calculates every alpha row, using complex analytic continuation at a saddle.
`contract_hybrid_deltavib` then takes explicit `omitted_diagonal_modes`
(zero based) and an explicit additive DVR vector. Stable rows retain all mixed
couplings. Coriolis deperturbation is an explicit observable threshold and
never changes the transformed field.

Regression tests cover preservation of F2/F3/F4 polynomial values for changed
isotope masses and imaginary modes, exact Cartesian reconstruction of an
independent rotation-invariant quartic potential, normal field input through
KeyMaker, source phase recovery, agreement with the existing stable full
metric alpha contraction, and phase invariance of the saddle contraction.
Printed-threshold input models remain labelled explicitly; a numerical
transport qualification does not certify unacquired force constants.
