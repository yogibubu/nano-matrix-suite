# Modal-Hessian displacement parity protocol

Protocol identifier: `matrix.link.modal_parity.v1`

LINK determines the finite-difference stencil for every stored normal mode
before generating any quantum-mechanical input.  The decision is made from the
Cartesian action of the complete retained molecular point group, including the
permutation of indistinguishable atoms.  It never depends on mode number,
frequency ordering, an externally supplied irrep list, molecule name, or
quantum-mechanical backend.

For each mass-weighted mode `Q`, LINK applies every retained symmetry operation
to its Cartesian displacement vector:

- if an operation maps `+Q` onto `-Q`, the two displaced geometries are
  symmetry-equivalent and LINK generates the center and `+Q` only;
- otherwise LINK generates the center, `+Q`, and `-Q`.

The complete decision, matching operation, atom permutation, and normalized
parity residual are frozen in `modal-hessian-plan.json` before evaluation.
Numerically ambiguous parity assignments stop the workflow before submission.
There is no backend or Keymaker option that can override this classification.

For energy differences, an equivalent one-point mode uses
`2 [E(+Q)-E(0)]/h^2`; a distinct pair uses the central second difference.  For
Cartesian-gradient differences, LINK reconstructs the missing `-Q` gradient
with the same stored symmetry operation and then applies the central gradient
difference.  The default normal-mode force field is diagonal (concordant
modes); mixed curvatures are an explicit diagnostic and do not alter parity.

Keymaker invokes the same `link hessian-run` path and therefore consumes
this LINK plan without reimplementing or modifying the rule.
