# Small SMITH working-coordinate function library

The opt-in matrix_smith.working_functions module contains four parameter-free
families. It does not alter the standard SONIC selection or optimizer defaults.
Morse/exponential functions are excluded from this library; existing legacy
coordinate-function APIs remain unchanged.

| Constructor | Coordinate | Native units |
|---|---|---|
| inverse_stretch(i, j) | 1/r(i,j) | inverse angstrom |
| cosine_bend(i, j, k) | cos(theta) | dimensionless |
| half_angle_flap(i, j, k, l, reference_radian=theta0) | 2*sin(delta/2) | dimensionless |
| proton_transfer_coordinate(D, H, A) | r(D,H)-r(H,A) | angstrom |

cosine_bend optionally accepts reference_radian to subtract cos(theta0).
This is not cos(theta-theta0), whose derivative vanishes at the reference.
References come from fixed geometries; there is no fitted alpha or adjustable
harmonic in the curated library.

For the flap, delta=atan2(sin(theta-theta0),cos(theta-theta0)). Centering the
periodic difference before halving is essential when the underlying dihedral
crosses -180/+180 degrees. Native evaluation and Gaussian export use the same
reference-centered formula. A branch still exists opposite the reference.

proton_transfer_coordinates(D,H,A) returns the difference and sum. Use these
two rows instead of the two source stretches when both degrees of freedom are
needed; adding them to the original stretches creates redundancy. The caller
identifies the transferring proton; no perception heuristic is added here.

## Evaluation and derivatives

Each function stores canonical primitive signatures in its sources field.
Its evaluate(values, b_rows, b_primes=None) method consumes maps indexed by
these signatures. Primitive B rows are SparseBRow objects; optional primitive
B-prime matrices are finite Cartesian arrays.

For q=f(p), the library applies B_q=J_f B_p and
B'_q=sum_i (df/dp_i) B'_i + B_p.T H_f B_p.
The result exposes value, b_row and b_prime. Missing second derivatives are
represented by None, never silently by zeros.

evaluate_working_functions evaluates a selected set and checks independence
by default using normalized B rows. The complete SONIC basis still needs its
own rank, conditioning and symmetry checks.

Nonpositive distances, nearly linear cosine bends and exhausted half-angle
branches fail explicitly. At very large separation, 1/r may remain full rank
but become poorly conditioned. References remain fixed within a local
optimization segment; changing them requires consistent Hessian transformation
or rebuilding.

## Gaussian ReadAllGIC

gaussian_expression() returns a scalar expression. Generic Gaussian GIC
expressions evaluate distances in bohr and angles in radians. The exporter
includes the bohr-to-angstrom conversion, so inverse distances and
proton-transfer values agree with the native library.

replace_working_gic_lines(original_lines, replacements) takes a mapping from
selected final GIC labels to function objects. It replaces those expressions
without adding helper coordinates and preserves active/frozen options. Labels
used as dependencies by other GICs are rejected.

Example Python usage:

    from matrix_smith.working_functions import inverse_stretch, replace_working_gic_lines
    functions = {"Stretch01": inverse_stretch(1, 2)}
    new_lines = replace_working_gic_lines(original_lines, functions)

Do not apply a nonlinear function to an entire angle SALC as a substitute for
transforming its primitive angles. Construct the cosine primitive pool before
local rank selection and final molecular symmetry adaptation.

Gaussian evaluates the exported expressions and the derivatives required by
its optimizer; this interface does not establish whether an optimization
includes the explicit B-prime curvature correction. Native branch guards are
not enforced by the export; inspect the optimization trajectory separately.

LINK already consumes inverse-distance coordinate blocks through its native
SMITH interface (matrix_link.typed_onic). The ability to use functions of
primitives therefore predates this library. The present module collects the
four requested families with their value/B/B-prime evaluators and Gaussian
exporters; it does not automatically register every family in LINK or change
its coordinate selection, Hessian treatment, or optimization policy.

## Verification

Run from the repository root:

    PYTHONPATH=packages/matrix-smith/src python3 -m pytest -q tests/test_smith_working_functions.py tests/test_smith_half_angle.py tests/test_matrix_smith_coordinate_runtime.py

Tests cover chain-rule first and second derivatives, native/Gaussian unit
parity, support, rank, domain guards, periodic branch crossing, proton-transfer
sign and companion sum, and compatibility with the existing function layer.
They do not demonstrate faster QM convergence.
