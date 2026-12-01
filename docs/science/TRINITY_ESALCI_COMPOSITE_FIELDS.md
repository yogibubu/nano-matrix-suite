# Composite ESALC-I fields from an archived rectilinear field

`matrix_trinity.curvilinear_rechart.rechart_rectilinear_field` transforms a
stationary mass-orthonormal rectilinear field to a nonlinear coordinate chart
with the same tangent. It transforms potential derivatives and the kinetic
metric together; replacing only potential coefficients is not this operation.

For a forward coordinate map

    u_i(q) = q_i + B_ijk q_j q_k / 2 + C_ijkl q_j q_k q_l / 6,

its inverse has second derivative A = -B and third derivative

    D_ijkl = -C_ijkl + B_iaj B_akl + B_iak B_ajl + B_ial B_ajk.

The chain rule gives the transformed cubic potential F3 + sym(F2 A), and the
quartic potential F4 + sym(F3 A) + sym(F2 D) + sym(F2 A A), with respectively
six, four, and three distinct contractions at fourth order. The contravariant
metric is transformed by du/dq, including the substitution q=q(u). The scalar
correction associated with the wavefunction density is retained: for
l = grad log(det(dq/du)), its origin value is div(G l)/4 + l.G.l/8 in kinetic
units. The existing source pseudopotential and Coriolis metric are retained.
Multiplicative property derivatives are transformed with the same inverse
jets via `rechart_property_derivatives`; leading property axes are arbitrary.

The API requires G(0)=I and G'(0)=0 in the source, finite compatible jets and a
stationary potential. It does not claim to rechart an arbitrary nonstationary
or already-curvilinear input. ESALC-I construction belongs to SMITH, not to
this algebraic pullback.

## Existing data and the mixed electronic-structure model

`benchmarks/gvpt2_rates/build_esalci_composite.py` obtains the canonical SMITH
valence ESALC-I chart from the ORACLE-enriched structure. It differentiates
SMITH's analytic B prime along the archived rectilinear normal directions;
Richardson extrapolation supplies the third coordinate jet. No new QM calls
are made. A rigid alignment accounts for the orientation chosen by ORACLE.

The chart is normalized to identity tangent in the source mode frame. Jets
are checked for equivariance under the supplied finite molecular group before
roundoff projection. The transformation is not tied to D2h, a mode label, or a
molecule. Checkpointed coordinate jets avoid reacquisition on repeated calls.

The low-level B3LYP field is recharted first. The full high-level quadratic
field then replaces F2 in that same tangent; F3, F4, G and properties are the
low-level quantities in ESALC-I. This is an explicit composite approximation:
replacing a Hessian and making a nonlinear coordinate change do not commute.
The order is recorded in provenance.

The source quartic coverage stays semidiagonal. The rechart adds known
geometric terms, without inventing missing electronic quartic information.
Four-distinct quartic constants are not required for ordinary diagonal VPT2
energies. A finite off-diagonal polyad using the supplied polynomial is a
separate approximation, explicitly marked as reduced quartic coverage.

Potential cubic norms may decrease while kinetic cubic terms increase.
Always compare their combined effect on energies and transitions; a smaller
potential norm alone is not a demonstration of improved spectroscopy.
