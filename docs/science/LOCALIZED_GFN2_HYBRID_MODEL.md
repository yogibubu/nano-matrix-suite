# Localized GFN2 hybrid: model definition and validation contract

## Scope

This document defines an experimental localized correction to GFN2. The
current stage uses complete GFN2 for the molecular baseline and for all
noncovalent interactions. Localized intramolecular perturbative terms are
considered for improving geometries and harmonic force constants. Their
reference targets come from LCB26. Interfragment NDO, CT, and geminal
approximations remain experimental options for a later model stage.

The model has two distinct objects:

1. **Fitted candidate model:** complete GFN2 plus fixed localized
   intramolecular correction rules and the H/C/N/O parameter set in
   `docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json`. For a
   noncovalent complex the corrections are evaluated separately on intact
   monomers at the complex geometry.
2. **Exact GFN2 endpoint:** the complete GFN2 operator and energy are restored,
   all omitted interfragment terms are included, and empirical correction
   terms are switched off. The endpoint is not obtained by enlarging the
   finite model's fragments during a calculation.

The small-molecule endpoint check is recorded in
`docs/reports/hybrid_gfn2_endpoint_20261003.json`. It certifies the atom-local
basis representation on water and ethane; it does not certify the finite model.

## Target model energy

For a molecule \(M\), the proposed calibrated form is

\[
 E_{\mathrm{model}}(M) = E_{\mathrm{GFN2}}^{\mathrm{complete}}(M)
 + \Delta E_{\mathrm{gem}}^{\mathrm{intra}}(M).
\]

For a noncovalent complex \(C\) of intact monomers \(M_f\), the complete GFN2
calculation is performed on \(C\); each intramolecular correction is evaluated
on an isolated \(M_f\) at its geometry in \(C\). Thus

\[
 E_{\mathrm{model}}(C) = E_{\mathrm{GFN2}}^{\mathrm{complete}}(C)
 + \sum_f \Delta E_{\mathrm{gem}}^{\mathrm{intra}}(M_f),
\]

and the interaction energy relative to isolated monomers at the same
geometries is exactly the complete GFN2 interaction energy. Its intermolecular
gradient is likewise the complete GFN2 result. At this stage the GFN2 D4
parameters and scale are retained unchanged; no separate D4 fit is made.

The GFN2 parameter tables and functional forms remain the baseline. Fitted
geminal parameters belong to this separate model and are recorded explicitly.

The existing NDO interfragment provider, short-range CT provider, and
interfragment geminal channels are excluded from the current energy. They may
be evaluated as diagnostics, but they cannot replace complete GFN2 in a
noncovalent result at this stage.

The intramolecular perturbative convention is

\[
 E_I^{(2)} = -\frac{|V_I|^2}{\Delta_I}, \qquad \Delta_I > 0,
\]

with the analytic derivative

\[
 \nabla E_I^{(2)} = -\frac{2V_I\nabla V_I}{\Delta_I}
 + \frac{|V_I|^2\nabla\Delta_I}{\Delta_I^2}.
\]

The CT provider is retained for the later approximate interfragment model.
Its orbital centers, energies, and analytic responses must come from the same
localized frame; it is not part of the current noncovalent energy.

## Localized geminal channels

A geminal channel is specified by two localized occupied-to-virtual
transitions. The current model admits only intramolecular channels. Its zeroth-order
gap is the sum of its two positive transition gaps. Its coupling is a declared
function of the corresponding bond lengths and model parameters. The channel
contributes \(-|K|^2/\Delta_{\mathrm{gem}}\), with derivatives of both \(K\)
and the gap included analytically.

The experimental generator also permits interfragment channels, but these are
disabled in the current model. A smooth cutoff is required wherever a channel
can enter or leave the selected set as geometry changes, so the energy and
gradient remain continuous.

The current `NDOExcitation` evaluator already sums first- and second-order
terms and differentiates their coupling and gap. The ORACLE path constructs CT
mono-excitations with analytic localized-orbital response. The experimental
geminal generator now accepts two explicit localized transitions and uses
\[
 K = A\prod_{m=1}^{2}\exp[-\beta(R_m-R_0)]S(R_m),
\]
where \(S\) is a quintic smooth switch from one to zero over the configured
cutoff interval. It returns a second-order channel with the sum of the two
transition gaps and includes analytic derivatives of the bond lengths,
orbital energies, radial factors, and switch. Bonding and antibonding orbital
centroids may coincide, as in H2; their separation cannot replace the nuclear
bond length. The orbital-centroid path remains available for later
interfragment channels. This exponential radial form and its parameters are
provisional; it is distinct from the fitted Gaussian intrabond correction.

## Fitted intrabond correction

The current fitted candidate uses each ORACLE Pauling bond once. The element
pair and bond-order bin (`<1.3`, `1.3–2.3`, or `>=2.3`) define a fixed class.
Each class with at least ten training bonds has a radial term

\[
 E_b(R)=-\frac{P_b\exp[-4\beta(R-R_{c,b})^2]}{2\Delta_b(R)},\qquad
 \Delta_b(R)=\Delta_{0,b}\exp[s_b(R-R_{m,b})].
\]

The class gap interpolates the GFN2 generalized 2×2 bond-block eigenvalue
gap as a function of bond length. It is not a self-consistent orbital gap at
each new structure. The radial energy, Cartesian gradient, and Cartesian
Hessian are evaluated analytically in `matrix_fragment_ndo.intrabond`.
Bond classes are frozen for a local geometry optimization. Rare classes with
fewer than ten training bonds receive zero correction. This is an effective
localized two-electron correction; the fit does not establish an ab initio
MP2 interpretation of its amplitude.

## Exact endpoint

The exact endpoint is the complete GFN2 energy and gradient in the equivalent
atom-local representation. In symbolic form,

\[
 E_{\mathrm{endpoint}} = E_{\mathrm{GFN2}}^{\mathrm{complete}},
 \qquad E_{\mathrm{CT,fit}} = E_{\mathrm{gem,fit}} = 0.
\]

An endpoint test must compare energy, gradient, and the relevant electronic
response quantities against the direct GFN2 implementation at identical
geometries and convergence criteria. A finite-cutoff result is not an endpoint
test.

## Parameterization and evidence required

The intramolecular correction uses all neutral singlet H/C/N/O records from
the indexed LCB26 geometry library that do not have the molecular formula of
a held-out harmonic molecule: 315 training geometries. The existing LCB26
MP2/def2-TZVP harmonic campaign supplies 11 H/C/N/O training molecules,
seven validation molecules, and one external molecule. Three harmonic cases
containing sulfur are outside the declared fit scope. Geometry records in the
indexed library have mixed reference levels; the harmonic targets are MP2
geometries and analytic Cartesian Hessians, not experimental fundamentals.
The source audit and extracted GFN2 quantities are stored in
`docs/reports/localized_gfn2_lcb26_target_audit_20261003.json` and
`docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json`.

The fit minimizes normalized Cartesian gradients at the 326 training
geometries and normalized bond-stretch Hessian projections on the 11 harmonic
training molecules. On the seven held-out harmonic molecules, mean gradient
RMS at the MP2 geometry changes from 0.00458 to 0.00285 Ha/bohr and mean
Cartesian Hessian RMS from 0.01172 to 0.00632 Ha/bohr². Local geometry
optimizations from the MP2 structures converge for all seven; their mean
bond-length MAE changes from 0.00612 to 0.00388 Å. The single external
H/C/N/O harmonic molecule is naphthalene, with bond-length MAE 0.00637 to
0.00302 Å. These are held-out results for this fixed candidate. All
geometry-optimization coordinate displacements stay below the ±0.2 Å local
bounds, and no bound is active at a solution. The fit and optimized geometry
reports are `docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json` and
`docs/reports/localized_gfn2_lcb26_optimized_validation_20261003.json`.

The exported evaluator reproduces the fit's energy and gradient correction
on all 334 stored H/C/N/O cases within 1.2×10⁻¹⁶; its Hessian agrees to the
same tolerance on the 19 harmonic cases where one was collected. On the
water dimer, its separate intramolecular contributions cancel exactly in the
interaction energy and gradient. The certificate is
`docs/reports/localized_gfn2_lcb26_fit_evaluator_certificate_20261003.json`.
The full GFN2 noncovalent route and its finite-difference interaction gradient
check are recorded in
`docs/reports/localized_gfn2_full_noncovalent_water_dimer_20261003.json`.

The D4 scale stays at its GFN2 value. The candidate has not yet been
certified for vibrational frequencies, rotationally projected force
constants, transfer to charged or open-shell molecules, or speedup.

Before a parameter set is described as validated, the record must include:

- analytic-gradient checks against central finite differences for each
  implemented channel family;
- degeneracy and orbital-frame invariance checks;
- held-out geometry, energy, and force-constant errors against the chosen
  reference data;
- end-to-end timings and active channel counts for each declared system.

No performance, accuracy, or scaling claim follows from the exact endpoint
certificate or from the existence of a spatial cutoff alone.
