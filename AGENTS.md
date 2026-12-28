# MATRIX repository operating rules

## Mandatory reuse of demonstrated procedures

Explicit user instruction, 11 December 2026: before changing a scientific or
numerical procedure, first run and verify the previous procedure that already
worked. Preserve that procedure and its checkpoints as the reference. Reuse its
existing nano-MATRIX modules. Any subsequent change must have an explicit
reason and a direct comparison with that verified reference. In addition,
explicit user instruction, 11 December 2026: NEVER change a scientific or
numerical procedure without first asking the user and obtaining explicit
approval. Verifying the prior procedure does not authorize a change. This
includes functional forms, fitting or selection rules, convergence criteria,
sampling and QM acquisition plans. Repeat an already authorized original
procedure as requested; obtain approval before any departure from it. For
intermolecular fitting, the successful CH3OH + OH pipeline is the required
first reference.

## Strict authorization boundary

- Modify only files and behavior that the user has explicitly requested in the
  current task.
- It is explicitly forbidden to make any additional change without obtaining
  the user's prior authorization, even when the change appears related, useful,
  corrective, simplifying, or necessary for cleanup.
- Do not perform opportunistic refactors, formatting, cleanup, dependency
  updates, test expectation changes, generated-file updates, or fixes for other
  failures unless the user has explicitly authorized each extension of scope.
- When an unexpected issue outside the authorized scope is found, stop changing
  that area, report the issue, and ask for authorization before modifying it.
- Reading files and running non-mutating diagnostics or tests is allowed when
  needed to complete or verify the explicitly requested work. Diagnostic
  findings do not authorize fixes outside the requested scope.
- Never stage, commit, synchronize, push, submit jobs, or modify another checkout
  unless the user has explicitly requested that action.
- Before finishing, inspect the diff and remove only changes introduced during
  the current task that fall outside its authorization boundary. Never remove or
  alter pre-existing user changes.

These rules apply to the entire repository and take precedence over convenience,
inferred intent, and unsolicited improvements.

## Anharmonic finite-difference acquisition

- Use one displacement magnitude per anharmonic derivative stencil. A
  second magnitude or Richardson scan requires an explicit request.
- Before launching displaced electronic jobs, test whether an exact symmetry
  of the reference and the constrained coordinate section maps a positive
  displacement to the corresponding negative displacement. When it does,
  evaluate one geometry and transform the energy, gradient and Hessian
  through the verified symmetry operation. Equal displacement magnitudes
  alone do not establish equivalence.
- Reuse compatible completed or running points from the same stencil.

## Immutable DVR acquisition rule

- Follow `dvr-sparse-analytic-fit.v1` for every DVR potential: acquire a limited,
  explicitly budgeted set of qualified electronic points, fit an appropriate
  analytic function, validate it, and generate all intermediate/dense DVR
  potential values from that function.
- Never launch electronic midpoint jobs or double a QM grid to converge a DVR.
  Grid/basis convergence evaluates the fitted function only. A deficient fit
  does not authorize new QM points; a revised finite acquisition plan requires
  explicit user approval.
- Use the registered KeyMaker analytic-fit protocol and retain its provenance.
  Changing this rule requires a new protocol version and explicit user approval.

## Immutable composite-field reference rule

- Use `trinity-reference-consistent-composite-field.v1` and its executable owner
  `matrix_trinity.reference_consistent_composite` for electronic gradient and
  curvature replacement. Local stationary-only replacements are forbidden.
- Retain high-level residual forces at a shared reference. A coordinate pullback
  through fourth order includes the gradient and fourth map derivative.
- Assembly alone never authorizes stationary VPT2. Qualify the reference and
  jointly transport all Hamiltonian/property operators before that use.
- Preserve versioned protocol and content fingerprints. Changing these rules
  requires a new protocol version and explicit user approval.

## Mandatory Eckart coordinate-jet qualification

- Use KeyMaker `dvr-eckart-coordinate-jet.v1` and
  `matrix_dvr.eckart_jet.local_eckart_rotation_torch` for differentiated local
  Eckart rotations at nonlinear references, including planar structures.
- Do not differentiate singular vectors of a rank-deficient covariance for
  second or higher coordinate derivatives. Value-only SVD alignment remains
  suitable for independent finite-geometry checks.
- Require independent coordinate-jet and kinetic-metric covariance checks
  before using transformed force/property tensors. Matching frequencies or
  first derivatives alone is insufficient. Preserve the complete source-force
  contraction with the fourth coordinate derivative and owner fingerprints.


## Immutable ZAFF acquisition and capture rule

- Select the initial finite fit and control geometries from independent reference
  data or a fixed geometric design. Never rank, discover, or generate them with
  an unqualified ZAFF field. Preserve controls across all subsequent fits.
- A new fit is only a candidate. Before ZAFF guides any further acquisition or
  supplies a reaction-complete capture calculation, require its electronic
  qualification for the requested contacts and radial interval, bound to the
  exact model, coordinate definition and qualification bytes.
- Require independent energy and projected-gradient checks in every requested
  channel, spanning the radial interval. Both gates are 1e-4 in atomic units.
  Geometry-only screening, quadrature convergence and a passing check in a
  different region do not permit use. A failed, absent or stale qualification
  blocks subsequent use.
- Route reaction-complete capture through the BANE qualified entry point and
  PES-guided electronic requests through the qualified ZAFF selection gate.
  Changing the rule requires an explicitly approved protocol revision.

## Immutable XH radial profile rule

- Use KeyMaker `zaff-inverse-distance-morse-depth.v1` and its owner
  `matrix_architect.radial_profiles.run_radial_profile_protocol` for every
  production XH radial profile used in DVR or variational CI/DMRG.
- Supply the individual equilibrium bond distance and physical derivatives
  K2, K3 and K4 in explicit units. Transform the jet analytically to 1/R,
  preserving all three derivatives, and fix De = 9 K2^3 / (2 K3^2), the depth
  of the Morse potential with the same K2 and K3. Do not fit a radial scan,
  choose De independently, or tune against measured bands.
- Use `matrix_pdvci.local_xh.contracted_xh_dvr_mode` to contract the certified
  analytic profile. This XH path takes precedence over the generic sparse-fit
  acquisition rule: no additional radial electronic points are needed.
  Evaluate any DVR grid directly from the analytic function and qualify its
  shape, radial domain and retained states. Project operator products before
  truncating the radial basis.
- Keep all mixed quadratic and anharmonic interactions explicit in the field;
  retain full VP2TD X and properties, subtract only the promoted contributions,
  and never recompute the external SAM states during refinement.
- Any change requires a new protocol version and explicit user approval.

## Immutable unified XH spectroscopy rule

- Use `trinity-local-normal-vcd.v1` for final local/normal XH IR/VCD output.
  Its owner is `matrix_trinity.local_xh_protocol`; KeyMaker exposes
  `--qualify-xh-spectrum`. Missing or failed evidence forbids final export.
- Gaussian axial tensors describe a velocity covector. Convert with the full
  instantaneous curvilinear metric, B(q)=A(q)G(q), before symmetrizing with
  canonical momentum. Fixed harmonic frequencies away from the reference
  are forbidden. Use `gaussian_aat_to_canonical_momentum`.
- Independently qualify operator phases, units, harmonic response and archive
  first-overtone closure. Preserve frozen full X, polyads and signed operators.
  Subtract promoted interactions algebraically; never recompute external SAM
  states during refinement. Select bounded promotions from GVPT2, not experiment.
- Require original-H residuals, mutual orthogonality, one shared ground for
  energy and properties, matched-polyad basis convergence of both frequencies
  and signed intensities, and independent spectral-completeness checks.
  Count a physical final state once even when several seeds reach it.
- An electronic, radial, algebraic or eigensolver test alone never qualifies
  the molecular spectrum. Numerical disagreement must remain visible.
- Changes require a new protocol version and explicit user approval.

## Mandatory reuse of existing nano-MATRIX algorithms

- Before implementing any numerical algorithm, inspect the existing tool
  registry, scientific owner packages, engines, workflows and benchmarks for
  that capability. Record the existing APIs, their scope and the precise
  missing function before making changes. Keyword searches in one package
  alone are insufficient.
- Reuse or extend the existing scientific owner; never create a parallel
  eigensolver, interpolation, integration, selection or dressing algorithm
  without completing this reuse check. Preserve and resume compatible
  checkpoints instead of restarting under a newly invented workflow.

## Immutable PDVCI kinetics and molecular intensity qualification

- Use KeyMaker `trinity-nonpolynomial-kinetic.v1` to freeze the common
  `matrix_trinity.polyspherical_kinetic` producer, acquired molecular field,
  frame/measure conventions and finite remote-only checkpointed control plan.
- The method is ALWAYS PDVCI. DMRG, Davidson, Lanczos or dense diagonalization
  are possible internal solvers of its variational block, not alternative
  scientific workflows. Reuse the existing selection and canonical dressing
  of both Hamiltonian and transition properties.
- The kinetic representation is independent of that solver: polynomial for
  SAM, or the existing more general/tabulated/native description for LAM,
  with consistent measure, mixed kinetic terms and rotational properties.
  Every declared approximation must pass its operator-convergence control.
- The just-registered v1 protocol terminology that contrasts PDVCI with
  tensor variational solution is superseded by this explicit user instruction.
  Preserve those manifests; correct their taxonomy only in a new version.
- Use `trinity-rovibrational-intensity-convergence.v1` and the executable
  owner `matrix_trinity.rovibrational_protocol` before accepting molecular
  line strengths. Every weak and bright partner, signed amplitude and
  frequency must pass the frozen source-operator, variational, quadrature,
  domain and dipole controls. Owner-certified response bounds may replace
  expensive full-spectrum recomputation.
- A small operator check, an MPO with unmet error bounds, stable frequencies
  or a stable bare H31 coefficient is not molecular intensity convergence.
  Candidate MPOs may generate trial spaces; final checks must use the original
  unexpanded operator and the same frozen PES/DMS.
- Preserve prior protocol manifests and catalog versions. Changing physics,
  acceptance rules or numerical budgets requires a new content-identified
  plan; changing an immutable protocol requires a new approved version and
  explicit user approval. No control failure authorizes further QM points.

## Perturbative HW/H31 and independent PDVCI references

- Use `trinity-perturbative-hw-h31.v1` for the perturbative coefficients and
  their rectilinear/curvilinear comparison. The primary HW/H31 method remains
  perturbative. The ALWAYS-PDVCI rule above governs its independent variational
  reference; it does not redefine the coefficients as variational quantities.
- Closed algebraic SI equations must eliminate vibrational intermediate-state
  sums, state denominator/contact conventions, retain all derivative/measure
  terms and distinguish established identities from curvilinear extensions.
- A numerically qualified coefficient does not certify an absolute line
  intensity. Preserve separate coefficient and PDVCI-reference certificates.

## Mandatory small variational space and perturbative stretches

Explicit user instructions, 21 November 2026:

- The PDVCI variational space P MUST remain small. Do not use full CI,
  complete-candidate P calculations, or indiscriminate enlargement of P as
  a convergence strategy, including for independent reference calculations.
  Retain only the essential explicitly coupled target/resonance block;
  treat external configurations in Q through the existing consistent
  perturbative dressing of BOTH Hamiltonian and dipole.
- Stretching modes MUST remain perturbative. Do not include stretching
  coordinates in a variational treatment of the quartic force field, and do
  not promote stretching excitations into a variational ladder to improve
  apparent convergence. Virtual stretching contributions and their mixed
  couplings must be retained at the declared perturbative order in the
  effective Hamiltonian and transition operator.
- A quartic Taylor force field is not authorization for nonperturbative
  stretching diagonalization. The rules above supersede earlier campaign
  plans permitting complete-P or enlarged variational stretching spaces.
  Preserve those checkpoints as provenance; do not resume those campaigns.

## Complete-reference PDVCI and mandatory reuse

Explicit user instructions, 22 November 2026:

- Always modify or connect the existing scientific algorithms. Creating a new
  numerical algorithm is allowed only when the required capability is absent
  and its absence has been verified across the existing owners and runtimes.
- PDVCI starts with the COMPLETE perturbative dressing already present. A
  promotion subtracts only the perturbative contribution promoted to the
  variational block, then adds its explicit variational interaction. Do not
  rebuild the external perturbative dressing as the selected space grows.
- Use the existing algebraic PDVCI reference, promotion and property owners.
  The numerical residual-coupling selection driver is not a substitute for
  this complete-reference algebraic workflow.
- Present one modular curvilinear approach: reduced diagonal-anharmonic VPT2
  with perturbative quadratic couplings; complete VP2TD plus contracted DVR;
  then PDVCI, extendable to full VCI. DMRG is an internal solver, not a
  different physical model. Nonpolynomial kinetic terms are supported
  independently of the choice of nuclear-motion solver.

## Mandatory inexpensive mixed-coordinate baseline

Explicit user instructions, 22 November 2026:

- Every molecular comparison must include harmonically coupled anharmonic
  oscillators for local stretching and LAM coordinates, with normal modes for
  the remainder. All coordinates are curvilinear.
- Stretching diagonal quartics remain one-dimensional VPT2 at every level;
  LAM diagonal potential and kinetic operators use qualified fitted functions
  and contracted DVR states. Include a periodic-LAM case (methanol torsion).
- The local-mode construction excludes quadratic cross couplings only while
  defining its reference directions. Restore the omitted potential AND kinetic
  harmonic couplings explicitly in the inexpensive coupled baseline.
- Additional selected anharmonic couplings are a separate refinement. Never
  substitute an all-coupling reference for the inexpensive baseline or call
  an uncoupled set of diagonal oscillators harmonically coupled.
- Compare against the Cartesian harmonic model, full GVPT2, and the declared
  PDVCI refinement. Report acquisition and nuclear-solution costs separately;
  an expected accuracy/cost advantage is not a measured molecular result.
