# Preliminary transition-state exploration protocol

## Scope

This protocol constructs a Cartesian starting geometry from two mapped minima.
It ends when that geometry is handed to the already qualified standard
ORACLE/SMITH/LINK transition-state workflow.  Exploration never transfers its
temporary coordinate chart into exploitation.

Both endpoints must first be stationary minima on the same potential-energy
surface used for path exploration.  A label or a minimum obtained with another
electronic-structure model is not sufficient: the endpoint analytic gradients
must satisfy the frozen exploration tolerance.  If either endpoint fails, both
mapped structures are reoptimized with standard symmetry-preserving
ORACLE/SMITH/LINK minimum coordinates on the exploration backend, and exact
final Hessians must confirm index zero before any path is rebuilt.

The two graph-isomorphic cases are first-class reaction-atlas entries:

- a connected graph gives a conformational transition, with periodic SONIC
  coordinates transported on their shortest branches;
- a disconnected graph gives a noncovalent reorientation, with linear
  fragment translations and shortest-arc quaternion interpolation of rigid
  orientations.

Exploration uses a dynamic C1 chart by default.  It does not impose the parent
symmetry of either minimum.  Symmetry is perceived pointwise only where the
selected exploration policy explicitly requests it.

## Escalation, not one universal path method

Tier 0 realizes seven topology-aware images and evaluates their energies.  A
unique interior maximum must be bracketed by its two neighbours before a local
concave interpolation selects the seed.  This is the default because the
geometric work is cheap and exploitation has already been qualified.

Tier 1 is triggered by an unbracketed or non-unique maximum, incompatible
forward/backward Cartesian branches, severe close contacts, or failure of the
standard TS optimization.  Let `q_A` and `q_B` be endpoint SONIC vectors,
using shortest periodic differences, and let

`u = (q_B - q_A) / ||q_B - q_A||`.

For image fraction `s`, hold

`u^T (q - q_A) = s ||q_B - q_A||`

fixed and minimize only with the projected gradient

`g_perp = (I - u u^T) g`.

Forward and backward relaxed continuations are first tested for numerical
identity at 10^-6 angstrom.  Because independently converged constrained
optimizations need not end at bitwise-identical geometries, a failed identity
test is followed by a calculation-free branch audit.  The audit applies one
endpoint symmetry operation consistently to the complete path and requires a
maximum per-image RMSD of 0.01 angstrom, a maximum paired energy difference of
5 x 10^-6 hartree (the frozen geometry-seed energy tolerance), and identical
discrete maxima and minima in the two energy profiles.  Only simultaneous
agreement of geometry, energy, and profile shape certifies the same branch;
otherwise the workflow escalates to Tier 2.  The 0.01-angstrom threshold is a
path-equivalence test and is deliberately distinct from the 0.075-angstrom IRC
endpoint-assignment threshold.  Tier 1 is a constrained path relaxation, not a
TS optimization and not a symmetry-preserving exploitation step.

Once Tier 1 or a higher tier has certified a unique path maximum, exploitation
starts with an exact backend Hessian at that selected seed.  The same
initialization is mandatory for Tier 2 and Tier 3 handoffs; escalation changes
how the seed is located, not how the standard optimizer is initialized.  The
Hessian is transformed to
the fresh symmetry-preserving SONIC chart by the direct active-coordinate
congruence used for an exact initial curvature seed.  No curvilinear B-prime
term is added at
this nonstationary geometry: that term changes the inertia of the seed matrix
and can create extra negative internal-coordinate curvatures that are absent
from the physical Cartesian Hessian.  Subsequent curvature updates account for the
optimization history.  This initialization is deterministic and
multi-backend; it does not change the rational-function step algorithm, lower the
retained symmetry, or extend the qualified 50-step exploitation bound.  It
prevents spurious extra negative curvatures in an approximate model Hessian
from invoking DXRFO's deliberately large downhill treatment of additional
negative modes on a path that has already paid for orthogonal relaxation.

Tier 2 uses an internal-coordinate freezing string when a single fixed endpoint
direction cannot follow the path curvature.  Tier 3 uses a complete
double-ended growing string only for multi-step paths, bifurcations, or
persistent branch disagreement.  A bracketed Tier 2 maximum also escalates to
Tier 3 when its standard, exact-Hessian exploitation exhausts the qualified
50-step bound: the complete string then supplies the missing transverse path
relaxation before a fresh Cartesian handoff.  The escalation is accepted only
with the matching exploitation request, failure record, and complete optimizer
summary.  EIP or BITSS are useful two-image alternatives
to evaluate during the campaign, especially for flat surfaces where a full
string would be unnecessarily expensive.

At each Tier 2 growth cycle, both frontier seeds and their local tangents are
built from the same frozen pre-cycle frontier pair.  A rigid quaternion path or
a qualified mixed SONIC/quaternion path has a unique shared geometric
continuation.  For every general SONIC builder, however, the reactant and
product continuations are realized independently from their respective frozen
fronts.  Tier 2 therefore does not reimpose the forward/backward branch-
equivalence test whose failure can trigger the escalation from Tier 1.  The two
frontier nodes are then relaxed independently and concurrently, and both
frozen fronts are updated only after those relaxations finish.  Each node
receives exactly one optimization step.  This preserves the double-ended
algorithm while avoiding both branch-selection and execution-order bias.  A
single remaining centre node is necessarily evaluated alone.

Reaction-kernel charts are the exception to the changing local-tangent gauge:
their defining scalar coordinate is the normalized projection on the original
mapped endpoint displacement.  That direction is frozen for the whole Tier-2
run.  Every relaxed node records its endpoint progress, which must be monotone
from its own side; a tolerance of `5e-8` accommodates accumulated nonlinear
realization roundoff but cannot hide a genuine reversal.  This prevents
successive local path rebuilds from alternating between Cartesian branches.

Tier 3 starts from the complete ordered Tier-2 string rather than rebuilding a
new path.  In each sweep, all internal nodes are independently advanced by one
LINK step using the gradient orthogonal to the local path tangent; the endpoints
remain fixed.  The tangent is the energy-weighted improved string tangent: on
a locally monotone energy profile it follows the segment toward higher energy,
whereas at an extremum it combines the forward and backward mixed
SONIC/shortest-arc quaternion tangents with the two energy differences.  This
prevents the central neighbour chord from cutting a sharply curved path or
creating a migrating kink.  Only after every node in the sweep has been
advanced is the whole curve reparameterized at uniform aligned Cartesian arc
length, with each new geometry realized in the same mixed SONIC/quaternion
coordinates.  This simultaneous update avoids a directional node-order bias.
Convergence requires both the transverse-gradient norm and the displacement
caused by reparameterization to satisfy request-frozen tolerances.  A request-
frozen sweep bound is a fail-fast limit, never a reason to label an unconverged
path as complete or to hand it to exploitation.  A converged string with more
than one maximum is decomposed into elementary segments before any saddle
optimization.

A string that regularly reaches this bound may be continued in a separate,
bounded calculation.  The continuation protects the preceding result and
request, starts from the final reparameterized string, retains the same
endpoints, coordinate definition, tolerances, per-node relaxation contract,
trust-radius floor, and per-segment sweep bound, and appends to the cumulative
sweep and evaluation history.  It does not reclassify the preceding segment as
converged.  Global exploitation remains disabled until a continuation satisfies
both original convergence thresholds.  A separate local qualification may
extract a strict three-node maximum bracket from the final two sweeps without
changing that global status.  The maximum must occur at the same discrete node
in both sweeps; the maximum and its two neighbours must satisfy the original
transverse-gradient and reparameterization-displacement tolerances; and the
maximum geometry must change by no more than the original displacement
tolerance between the two sweeps.  Nodes outside this bracket do not enter the
local decision.  The qualification record protects the incomplete string,
reports both global and local metrics, and is the only alternative Tier-3 input
accepted by standard exploitation.  If several maxima pass these tests, each
remains a distinct candidate and its index must be selected explicitly before
exploitation.  After a complete bounded segment, local turning angles are
measured in a sequentially aligned Cartesian frame.  A corner above 45 degrees is then
under-resolved: midpoint images are inserted in its two adjacent mixed
SONIC/quaternion segments, up to four new nodes per bounded continuation.  The
midpoint is realized by the same path builder, so refinement does not alter the
endpoints, coordinate chart, path branch, or convergence criteria.  This
curvature test is system-independent and is recorded in the continuation
request.  A continuation that has already inserted curvature midpoints retains
that refined node set; repeated insertion is not used as a substitute for
correcting the tangent.

For a rejected one-step transverse update, the trust radius is halved from
0.15 angstrom to the last value not below 0.001 angstrom.  The first accepted
step ends the backtracking; an entirely rejected sequence is a documented
Tier-3 failure.  This bound is frozen in the request and expends additional
backend calls only at rejected nodes.

## Exploitation and segmented IRC validation

The selected exploration geometry starts the standard symmetry-preserving
ORACLE/SMITH/LINK transition-state exploitation.  An exact analytic Hessian
must confirm index one before LINK follows the two intrinsic-reaction-coordinate
branches in mass-weighted Cartesian coordinates.  Each endpoint is assigned to
one of the two declared minima through topology-preserving atom permutations;
an assigned aligned RMSD not exceeding 0.075 angstrom identifies recovery of
that minimum.  The assignment is bijective across the two branches.  Each
branch is therefore tested only against its distinct assigned target, rather
than against the nearer minimum independently.  If both initial displacements
lie within the threshold of the same shallow basin, the branch assigned to the
other minimum continues.  A premature same-target termination is preserved as
a full-state continuation checkpoint and is not accepted as a completed IRC.

The symmetry-preserving saddle revalidation uses the totally symmetric SONIC
block and verifies the complete coordinate count and every irreducible-
representation count.  The unique physical negative mode used to initiate the
IRC is selected independently from the translation/rotation-projected exact
Cartesian Hessian.  It may belong to a non-totally-symmetric representation of
the saddle group when descent lowers the symmetry toward the minima.  In that
case LINK retains the higher saddle symmetry during revalidation and releases
the symmetry only through the signed Cartesian IRC displacement; it does not
lower the TS symmetry to make the mode appear in the active optimization block.

If an exact Cartesian Hessian instead identifies more than one physical
negative mode, the geometry is retained as higher-index path evidence and all
mode multiplicities are reported.  It is not forced through an index-one
optimization.  The path is decomposed; a displacement along a
symmetry-lowering mode is generated only by the separately authorized symmetry-
breaking operation.  The longitudinal negative mode is identified by its
overlap with the endpoint displacement.  Signed branches are generated only
along the remaining orthonormal negative modes, after which a fresh
ORACLE/SMITH chart and the standard index-one LINK exploitation are used for
each branch.  Every converged branch still requires an independent exact
Hessian and bidirectional reaction-path validation; symmetry-equivalent branch
results are merged only by a separate identity audit.  Forward and reverse
atlas entries share a canonical,
endpoint-order-independent pair identity, and neither direction is qualified
until the two IRC branches recover the two distinct declared minima.

An IRC that regularly reaches its request-frozen step bound may be continued in
a separately authorized calculation.  LINK stores, for each branch, the last
geometry, mass-weighted coordinates and gradient, updated mass-weighted Hessian,
cumulative arc length, gradient history, energy, and complete point history.
The next calculation revalidates the same exact index-one saddle and continues
only branches marked `SEGMENT_STEP_BOUND`; a branch that already reached its
minimum is carried forward without reevaluation.  The saddle geometry, exact
negative mode, atom ordering, target minima, step size, gradient tolerance, and
0.075-angstrom endpoint threshold are immutable across segments.  A branch
stopped by a predictor-corrector failure cannot be relabelled as step-bound and
cannot use this continuation route.

## Evidence behind the design

- Zhu, Thompson, and Martínez showed that geodesic interpolation produces
  purely geometric initial paths close to minimum-energy paths without the
  usual redundant-coordinate interpolation failures:
  <https://doi.org/10.1063/1.5090303>.
- Double-ended growing string grows a path inward from the two minima and does
  not require a complete initial path:
  <https://doi.org/10.1063/1.1691018>.
- The freezing-string family reduces force calls by optimizing and freezing
  successive nodes; its automated TS-search formulation is described at
  <https://doi.org/10.1021/acs.jctc.5b00407>.
- The 2025 internal-coordinate freezing string is the closest published method
  to MATRIX's Tier 2 design:
  <https://doi.org/10.1021/acs.jctc.5c01492>.
- IDPP improves an initial path through a pair-distance auxiliary objective and
  is a useful Cartesian fallback for steric clashes:
  <https://doi.org/10.1063/1.4878664>.
- EIP uses two images and first derivatives only:
  <https://doi.org/10.1021/acs.jctc.2c00137>.
- BITSS also uses two images and is designed for memory-efficient saddle search
  on complex energy landscapes:
  <https://doi.org/10.1063/5.0102145>.
- Direct MaxFlux is a recent derivative-light variational path method; its 2026
  Gaussian wrapper demonstrates that it can consume conventional QST2/QST3
  endpoint inputs:
  <https://doi.org/10.1002/jcc.70378>.
- Automated reaction-complex orientation is a distinct endpoint-preparation
  problem for bimolecular reactions.  The 2026 Orienta procedure is relevant
  before MATRIX receives two optimized noncovalent minima:
  <https://doi.org/10.1021/acsomega.6c00087>.
- MEPIN predicts complete paths from endpoints using geometric priors and is a
  modern machine-learning comparator:
  <https://doi.org/10.1021/acs.jpclett.5c02620>.

Machine-learned TS guesses and Hessians are promising accelerators, but they
remain model-domain dependent.  They are optional campaign comparators, not a
required part of the multi-backend default protocol.

## Campaign and acceptance

The machine-readable campaign is
`matrix_chem/data/ts_exploration_campaign_v1.json`.  It covers every reaction
atlas family, adds two conformational cases and two noncovalent quaternion
cases, and retains single-atom elimination/addition as negative controls.
Besides the local Baker qualification, the public endpoint and TS structures
from the internal-coordinate FSM study provide an independent set of more than
40 double-ended reactions: <https://github.com/thegomeslab/ML-FSM>.

For every positive case and every tier actually used, record energy and gradient
counts, standard TS iterations, seed-to-saddle mass-weighted RMS displacement,
exact-Hessian index, endpoint-basin recovery, and unintended graph edits.  A
method is promoted to a default tier only if it improves robustness without
regressing already successful Tier 0 cases.  Iteration limits are not raised to
hide a poor initial path.
