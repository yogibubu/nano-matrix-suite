# Qualified ZAFF contact interactions

KEYMAKER calls matrix_architect.contact_field_protocol for construction
and promotion and matrix_kinetics.qualified_capture for capture.
The installed protocols are zaff-contact-field.v1 and
bane-qualified-capture.v1.

## Finite geometric design

Freeze the ORACLE contact assignment, SMITH relative coordinates,
radial interval, geometric candidate pool, random seeds and budgets.
The request assigns each candidate a unique identity and a permanent
training or excluded role. Independent reference data or the frozen
geometric construction supply the points.

Geometrical farthest-point selection covers each contact and radial
stratum. Rank analysis of retained poses identifies unobserved rigid
directions. Missing directions, centers of retained bends and mixed
displacements define finite completion stencils. All source geometries,
stencil coefficients, distances, seeds and state-tracking checkpoints
are recorded in the acquisition plans. A qualified field can guide
subsequent acquisition only within its certified domain.

## Electronic data and scalar fit

Declare the electronic method, basis, core treatment, active space,
integration grid, fragment references and parameter interpolation.
Compute energy and the full response gradient from the same electronic
solution. Verify convergence, internal reference stability and orbital
overlap along each branch. Preserve the complete derivative of a
geometry-dependent electronic mixing parameter.

Determine scalar coefficients, interpolation coordinates and regularization
from retained energy and gradient observations. Use deletion of entire
retained geometries for model selection. Compact conservative corrections
retain the asymptotic reference. Positive protected corrections qualify
the short-range extrapolation against the declared shape prior.

## Mandatory promotion

Before the field supplies point selection, capture or reverse escape,
require every retained and excluded geometry to meet both limits.

- Absolute energy error at most 1e-4 hartree.
- Maximum absolute projected-gradient error at most 1e-4 hartree/bohr.

Qualification also binds the coordinate definition, complete scalar
implementation, parameter bytes, finite-difference/covariance evidence,
and radial/channel coverage. The BANE loader rejects missing, stale or
failing qualification. Requested surface radii must be covered by
independent electronic observations in every channel.

Surface selection uses pilot counts; independent production sequences
evaluate the selected surfaces. Capture and reverse escape use the same
qualified field and common energy origin. Convolve internal-state
measures once before population integration. Report replicate errors,
energy/J convergence and the selected weight at each finite boundary.

## OH + methanol reproduction

The data in docs/papers/vrc_tst/data/zaff_short_range/final_protocol.json
identify 226 retained and 42 excluded intermolecular geometries.
The finite completion consists of 95 new geometries and 12 repeated
state checks, totaling 107 energy/gradient evaluations.
Angular data use tBP86/cc-pVDZ, CAS(1,1), doublet, with PySCF grid level 4.
The radial reference uses five frozen-core UCCSD(T)/aug-cc-pVTZ energies.
The archived observation arrays, role indices, frozen scalar model,
qualifications and requests reproduce the final calculation.

The same directory provides replay_capture_request.json, whose paths
are relative to the data directory. Run it on a declared compute host
using python -m matrix_kinetics.qualified_capture.
solve_qualified_network.py records the internal-state convolution and
the BANE-N population calculation. The corresponding exact assembled
input is docs/papers/master_equation/data/qualified_methanol/network_request.json.gz.

Changes to a finite acquisition design require an explicitly authorized
new design. Every field or coordinate change requires fresh qualification.
