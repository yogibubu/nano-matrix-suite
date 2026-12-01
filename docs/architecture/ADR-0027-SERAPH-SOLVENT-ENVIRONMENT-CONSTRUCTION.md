# ADR-0027: SERAPH solvent-environment construction in nano-Matrix

## Status

Narrowed by the ownership review of 2026-07-28.

The numerical APIs described below remain compatibility APIs. For new
KEYMAKER workflows, the current decision is:

| Scientific goal | Canonical owners | SERAPH contribution |
| --- | --- | --- |
| Microsolvation/minimum search | SENTINEL → LINK → CYPHER | None |
| Finite library/lattice solvent shell | ARCHITECT → ZAFF → SENTINEL or MIFUNE → CYPHER | None |
| Solvent cavity and density equilibration | ARCHITECT → SENTINEL or MIFUNE → ZAFF → CYPHER | None |
| Hybrid cavity/first-shell search | ARCHITECT → SENTINEL or MIFUNE → ZAFF/LINK → CYPHER | None |
| Solid surface/interface | SERAPH → ZAFF → LINK/SENTINEL → CYPHER | Cut the finite surface and prepare adsorption/diffusion geometries |

This review found no need for another placement algorithm, cavity builder,
density adjustment, clash potential, initial-population generator, electronic
evaluator, or clustering method. ARCHITECT already removes whole clashing
molecules while carving the solute cavity and rebuilds at compensated density.
SENTINEL MC or MIFUNE MD performs warm-up/equilibration; the ARCHITECT/ZAFF
warm-up calibrator freezes density correction before production. KEYMAKER and
LINK already reject too-short contacts, SENTINEL owns Latin-hypercube and Haar
initialization plus GA/MC, and CYPHER owns medoids.

## Decision

nano-Matrix retains **SERAPH — Solvent Environment Reconstruction by Adaptive
Placement and Handoff** only as the owner of finite surface/interface geometry
preparation. The package is `matrix-seraph`; KEYMAKER is its conversational
and graphical router.

The public suite name is nano-Matrix. Existing `matrix-*` distributions,
imports, schemas, commands, and environment variables remain stable
compatibility identifiers.

The compatibility API implements four construction strategies:

1. bottom-up energy-guided growth;
2. fast stochastic bottom-up filling;
3. top-down vdW cavity carving from a supplied bulk configuration;
4. hybrid top-down carving followed by bottom-up first-shell repair.

None of these four solvent-construction strategies is selected by new
KEYMAKER workflows. They remain callable for compatibility. New cavity and
density workflows use ARCHITECT followed by SENTINEL MC or MIFUNE MD and the
resident ZAFF warm-up/freeze contract.

Bottom-up construction also accepts an exact multicomponent composition.
Solvent, cosolvent, cation, and anion templates are interleaved with a
deterministic balanced-deficit schedule rather than added in composition
blocks. Every insertion is scored against all already placed species through
the same ZAFF owner API. Target and realized counts, mole fractions, formal
total charge, component roles, sources, and the insertion schedule are frozen
in `matrix.seraph.mixture_handoff.v1`. Resident monatomic ions belong to ZAFF;
SERAPH does not maintain a competing ionic parameter table.

SERAPH is exclusively nonperiodic. It never infers, wraps, or replicates a
periodic cell. Top-down input is a finite molecular domain, and every output
retains an explicit spherical or ellipsoidal NPBC boundary. This is a
scientific design decision of nano-Matrix.

SERAPH owns construction-time pose selection, adaptive construction walls,
construction diagnostics, seed provenance, trajectory output, and the frozen
handoff manifest. It does not own:

- transferable structures, CM5 charges, GAFF2/GLOB parameters or NPBC fields
  (ARCHITECT/ZAFF);
- production GA or MC (SENTINEL);
- production MD (MIFUNE);
- clustering and ensemble reduction (CYPHER);
- geometry optimization (LINK).

The adaptive wall may change only while SERAPH is constructing the
environment. Its final geometry is frozen and signed before production
sampling; production restart semantics remain unchanged.

## User contract

The public name in menus, chat, files, schemas and reports is SERAPH. No
external program name is used as an alias.

For SERAPH, KEYMAKER asks only for the solid, outgoing surface normal,
adsorbate and surface-study controls. Solvent construction is handled by the
existing simulation workflow.

It then shows progress and produces final XYZ, growth/carving trajectory,
per-step diagnostics and a handoff to GA/MC/MD.

## Performance contract

Candidate generation is vectorized. Large builds use cell-list neighborhood
queries and a smooth finite electrostatic cutoff. Candidate scoring and
top-down carving are compiled and CPU-parallel; CUDA and Apple MPS are optional
batch backends selected through the shared nano-Matrix runtime policy. GPU
results are checked against deterministic samples from the compiled float64
CPU reference and fall back safely when unavailable or outside tolerance.
Backend, device, precision, worker count, validation errors, and fallback
reason are recorded.

The heavy all-pair construction batch is an owner API in ZAFF. It evaluates
Gaussian-erf and undamped Exp-PE components together with chunked vectorized
CPU kernels or a Torch CUDA/MPS tensor kernel. ZAFF selects a GPU only above
an auditable pair-work threshold (or on explicit request), validates a
deterministic sample against float64 CPU, and falls back with a recorded
reason. ZAFF also owns the canonical CSR scheduling rows. CSR and local cell
lists are scheduling hints only: the evaluated physical pair scope remains
all-pair and therefore asymptotically correct.

SERAPH does not define a second construction Hamiltonian. It consumes ZAFF's
resident all-pair Gaussian-erf electrostatics (charge penetration is always
active), undamped Exp-PE short-range interaction, and continuous NPBC
confinement. For TIP3P-FB and GLOB solvents the confinement is ZAFF's C2
Morse-Gaussian translation of the published UvdW polynomial; domains smaller
than a calibrated wall layer and custom solvents use ZAFF's generic C2
repulsive-site boundary with an explicit provenance reason.

The suite-wide `nano-matrix.scientific-contract.v1` is binding: physical
contributions are continuous, asymptotically correct, and cannot change
discontinuously with a discrete topology or neighbour list. Therefore a
neighbour list is only an acceleration structure; it cannot alter the
construction score. Missing reusable physics is added to the ZAFF or
matrix-chem owner API before SERAPH consumes it.

Stored trajectory frames are bounded independently of the molecule count.
Search quality has explicit `quick`, `normal`, and `complete` presets. A
progress callback avoids coupling the kernel to a GUI or terminal.

Bottom-up proposal generation mixes seeded Haar poses with solvent-specific
charge-guided contacts. Charged sites come from the resident CM5/template
observables; complementary existing sites are sampled by charge magnitude and
contact distances use the resident vdW radii. This is an importance proposal,
not an extra energy or a topology switch: every pose is accepted or rejected
by the same all-pair ZAFF Hamiltonian. Pure Haar generation remains available
as a reproducible control.

Hydrogen-bond diagnostics use the resident `matrix-chem` recognition plan to
freeze donor and acceptor identities from each immutable molecular template.
SERAPH then evaluates every intermolecular donor--acceptor pair with the
resident error-function coordination switch times the smooth angular factor.
The reported value is an effective continuous coordination number, not a hard
distance/angle count; neighbour lists and changing intermolecular topologies
cannot create jumps.

Flexible solvents are represented by a frozen ensemble of rigid conformers
rather than by deforming a molecule inside the placement kernel. SERAPH reads
the resident `matrix.sentinel.conformer_archive.v1` layout (or the same generic
JSON records), validates atom counts, recenters every geometry, and samples
user weights or Boltzmann weights derived from archived physical energies.
The selected conformer index is recorded at every accepted step. Conformer
discovery and intramolecular energetics remain owned by SENTINEL/LINK.

Electronic relaxation and property acquisition are provider-neutral. Any
nano-Matrix adapter, resident field, or arbitrary external command may supply
the common evaluator/relaxer contract. The provider and requested level are
part of the handoff manifest. External wrappers exchange versioned JSON over
standard input/output and are launched without a shell. A relaxation request
without a bound adapter fails explicitly.

Backend choice is not independently guessed by SERAPH. KEYMAKER calls the
resident `matrix-qm` capability registry with the requested L0/L1 method and
derivative, freezes `matrix.seraph.link_backend_selection.v1`, and hands that
verified selection to LINK. An unavailable exact request produces ranked
alternatives requiring explicit scientific confirmation; it is never silently
substituted.

## Reproducibility

Every build records the realized seed, construction direction, quality,
electrostatic model and cutoff, fixed atoms, wall history, termination reason,
input bulk hash when present, and output paths.

Every bottom-up construction can also write an atomic
`matrix.seraph.checkpoint.v1` record containing accepted coordinates, the
bounded trajectory, diagnostics, adaptive wall state, realized seed, and full
NumPy bit-generator state. Restart is allowed only when a SHA-256 fingerprint
of every scientific input matches. Checkpoint location, write interval, and
the resume switch are transport controls and are excluded from that
fingerprint. The checkpoint is committed before progress is emitted, so a
failed UI callback or terminated background worker neither repeats nor skips
an accepted placement.
