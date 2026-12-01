# ARCHITECT–ZAFF runtime contract v1

Status: frozen artifact contract; runtime ownership migrated to `matrix-zaff`
by ADR-0025.

ARCHITECT constructs, validates and serializes ZAFF force fields.
`matrix-zaff` loads and evaluates them. LINK and SENTINEL may use the resident
runtime in place of a QM backend; they do not import ARCHITECT or inspect or
refit internal PIC/SONIC parameters.

## Versioned records

| Record | Schema | Owner |
| --- | --- | --- |
| Force field | `matrix.zaff.force_field.v1` | ARCHITECT |
| Runtime declaration | `matrix.architect.runtime_contract.v1` | ZAFF (legacy schema name) |
| One-point result | `matrix.architect.evaluation.v1` | ZAFF (legacy schema name) |
| Derivative audit | `matrix.architect.derivative_validation.v1` | ARCHITECT validation |

The force-field JSON embeds the runtime declaration. Unknown additive keys
must be ignored by v1 readers; changing units, array layout or the meaning of
an existing key requires a new schema identifier.

The compatible `0.1.0rc6` extension adds immutable periodic-coordinate
records, torsion prescan plans and optional
`matrix.zaff.ring_puckering_surface.v1` records to the embedded anharmonic
model. Periodic records retain the SMITH domain, periodicity, molecular
symmetry, reference value and status, priority atom, barrier seed, provenance
and validation status. Endocyclic bends are never declared periodic. Derived
ring phases are presentation, acquisition and parameterization coordinates.
New ZAFF constructions use CHARM height components for the native ring block;
frozen fields retain their serialized chart unchanged. Their pole-safe TEAM+
kernels and any diagnostic ring surfaces are evaluated through the
nonsingular native RPck components, so the analytic runtime never
differentiates a gauge-singular azimuth at a chair pole. Balanced triangular
flaps remain the SMITH/LINK optimization default rather than the ZAFF global
surface chart.

The additive `matrix.zaff.flap_ring.v1` record supplies the complementary
local force-field form.  A deterministic balanced triangulation produces
exactly `N-3` signed flap angles.  Its periodic angular energy has a sparse
positive-semidefinite curvature graph and optional local quartic stabilizers;
the whole term is multiplied by the product of the normalized continuous
ORACLE bond-order switches on the real cyclic bonds.  Triangulation diagonals
never enter that product.  Thus CHARM remains the smooth global chart, whereas
flaps provide the simpler local ZAFF kernel and the ring contribution vanishes
smoothly if any defining bond dissociates.  Parameters may be learned from QM
or GFN-FF reference data, but the serialized runtime form remains a ZAFF term.
The production Hessian interface is an exact matrix-free product with linear
work and storage in the ring size plus the sparse flap-coupling count; explicit
dense ring Hessians exist only as a small-block validation interface.

GFN-FF remains an admissible parameter donor and none of its terms is a
compulsory ZAFF default. A compiled hybrid profile may nevertheless select the
exact GFN-FF EEQ (`qeq` is accepted as an input alias), special-torsion,
hydrogen-bond, and halogen-bond families independently. EEQ replaces both the
fixed ZAFF Gaussian electrostatics and the ZAFF QEq/SQE response; it is never
added to them. The other selected families are sparse additive corrections.
ARCHITECT strips ordinary GFN-FF angles and torsions from a special-torsion
record, strips every unselected H/X family, and always strips bonded ATM. The
runtime repeats these checks and rejects a tampered artifact, preventing
silent double counting. The default profile continues to use the
synthon-typed, three-switch ZAFF torsions and directional Exp-PE interactions;
the hybrid is created explicitly with
`attach_gfnff_components_to_zaff(...)` and records the selection in the model
artifact.

## Input contract

- atom symbols and atom order must exactly match `atoms` in the force field;
- Cartesian coordinates have shape `(natoms, 3)` and unit angstrom;
- a caller may request any nonempty subset of `energy`, `gradient`, `hessian`;
- a caller may select a stored `Z0`–`Z3` level;
- a completed local-SONIC field may instead supply its frozen enriched `xyzin`
  coordinate source to activate the physical anharmonic runtime;
- anharmonic `xyzin` evaluation and harmonic `Z0`–`Z3` selection are mutually
  exclusive because the derivative tensors belong to one frozen SONIC basis;
- batch evaluation is an ordered list of geometries and preserves that order.

## Output contract

The one-point record contains:

- `energy_hartree`, scalar or `null` when not requested;
- `cartesian_gradient_hartree_per_bohr`, length `3*natoms` or `null`;
- `cartesian_hessian_hartree_per_bohr2`, symmetric
  `(3*natoms, 3*natoms)` array or `null`;
- `properties`, the ordered set actually evaluated;
- `source`, identifying the harmonic, Taylor or physical/Taylor-hybrid runtime;
- `execution`, including the physical-term and Taylor-fallback counts for a
  completed local-SONIC field, the number of coupled terms, the number of
  pole-safe TEAM+ ring-phase terms and the number of active diagnostic
  ring-puckering surfaces.

The LINK–SENTINEL protocol remains the outer orchestration contract. LINK puts
these E/G/H values into `matrix.link.sentinel.request.v1`; SENTINEL never needs
to import MATRIX internals or parse the ZAFF fit.

The resident ZAFF evaluator owns MM scaling. For sufficiently large systems it
builds a spatial neighbor list for bounded short-range terms and selects the Laplace
FMM for electrostatics when the optional FMM backend is available. Small
systems retain direct pairs as the reference implementation. Every evaluation
records the selected short-range backend, electrostatic backend, cutoff,
neighbor-pair count and FMM precision in `execution.mm_runtime`; LINK and
SENTINEL therefore share one observable policy. `trinity optimize-gf` requests
the ZAFF Hessian at the optimized geometry and writes it into the GF/SONIC
input without invoking a second electronic-structure backend.

## Quantitative model selection

Every compiled field records the uncoupled diagonal PIC and local-SONIC
baselines. Ring systems additionally record a local hybrid that retains SMITH
ring-deformation/puckering blocks and all unreplaced ORACLE PIC rows. For each
available family it also records the three-coupling checkpoint and
the smallest models reaching 5%, 2% and 1% projected-Cartesian Hessian
eigenvalue error. Couplings are selected in projected Hessian space with a
complete active-support refit after every addition. The audit stores the ten
largest marginal spectral gains and a chemical relation label for each term.
SONIC construction uses local center/ring SALCs only and never the global
molecular point group.

The hybrid is an additive v1 record: older fields need not contain it. Its
coordinate basis identifier is `HYBRID_LOCAL`; readers that construct zoom
levels must accept this identifier before activating a hybrid level. The
serialized audit lists special coordinates, replaced native PIC labels, rank,
redundancy and any deterministic rank-restoration rows. All stretches and
exocyclic torsions remain native PICs.

Coupling-score evaluation accepts an explicit worker count. Zero means
automatic selection capped at 32 workers. This changes only execution speed;
tie-breaking and the resulting ordered support are deterministic.

## Conformance

`architect validate field.zaff.json --json` performs centered finite
differences at a deterministic nonstationary probe geometry:

1. analytic gradient versus the derivative of energy;
2. analytic Hessian versus the derivative of gradient;
3. numerical Hessian symmetry.

`architect validate complete.zaff.json --xyzin molecule.xyzin --json` applies
the same audit to the physical local-SONIC runtime. Its default finite-
difference step is `5e-5 bohr`; the harmonic default remains `1e-4 bohr`.

The four frozen benchmark records (glycine, phenol, uracil and cyclohexanol)
must carry a passing `matrix.architect.derivative_validation.v1` result. The
test suite also runs a complete LINK → SENTINEL → LINK cycle with ARCHITECT as
the constructor/validator and ZAFF as the E/G/H backend.
