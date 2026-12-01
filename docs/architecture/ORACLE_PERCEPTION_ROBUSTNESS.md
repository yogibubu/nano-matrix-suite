# ORACLE perception robustness and frozen SMITH handoff

## Scope and ownership

ORACLE is the sole semantic owner of primary topology, fragments, rings,
atomic and ligand equivalence, local pseudosymmetry, molecular
quasi-symmetry, structural sites, multicentre domains, auxiliary contacts and
the primitive candidates supplied to SMITH. `matrix-chem` contains only the
shared immutable transport records and numerical kernels. Production SMITH
consumes a complete `matrix.oracle_sonic_contract.v2`; it validates coverage
and provenance but does not perceive, repair or supplement chemistry.

The old `matrix.oracle_sonic_contract.v1` remains readable. Migration to v2 is
deterministic and explicitly marks that no missing local chemistry was
reconstructed. Such an artifact is useful for archival reading, but strict
SONIC construction rejects it and asks ORACLE to rebuild the contract.

## Uncertainty models

`PerceptionNoiseModel` distinguishes:

- `NUMERICAL` geometric uncertainty, represented by a Cartesian bound, sigma,
  or documented covariance in Å;
- `THERMAL` uncertainty, accepted only as a physical Cartesian covariance with
  temperature, method, basis, covariance origin and external-mode treatment;
- a real structural change, identified by a change in topology, fragments,
  coordination, rings, multicentre domains or other critical state identity.

An arbitrary isotropic displacement is never labelled thermal. Default
perturbations are symmetric deterministic sigma points. Global translations
and rotations are projected out, constraints and frozen atoms are respected,
and the input geometry is not mutated. A seeded pseudorandom scheme is
available only with a serialized seed.

## Single-geometry audit

`audit_perception_robustness` reruns the complete ORACLE perception state on a
declared deterministic ensemble. It compares canonical chemical identities,
not object ordering or floating-point records. Each `DecisionRobustness`
contains the accepted and competing classes, raw and normalized scores,
signed margin, stability fraction, worst perturbation, fallback, thresholds,
provider and provider version. The possible outcomes are `ROBUST`,
`AMBIGUOUS`, `REQUIRES_DECISION`, `TOPOLOGY_TRANSITION`, and `FAILED` with a
diagnostic certificate.

Quasi-symmetry is never promoted silently. If strict and proposed symmetry
differ, the caller must explicitly choose `PROJECT` or `RETAIN`. An audit can
certify the proposal but cannot make that choice.

```python
from matrix_chem import PerceptionNoiseModel, PerceptionNoiseSettings
from matrix_oracle import audit_perception_robustness

settings = PerceptionNoiseSettings(
    PerceptionNoiseModel(
        category="NUMERICAL",
        representation="BOUND",
        natoms=len(numbers),
        amplitude_angstrom=1.0e-4,
    ),
    perturbation_count=8,
)
audit = audit_perception_robustness(
    numbers,
    coordinates_angstrom,
    settings,
    symmetry_decision="RETAIN",
    parallel_workers=1,
)
```

Independent samples can run in separate processes. Result ordering remains
canonical, and the report records ordinary single-geometry and ensemble costs
separately. Atomic symbols and masses are cached; graph and local identities
reuse the common MATRIX kernels.

## Temporal persistence and handoff

`PerceptionTracker` integrates evidence, not filtered Cartesian coordinates.
Every family has distinct entry and exit thresholds, explicit initial state,
separate persistence windows and a reasoned transition event. Contact
confidence, normalized van der Waals distance, directional score and the
legacy single-geometry `persistence` score remain separate fields.

`PerceptionWorkflow` implements the explicit exploration-to-exploitation
state machine:

1. Exploration uses `C1` or a group explicitly declared as conserved. Higher
   instantaneous groups are diagnostic only.
2. A basin is proposed after its complete semantic identity and robust audit
   remain stable for the handoff window.
3. The caller accepts the basin and chooses `PROJECT` or `RETAIN`; ORACLE then
   creates one immutable `FrozenPerceptionHandoff`.
4. Exploitation keeps that contract unchanged. A transient incompatibility
   does not stop it; a persistent critical change emits
   `STOP_ON_TOPOLOGY_CHANGE` and requires an explicit return to exploration.

## Threshold policy

`chemical_perception_policy_manifest()` returns the versioned chemical policy
and its SHA-256 fingerprint. Distances use chemically qualified covalent or
van der Waals normalization as appropriate. Hydrogen, dative, tetrel,
pnictogen, chalcogen and halogen contacts have separate family policies.
Entry and exit thresholds are distinct. Local equivalence also requires the
frozen graph/environment context and records ZEFF, radial, template-RMS,
template-margin and angle-class thresholds.

Primary shared-hydride domains such as B–H–B, Al–H–Al and Al–H–B are primary
multicentre hyperedges. They never enter the van der Waals pseudobond path.
Numerical rank tolerances remain owned by SMITH and are not part of ORACLE's
chemical threshold policy.

## Contract and reports

The v2 `OracleSonicContract` can carry:

- frozen local domains and their best/competitor template evidence;
- `PerceptionNoiseAudit`;
- immutable `PerceptionHistory` and its fingerprint;
- `FrozenPerceptionHandoff`;
- the chemical-policy SHA-256 fingerprint.

`write_perception_robustness_report` writes canonical JSON with a validated
fingerprint. `write_perception_decision_csv` writes the decision table.
`attach_perception_robustness` returns a new contract and never mutates the
source object. SMITH's production loader rejects incomplete local-domain
coverage and absent policy provenance rather than reconstructing chemistry.

## Versioned manuscript dataset

Regenerate the paired artifact with:

```bash
python tools/build/generate_oracle_perception_robustness_dataset.py
```

The committed outputs are:

- `packages/matrix-oracle/src/matrix_oracle/data/robustness/perception_robustness_v1.json`;
- `packages/matrix-oracle/src/matrix_oracle/data/robustness/perception_robustness_v1.csv`.

They contain positive and negative controls at explicit geometric-noise
amplitudes, recovery and false-decision rates, flip rates with and without
hysteresis, handoff delay, margins, hashes, runtimes and sample counts. Runtime
is measured and therefore excluded from the semantic dataset fingerprint. No
temperature field is populated without a physical covariance.

The only manuscript-level conclusion authorized by this dataset is:

> ORACLE filtra e certifica la percezione in presenza di rumore e congela uno
> stato auditable; SONIC preserva rango e simmetria per quello stato.

It does not establish general continuity on reactive potential-energy
surfaces or universal transferability of thresholds.

## Defaults, assumptions and residual limits

- The default robustness threshold is a 0.95 stability fraction.
- Default audit sampling uses 16 symmetric sigma points; the versioned dataset
  uses eight and records that choice.
- Contact hysteresis defaults to three entry and three exit frames;
  quasi-symmetry defaults to four and four.
- A scalar bound or sigma describes geometry/numerics only. Thermal analysis
  requires a caller-supplied physically documented covariance.
- The deterministic ensemble diagnoses local stability; it does not replace
  trajectory sampling or a kinetic model.
- Legacy direct SMITH builders remain compatibility readers for historical
  inputs. The ORACLE-contract production path is strict and performs no
  chemistry perception.
- Ensemble cost scales with sample count and can be process-parallel. Ordinary
  perception and ensemble runtime are both reported because wall-clock timing
  is host dependent.
