# LINK–SENTINEL implementation specification, version 1

- Status: **frozen wire contract** (v1.0, 2026-07-13)
- Request schema: `matrix.link.sentinel.request.v1`
- Response schema: `matrix.link.sentinel.response.v1`
- Active-variable schema: `matrix.link.active_variables.v1`

## 1. Scope and ownership

SENTINEL (Symmetry-adapted Evolutionary Navigation Through Internal-coordinate
Nonlinear Energy Landscapes) is the sampling program that chooses the next
point or population on a potential-energy surface.  A strategy may be a
deterministic sequential scan, a genetic algorithm or a Monte Carlo chain.
This document defines their common interface to LINK; the strategy and its RNG
state remain in the SENTINEL configuration/checkpoint and do not alter the
frozen v1 wire envelope.

The ownership boundary is strict:

- SENTINEL owns point scheduling, scan order, population or chain
  initialization after the reference point, bounds, termination and all
  strategy-specific selection, crossover, mutation or Metropolis decisions;
- LINK owns the frozen active-variable contract, projection onto SONIC,
  nonlinear SONIC-to-Cartesian realization and validation of every exchange;
- LINK or SENTINEL may own the electronic calculation for each individual;
- LINK never repairs, clips, mutates or otherwise replaces a point selected by
  SENTINEL. An invalid point is a protocol error.

Version 1.0 is frozen. Fields may be added only in a backward-compatible v1.x
revision; a changed meaning, unit, state transition or required field needs a
new major schema. LINK temporarily accepts the pre-freeze response envelope
for existing local clients, but new SENTINEL implementations must emit the
full v1.0 envelope described here.

The interface is deliberately independent of the internal representation used
by the genetic code. A chromosome only has to be serialized as the ordered
real-valued vector declared by `variable_labels`.

Deterministic scans, SENTINEL populations and future fitted-PES acquisition are
the same `PES_EXPLORATION` workflow.  They must use the same symmetry policy:

- the SONIC contract is built transiently in `retained_group`, the minimum
  point group guaranteed for every point; its default is `C1`, so the usually
  higher or lower symmetry of the reference structure is not imposed on the
  path;
- ORACLE independently perceives the instantaneous point group of every
  realized geometry and projects that geometry onto the perceived group before
  E/G/H evaluation; this pointwise group is not used to rebuild or relabel the
  frozen SONIC variables;
- exocyclic scan torsions are always represented by one physical dihedral and
  are never combined into a local or global SALC, including when a non-C1
  `retained_group` was requested.

## 2. Invocation and transaction model

LINK invokes SENTINEL once per cycle using a command template:

```text
sentinel {request} {response}
```

The available substitutions are:

| Placeholder | Meaning |
|---|---|
| `{request}` | Absolute or working-directory-relative path to LINK's JSON request. |
| `{response}` | Path at which SENTINEL must atomically write its JSON response. |
| `{run_dir}` | Persistent root directory for the complete exploration. |
| `{cycle}` | Zero-based cycle number. |

SENTINEL must exit with status zero only after the response file has been
written completely. The recommended implementation writes a temporary file in
the same directory, flushes it, and renames it to `{response}`. Standard output
is diagnostic only and is not parsed.

Each cycle is retained under `cycle_NNNN/`; SENTINEL may keep its population,
random-number-generator and surrogate state under `{run_dir}/sentinel_state/`.
The implementation should be restartable from this state and should record the
random seed and genetic-operator settings.

Every transaction has an immutable `run_id`, a zero-based `cycle`, and a
globally unique `transaction_id`. A response must echo all three. LINK also
sends `coordinate_contract_sha256`, the SHA-256 digest of canonical compact
JSON with keys sorted. SENTINEL must bind persistent state to both `run_id` and
this digest. Replaying the same transaction must be idempotent: return the same
response or its atomically saved copy, never evolve the population twice.

LINK atomically stores `link_sentinel_checkpoint.json` after every completed
cycle. `--resume` restarts at the last uncommitted transaction. Invocation has
at-least-once semantics, so SENTINEL must use `transaction_id` for deduplication.

## 3. Active-variable contract

The user supplies a `matrix.link.active_variables.v1` JSON document. LINK
normalizes it and sends the normalized object unchanged in every request under
`coordinate_contract.active_variables`.

Every entry in `variables` has a unique `name` and `kind`:

| Kind | Required fields | Meaning |
|---|---|---|
| `sonic` | `coordinate` | Exact frozen SONIC coordinate. |
| `sonic_linear_combination` | `terms` | Linear combination of SONIC coordinates. |
| `normal_mode` | `mode` | One-based mode from the xyzin `#NORMAL_MODES` section. |
| `cartesian` | `vector` | `3N` Cartesian components per unit variable. |

Optional metadata such as `bounds`, `periodic`, `mutation_sigma`, `gene_type`
or user annotations is preserved for SENTINEL. LINK interprets the geometrical
fields, `reference_value`, `units`, `projection_rcond` and
`projection_tolerance`; genetic metadata belongs to SENTINEL.

LINK freezes the mapping

```text
delta_q_SONIC = sonic_from_variable_displacements @ delta_variables
```

at the reference geometry. The matrix has shape `n_sonic x n_variables` and
full column rank. All SONIC directions outside its image are frozen. SENTINEL
must preserve the order given by `variable_labels`; dictionary ordering or the
order of its own genes must never be used implicitly.

For a variable value vector `s`, its chromosome displacement is
`s - reference_values`. Bounds apply to absolute variable values unless the
user metadata explicitly states otherwise.

The immutable coordinate contract also contains:

```json
"pes_exploration": {
  "mode": "PES_EXPLORATION",
  "retained_group": "C1",
  "sonic_symmetry": "C1_UNSYMMETRIZED",
  "pointwise_oracle_symmetry": true,
  "pointwise_cartesian_symmetrization": true,
  "separate_exocyclic_torsions": true
}
```

Set `--retained-group GROUP` only when `GROUP` is a subgroup of the symmetry of
every intended point.  Omitting it is equivalent to `--retained-group C1`.
Independent genetic or Monte Carlo populations may set both pointwise flags to
`false` only with `retained_group: "C1"`. This fast policy deliberately skips
ORACLE symmetry perception and Cartesian projection for unrelated candidates;
the two flags must otherwise both remain `true`.

## 4. LINK request

The top-level request is:

```json
{
  "schema": "matrix.link.sentinel.request.v1",
  "protocol_version": "1.0",
  "sender": "LINK",
  "receiver": "SENTINEL",
  "run_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77",
  "transaction_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77:0004",
  "cycle": 4,
  "coordinate_contract_sha256": "64-lowercase-hex-digits",
  "coordinate_contract": {
    "pes_exploration": {
      "mode": "PES_EXPLORATION",
      "retained_group": "C1",
      "sonic_symmetry": "C1_UNSYMMETRIZED",
      "pointwise_oracle_symmetry": true,
      "pointwise_cartesian_symmetrization": true,
      "separate_exocyclic_torsions": true
    },
    "active_variables": {
      "schema": "matrix.link.active_variables.v1",
      "variable_labels": ["r_OH", "path"],
      "reference_values": [0.97, 0.0],
      "variables": [
        {"name": "r_OH", "kind": "sonic", "coordinate": "Stre0001"},
        {"name": "path", "kind": "normal_mode", "mode": 3}
      ],
      "sonic_labels": ["Stre0001", "Bend0002"],
      "sonic_from_variable_displacements": [[1.0, 0.2], [0.0, 0.8]],
      "projection_residuals": [0.0, 2.1e-12],
      "frozen_policy": "all SONIC directions outside the mapped active subspace"
    },
    "sonic": {
      "labels": ["Stre0001", "Bend0002"],
      "reference_values": [0.97, 1.82],
      "value_semantics": "absolute SONIC values",
      "displacement_semantics": "relative to the frozen reference contract"
    }
  },
  "units": {
    "cartesian_coordinates": "angstrom",
    "energy": "hartree",
    "cartesian_gradient": "hartree/bohr",
    "cartesian_hessian": "hartree/bohr^2",
    "sonic_gradient": "hartree/SONIC-unit",
    "sonic_hessian": "hartree/SONIC-unit^2"
  },
  "points": []
}
```

`coordinate_contract` is immutable for the run. SENTINEL must abort rather
than resume an old state if its labels, references or projection matrix differ.

### 4.1 Point record

Each member of `points` has this structure:

```json
{
  "point_id": "generation-3-individual-12",
  "status": "completed",
  "evaluation_owner": "link",
  "calculator_id": "link-default",
  "requested_properties": ["energy", "gradient"],
  "active_variables": {
    "labels": ["r_OH", "path"],
    "values": [1.03, -0.08],
    "displacements": [0.06, -0.08]
  },
  "sonic": {
    "labels": ["Stre0001", "Bend0002"],
    "values": [1.014, 1.756],
    "displacements": [0.044, -0.064]
  },
  "cartesian": {
    "atoms": ["O", "H", "H"],
    "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.014], [0.93, 0.0, -0.25]]
  },
  "point_symmetry": {
    "point_group": "Cs",
    "operation_count": 2,
    "projection_status": "NOT_REQUIRED_NUMERICAL_NOISE",
    "projection_max_displacement_angstrom": 0.0,
    "projection_rms_displacement_angstrom": 0.0
  },
  "properties": {
    "energy_hartree": -76.123,
    "cartesian_gradient_hartree_per_bohr": null,
    "cartesian_hessian_hartree_per_bohr2": null,
    "sonic_gradient_hartree": null,
    "sonic_hessian_hartree": null,
    "active_variable_gradient_hartree": null,
    "active_variable_hessian_hartree": null,
    "sonic_hessian_semantics": "linearized congruence; gradient-curvature term omitted"
  }
}
```

The values reported by LINK are the realized values after nonlinear
back-transformation, not merely the requested chromosome. SENTINEL should use
these realized values when updating its population or surrogate.
`point_symmetry` records the ORACLE group used for that individual electronic
calculation. It may change from point to point and is deliberately independent
of `coordinate_contract.pes_exploration.retained_group`.

All property keys are always present. A property that was not requested or is
not available is JSON `null`. The Cartesian Hessian is authoritative; projected
Hessians omit the gradient-weighted coordinate-curvature term away from a
stationary point.

## 5. SENTINEL response

The minimal continuing response is:

```json
{
  "schema": "matrix.link.sentinel.response.v1",
  "protocol_version": "1.0",
  "run_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77",
  "transaction_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77:0004",
  "cycle": 4,
  "status": "continue",
  "next_points": [
    {
      "point_id": "generation-4-individual-0",
      "labels": ["r_OH", "path"],
      "variable_values": [1.01, 0.04],
      "evaluation_owner": "link",
      "calculator_id": "link-default",
      "requested_properties": ["energy"]
    }
  ]
}
```

Requirements:

- `point_id` is nonempty and unique within the population. It should remain
  globally unique to simplify provenance and restart diagnostics;
- `labels`, when supplied, must equal `variable_labels` exactly and in order;
- exactly one of `variable_values` or `variable_displacements` should normally
  be supplied;
- `evaluation_owner` is `link` or `driver`;
- `calculator_id` identifies an advertised LINK-side calculator profile or a
  SENTINEL-side calculator for provenance. It is data, never a shell command;
- `requested_properties` is a subset of `energy`, `gradient`, `hessian`;
- every number must be finite;
- `next_points` may contain any positive population size supported by available
  resources; LINK evaluates independent LINK-owned points concurrently when
  `--batch-workers` is greater than one.

Advanced clients may return `sonic_values` or `sonic_displacements` instead.
LINK solves for the active-variable vector and rejects the point unless the
SONIC vector lies in the image of the frozen projection matrix.

To terminate normally:

```json
{
  "schema": "matrix.link.sentinel.response.v1",
  "protocol_version": "1.0",
  "run_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77",
  "transaction_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77:0004",
  "cycle": 4,
  "status": "complete",
  "next_points": []
}
```

## 6. Electronic-evaluation ownership

### 6.1 LINK-owned evaluation

For `evaluation_owner: "link"`, LINK realizes the geometry, invokes its backend
and sends the completed E/G/H record in the following cycle. SENTINEL only has
to consume the properties it requested. SENTINEL may select only a
`calculator_id` listed in `capabilities.link_calculators`; LINK configuration,
not the wire message, maps that identifier to SMITH or an electronic backend.
The CLI registers these profiles with repeatable `--calculator-command
ID=COMMAND` and `--calculator-profile ID=BACKEND` options.

### 6.2 SENTINEL-owned evaluation

For `evaluation_owner: "driver"`, the next LINK request contains the realized
Cartesian geometry and null properties. In the response to that same callback,
SENTINEL must provide a matching evaluation:

```json
{
  "schema": "matrix.link.sentinel.response.v1",
  "protocol_version": "1.0",
  "run_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77",
  "transaction_id": "c27d8f40-1ab8-48cc-90ac-00e350176f77:0004",
  "cycle": 4,
  "status": "complete",
  "evaluations": [
    {
      "point_id": "generation-4-individual-0",
      "status": "completed",
      "energy_hartree": -76.125,
      "cartesian_gradient_hartree_per_bohr": null,
      "cartesian_hessian_hartree_per_bohr2": null
    }
  ],
  "next_points": []
}
```

The evaluation must contain every requested property. Gradient length is `3N`;
Hessian shape is `3N x 3N`. SENTINEL may include `evaluations` and a newly
generated `next_points` population in the same response.

## 7. Required state machine

An adapter around an existing genetic code should implement this sequence:

```text
read request
validate schema, cycle and immutable coordinate contract
for every current point:
    if evaluation_owner == driver: calculate and attach requested E/G/H
    convert realized active_variables.values to the genetic chromosome
    update fitness, archive, diversity metrics and surrogate state
if termination criterion is satisfied:
    write status=complete, including any driver-owned evaluations
else:
    generate the next population by selection/crossover/mutation
    assign globally unique point_id values
    request only the electronic properties needed for that individual
    write status=continue with evaluations and next_points
atomically persist RNG and genetic state
```

Cycle zero contains the reference geometry. It is a valid evaluated individual,
not a header record, and may seed the initial population or fitness scale.

## 8. Errors and validation

SENTINEL can report a controlled failure with `status: "error"` and a nonempty
`errors` array. Every entry contains `code`, `message`, and Boolean
`retryable`; `point_id` is optional. `continue` requires a nonempty
`next_points`; `complete` forbids new points. Process timeout, nonzero exit and
malformed/missing response are recorded by LINK in `last_error.json`. Missing
requested E, G or H is an error; absence is represented by JSON `null`, never
by a fabricated zero.

SENTINEL must exit nonzero and must not create a successful response when:

- the request schema or immutable contract is unknown;
- a cycle is skipped or replayed inconsistently with saved state;
- labels, dimensions or units are incompatible with the genetic model;
- required properties for the chosen fitness are absent;
- its electronic calculator fails without producing a valid requested result;
- its saved state belongs to a different molecular/coordinate contract.

LINK treats a missing response, nonzero exit, malformed JSON, duplicate point
identifier, non-finite number, wrong derivative dimension, missing requested
property or out-of-subspace SONIC point as a fatal protocol error. Version 1
does not silently penalize malformed points; physical failure policies belong
in SENTINEL and must produce a valid finite fitness/evaluation record.

## 9. Minimal adapter skeleton

```python
import json
import os
from pathlib import Path
import sys

request_path, response_path = map(Path, sys.argv[1:3])
request = json.loads(request_path.read_text(encoding="utf-8"))
assert request["schema"] == "matrix.link.sentinel.request.v1"

contract = request["coordinate_contract"]["active_variables"]
labels = tuple(contract["variable_labels"])
reference = tuple(contract["reference_values"])

# load_ga_state(), update_population(request["points"]), and evolve() wrap the
# collaborator's existing genetic-algorithm code.
state = load_ga_state(request_path.parent.parent / "sentinel_state")
evaluations = evaluate_driver_owned_points(request["points"], state)
update_population(state, request["points"], labels)

if converged(state):
    response = {
        "schema": "matrix.link.sentinel.response.v1",
        "protocol_version": "1.0",
        "run_id": request["run_id"],
        "transaction_id": request["transaction_id"],
        "cycle": request["cycle"],
        "status": "complete",
        "evaluations": evaluations,
        "next_points": [],
    }
else:
    chromosomes = evolve(state)
    response = {
        "schema": "matrix.link.sentinel.response.v1",
        "protocol_version": "1.0",
        "run_id": request["run_id"],
        "transaction_id": request["transaction_id"],
        "cycle": request["cycle"],
        "status": "continue",
        "evaluations": evaluations,
        "next_points": [
            {
                "point_id": f"generation-{state.generation}-individual-{i}",
                "labels": list(labels),
                "variable_values": list(chromosome),
                "evaluation_owner": "link",
                "requested_properties": ["energy"],
            }
            for i, chromosome in enumerate(chromosomes)
        ],
    }

save_ga_state(state)
temporary = response_path.with_suffix(response_path.suffix + ".tmp")
temporary.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, response_path)
```

## 10. Conformance checklist

Before integration, the SENTINEL adapter must pass these cases:

1. consume the cycle-zero reference and return a two-member population;
2. preserve variable-label order and use realized rather than requested values;
3. restart reproducibly with the same random seed and saved generation;
4. request energy only, then energy plus gradient for selected individuals;
5. process a multi-point LINK-owned population;
6. process a driver-owned point and return correctly dimensioned E/G/H;
7. reject a changed projection matrix or reference vector on restart;
8. return `complete` with no new population at a deterministic stopping point;
9. fail cleanly for malformed JSON, duplicate identifiers and non-finite genes;
10. reproduce a fixed one-dimensional scan using the same protocol before the
    genetic operators are enabled.

The bundled `batch_sonic_scan_driver.py` is the protocol smoke test for item 10.
It is not an implementation of the SENTINEL genetic algorithm.

Machine-readable JSON Schemas for the active-variable input, LINK request and
SENTINEL response are stored beside this document under `schemas/`.
An executable protocol adapter template is provided at
`packages/matrix-link/examples/external_driver/sentinel_adapter_template.py`;
its documented hook functions can wrap the collaborator's existing genetic
code without moving genetic decisions into LINK.

The dependency-free collaborator kit is in `tools/link_sentinel_v1/`. Its
`mock_link.py`, `mock_sentinel.py` and `protocol_validator.py` exercise
one-dimensional and multidimensional scans, partial motion, batch populations,
driver-owned evaluation and restart without importing MATRIX internals.
