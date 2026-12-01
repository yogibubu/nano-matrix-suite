# LINK–SENTINEL protocol for PES exploration

## Purpose

**SENTINEL** means **Symmetry-adapted Evolutionary Navigation Through
Internal-coordinate Nonlinear Energy Landscapes**. It is the genetic-algorithm
component that explores a potential-energy surface and selects populations of
new points. LINK never chooses a step in this mode. It only:

1. accepts one or more points in the declared active variables;
2. projects non-SONIC variables into the frozen SONIC space;
3. performs the hybrid SONIC-to-Cartesian back-transformation: finite rigid
   predictors for acyclic torsions and fragment poses, continuation for
   rings/inversions/mixed soft coordinates, and a damped hard-coordinate
   corrector constrained to the null space of protected soft rows;
4. obtains the requested energy, Cartesian gradient and Cartesian Hessian;
5. projects available derivatives onto SONIC and the active variables;
6. sends complete records to SENTINEL and accepts its next population.

The same protocol can be implemented by a deterministic scan, another
optimizer, a string/NEB-like method, adaptive sampling or a PES builder.  These
are all the same `PES_EXPLORATION` mode: they share one coordinate, symmetry
and point-evaluation policy rather than being separate special cases.

Collaborators implementing the genetic program should use the normative
[`LINK–SENTINEL implementation specification`](../specifications/link_sentinel_protocol_v1.md),
including its state machine, adapter skeleton, JSON Schemas and conformance
checklist. This manual describes the user-facing workflow.

The v1.0 wire contract was frozen on 2026-07-13. New adapters must echo
`run_id`, `transaction_id` and `cycle`, and bind restart state to the immutable
coordinate-contract SHA-256 digest.

## Command

```bash
matrix link driver-run molecule.xyzin \
  --run-dir link-sentinel-run \
  --retained-group C1 \
  --variables active_variables.json \
  --driver-command "python sentinel.py {request} {response}" \
  --engine-command "python qm_wrapper.py {xyz} {result} {index} {properties}" \
  --calculator-command "smith-fast=python smith_wrapper.py {xyz} {result} {index} {properties}" \
  --calculator-profile "orca-reference=orca" \
  --initial-evaluation-owner link \
  --property energy --property gradient
```

SENTINEL command supports `{request}`, `{response}`, `{run_dir}` and `{cycle}`.
Use `--resume` only with an existing incomplete run directory; a new run refuses
to overwrite a checkpoint. Each callback has at-least-once semantics and must
therefore be idempotent by `transaction_id`.
A LINK-owned electronic-structure command supports `{xyz}`, `{result}`, `{index}`,
`{workdir}`, `{tag}` and `{properties}`. The last placeholder is a comma-separated
request such as `energy,gradient,hessian`. Gaussian, ORCA, Molpro, MRCC and CFOUR
adapters can be selected with `--backend` instead of `--engine-command`.
Repeat `--calculator-command ID=COMMAND` or `--calculator-profile ID=BACKEND`
to advertise additional authorized profiles. SENTINEL selects one through
`calculator_id`; an arbitrary command received from SENTINEL is never executed.

`--retained-group` is the minimum symmetry common to the complete path or
population, not the point group of the starting structure.  It defaults to
`C1`. LINK builds a transient scan-safe SONIC contract in that group, leaving
the publication/optimization `#GIC` contract untouched.  Exocyclic torsions
are always single physical dihedrals and are never combined, even for a
non-C1 retained group.  After every SONIC-to-Cartesian realization ORACLE
redetermines the instantaneous point group and symmetrizes that individual
geometry before the electronic calculation.  The resulting point group may
vary across a scan and never changes the frozen SONIC labels.

## Active-variable input

Partial LINK optimizations and LINK–SENTINEL runs use the same JSON input,
whose schema is `matrix.link.active_variables.v1`:

```json
{
  "schema": "matrix.link.active_variables.v1",
  "projection_rcond": 1e-8,
  "projection_tolerance": 1e-5,
  "variables": [
    {
      "name": "r1",
      "kind": "sonic",
      "coordinate": "Stre0001",
      "bounds": [0.8, 1.4],
      "units": "angstrom"
    },
    {
      "name": "path",
      "kind": "normal_mode",
      "mode": 3,
      "bounds": [-0.4, 0.4],
      "units": "angstrom"
    }
  ]
}
```

Supported variable kinds are:

- `sonic`: one frozen SONIC label/name/index, used exactly;
- `sonic_linear_combination`: a `terms` list containing `coordinate` and
  `coefficient`;
- `normal_mode`: a 1-based mode stored in `#NORMAL_MODES`;
- `cartesian`: an explicit `3N`-component `vector` giving Cartesian change per
  unit variable.

For non-SONIC variables LINK freezes the reference SONIC tangent matrix and
computes the least-squares projection

\[
 \Delta q_{\mathrm{SONIC}} = P\,\Delta s,
 \qquad P=D_{xq}^{+}D_{xs},
\]

where `s` denotes the user/SENTINEL variables. LINK rejects a definition if its
relative Cartesian projection residual exceeds `projection_tolerance`, or if
the projected variables are linearly dependent. All SONIC directions outside
the image of `P` remain frozen. Thus the same file defines a partial LINK
optimization:

```bash
matrix link optimize molecule.xyzin \
  --run-dir partial-opt --variables active_variables.json \
  --backend gaussian --route "#p B3LYP/6-31G(d) Force"
```

For a fixed ellipsoidal non-periodic boundary, Keymaker can add the analytic
ASC reaction field to the same vacuum optimization by adding
`%EllipsoidalCPCM=/path/to/ellipsoidal_cpcm.json` to the LINK input deck. LINK
then constructs the standard signed composite surface
`E = E_vacuum + E_ellipsoidal-ASC`: the Gaussian/GDV term remains the vacuum
electronic-structure calculation and the second term is evaluated in-process
by `matrix_zaff.EllipsoidalASCReactionField`. The JSON supplies the cavity
centre, semiaxes, orientation, dielectric, spectral degree, and one charge
(or Gaussian-charge exponent) per atom. This is a general backend addition,
not a molecule-specific optimizer patch.

`bounds` and other genetic-algorithm metadata are preserved in the contract
sent to SENTINEL. LINK owns the geometrical mapping; SENTINEL owns population
generation and enforcement of its bounds and genetic policy.

## Request from LINK to SENTINEL

Each cycle writes `cycle_NNNN/request.json` with schema
`matrix.link.sentinel.request.v1`, `sender: "LINK"` and
`receiver: "SENTINEL"`. The immutable `coordinate_contract` contains:

- normalized active-variable definitions and reference values;
- underlying SONIC labels and reference values;
- `sonic_from_variable_displacements`, the explicit matrix implementing
  `delta_q_SONIC = P @ delta_variables`;
- projection residuals and the frozen-space policy.
- the common `retained_group` (default `C1`), pointwise ORACLE projection
  policy and mandatory separation of exocyclic torsions.

Every point contains:

- active-variable labels, absolute values and displacements;
- underlying SONIC labels, absolute values and displacements;
- atoms and realized Cartesian coordinates in angstrom;
- the instantaneous ORACLE point group and Cartesian projection diagnostics;
- energy in hartree, or JSON `null`;
- Cartesian gradient in hartree/bohr, or JSON `null`;
- Cartesian Hessian in hartree/bohr squared, or JSON `null`;
- gradients and Hessians projected onto SONIC and the active variables.
- `execution`, recording backend, device, precision, CPU validation and any
  automatic fallback used for the point.

Fields are never omitted. The projected Hessians are marked as linearized
congruence transformations: away from a stationary point they omit the
gradient-weighted second derivatives of curvilinear coordinates. The full
Cartesian Hessian remains authoritative.

## Response from SENTINEL to LINK

SENTINEL writes schema `matrix.link.sentinel.response.v1`:

```json
{
  "schema": "matrix.link.sentinel.response.v1",
  "protocol_version": "1.0",
  "run_id": "example-run",
  "transaction_id": "example-run:0004",
  "cycle": 4,
  "status": "continue",
  "next_points": [
    {
      "point_id": "generation-4-individual-17",
      "labels": ["r1", "path"],
      "variable_values": [0.98, 0.12],
      "evaluation_owner": "link",
      "calculator_id": "link-default",
      "requested_properties": ["energy", "gradient"]
    }
  ]
}
```

`next_points` may contain an arbitrary population. LINK evaluates it with
`--batch-workers N`. SENTINEL normally returns `variable_values` or
`variable_displacements`. It may instead return a full `sonic_values` or
`sonic_displacements` vector; LINK accepts it only if it lies in the active
subspace defined by `P`. Labels, dimensions, finiteness and subspace membership
are validated before any electronic calculation.

When a homogeneous population requests the ARCHITECT calculator, LINK sends
the complete block to the ZAFF batch runtime.  `MATRIX_DEVICE=auto` may select
CUDA or Apple MPS for sufficiently large energy/gradient batches.  Hessian
requests and failed mixed-precision validation remain on the CPU `float64`
reference path.  This dispatch is internal to LINK and does not change the
protocol or the order and identifiers of SENTINEL points.

For `evaluation_owner: "driver"`, LINK first sends the realized Cartesian
geometry with null properties. SENTINEL, or a calculator orchestrated by it,
returns the requested calculation in `evaluations`:

```json
{
  "schema": "matrix.link.sentinel.response.v1",
  "protocol_version": "1.0",
  "run_id": "example-run",
  "transaction_id": "example-run:0004",
  "cycle": 4,
  "status": "complete",
  "evaluations": [
    {
      "point_id": "generation-4-individual-17",
      "energy_hartree": -76.123,
      "cartesian_gradient_hartree_per_bohr": [0.0, 0.0, 0.0],
      "cartesian_hessian_hartree_per_bohr2": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }
  ],
  "next_points": []
}
```

Gradient and Hessian dimensions must be `3N` and `3N x 3N`. LINK validates all
properties requested for each individual. A completed run returns
`"status": "complete"` and may omit `next_points`.

## Batch scan example

The bundled minimal SENTINEL-style example requests a complete scan population
in one callback:

```bash
matrix link driver-run molecule.xyzin \
  --run-dir scan --variables active_variables.json \
  --driver-command "python packages/matrix-link/examples/external_driver/batch_sonic_scan_driver.py {request} {response} --coordinate r1 --offset -0.05 --offset 0.0 --offset 0.05 --property energy --property gradient" \
  --backend gaussian --route "#p B3LYP/6-31G(d) Force" \
  --batch-workers 3
```

## Ownership boundary

SMITH supplies and freezes the SONIC coordinate contract and may prepare the
electronic-structure request. LINK owns projection into SONIC, nonlinear
back-transformation, backend calls and validation of the exchange. With
`evaluation_owner: "driver"`, SENTINEL owns the electronic calculation as
well. Only SENTINEL selects the next population; LINK never alters a proposed
point except for the declared projection and nonlinear realization.

All exchanges are retained in `external_driver_trace.jsonl`; every cycle also
keeps its original `request.json`, `response.json` and merged
`completed_exchange.json`.
