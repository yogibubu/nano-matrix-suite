# LINK-SENTINEL v1 collaborator kit

This directory is a standalone conformance kit for implementing SENTINEL. Its
mock contains no genetic or Monte Carlo algorithm and does not import MATRIX
internals.  Production sequential, genetic and Monte Carlo strategies live in
`packages/matrix-sentinel`.

The boundary is fixed: SENTINEL selects one or more next points; LINK owns the
active-variable projection, SONIC-to-Cartesian realization, validation,
checkpoint and orchestration. A SENTINEL-owned calculator is requested with
`evaluation_owner: "driver"`; a LINK/SMITH-managed calculator uses
`evaluation_owner: "link"` and a `calculator_id` advertised by LINK. SENTINEL
must never send an executable command through the protocol.

Sequential scans, genetic and Monte Carlo exploration, and fitted-PES
acquisition all use the same
`PES_EXPLORATION` contract. The immutable request declares `retained_group`
(default `C1`), requires separate one-dihedral exocyclic torsions, and records
the independently perceived ORACLE point group of every Cartesian individual
under `point_symmetry`. SENTINEL must not infer the SONIC symmetry from that
pointwise group or change coordinate labels during a run.

Run the deterministic conformance cycle from the MATRIX repository root:

```bash
python tools/link_sentinel_v1/mock_link.py \
  --run-dir /tmp/link-sentinel-conformance \
  --sentinel-command "python tools/link_sentinel_v1/mock_sentinel.py {request} {response} --mode scan-2d"
```

Validate individual messages without installing dependencies:

```bash
python tools/link_sentinel_v1/protocol_validator.py request request.json
python tools/link_sentinel_v1/protocol_validator.py response response.json --request request.json
```

Deterministic mock modes are `scan-1d`, `scan-2d`, `partial`, `batch` and
`restart`. Add `--driver-owned` to exercise SENTINEL-managed electronic
evaluation. Add `--fail-once` to test the LINK restart path.

The normative specification is
`docs/specifications/link_sentinel_protocol_v1.md`; authoritative JSON Schemas
are in `docs/specifications/schemas/`. Copy those three schemas with this
directory when distributing the kit outside the MATRIX repository.

To produce a self-contained directory containing this kit, the normative
specification, all three schemas and example JSON files:

```bash
python tools/link_sentinel_v1/make_bundle.py /tmp/link-sentinel-v1-kit
```
