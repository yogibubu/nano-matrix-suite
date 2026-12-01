# ARCHITECT/ZAFF protocol coherence audit

## Audit boundary

The normative protocol, `matrix_architect.protocol`, the LCB26 enrichment
runner, the seed compiler, the ORACLE population contract, and the canonical
ARCHITECT manuscript were compared without changing code or scientific
parameters.

## Findings

### Blocking: enrichment artifact is incomplete

`tools/campaigns/run_lcb26_l0_population.py` stores raw CM5 and a complete Mayer matrix,
but an enrichment checkpoint is not a field build: ARCHITECT must derive the
no-H-bond baseline and response corrections later.  The runner now records
explicit Mayer sigma/pi/pi-pi components, synthon hashes and acceptance
diagnostics, while still marking primitive/B, overlap and E/G/H stages as
pending.  It therefore remains an electronic-enrichment checkpoint, not yet a
complete promotable protocol artifact.

### Blocking: manifest validation is weaker than the MUST contract

`ZaffProtocolManifest` checks schema and basic level dependencies, but does not
yet require non-empty CM5/Mayer provenance, monotonic level ordering,
explicit fixed/subtracted term masks, or the frozen-geometry hash and baseline
subtraction metadata required for targeted QM jobs.

### Blocking: manuscript level semantics diverge

The canonical manuscript calls Z0 a rigid field with stretch/bend terms
inactive and describes exactly three levels.  The normative protocol defines a
complete automatic `ZAFF-fast` seed (including stretches, bends and torsions),
diagnostic `ZAFF0`, `ZAFF1` and `ZAFF2`.  The correct reconciliation is to treat
`FAST_RIGID_TORSIONAL` as a runtime projection that freezes selected coordinates
of the complete ZAFF-fast field; it is not a separate incomplete
parameterization.

### Non-blocking consistency points

- Raw CM5 remains the source of truth and H-bond/X-bond depuration remains
  use-time derived; no code path currently overwrites raw values.
- Cross-library LCB25/LCB26 synthon interpolation is now guarded by an explicit
  mapping requirement.
- Ring functional forms and ring-basis contracts are unchanged by this audit.

## Required correction order

1. Strengthen manifest validation and targeted-QM metadata checks.
2. Extend enrichment artifacts with explicit protocol stage/status fields and
   derive available sigma/pi descriptors without overwriting raw observables.
3. Align the canonical manuscript with the four-state protocol and clarify the
   runtime rigid projection.
4. Only then optimize hot code paths and run the complete regression suite.
