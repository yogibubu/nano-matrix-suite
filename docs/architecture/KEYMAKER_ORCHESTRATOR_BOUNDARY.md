# KEYMAKER orchestrator boundary

KEYMAKER is being reduced to a presentation-neutral orchestrator. Its allowed
responsibilities are request construction, capability qualification, path/tool
selection, process supervision, checkpoint transport, provenance and report
assembly.

It must not implement or import scientific kernels directly. In particular,
the following responsibilities belong to owner packages:

| Responsibility | Owner |
|---|---|
| GA/MC proposals, acceptance and sampling state | SENTINEL |
| discrete Wang–Landau sampling of integer quantum states and DOS | SENTINEL |
| MD, BAOAB/Verlet, r-RESPA, NPT and trajectory state | MIFUNE |
| MD force requests on a composite surface | MIFUNE adapter → LINK evaluator |
| resident GFN2-XTB electronic energy and derivatives | GFN2Calculator |
| composite potential evaluation and geometry optimization | LINK |
| ZAFF force-field fitting and serialization | ARCHITECT |
| SONIC anharmonic field, HDCPT2 and vibrational thermochemistry | TRINITY |
| topology, ring and coordinate algorithms | CHEM/SMITH/SWITCH |
| ensemble diagnostics and clustering | CYPHER/SENTINEL |

## Canonical implementation boundary

`matrix_gui.simulation_owner_dispatch` is the stable process boundary. All
scientific workflow, bridge, geometry, ring, motion and validation
implementations live only under `matrix_gui.owner_engines`; duplicate GUI-path
modules are not retained. Request and checkpoint schemas remain versioned and
are validated at this boundary.

Presentation code must not add direct scientific kernels. It calls a versioned
request or adapter contract and lets the dispatch layer load the selected owner.
For composite MD, the MIFUNE owner factory is
`matrix_mifune.link_composite:link_composite_factory`; it constructs LINK's
resident GFN2-XTB + Delta(ZAFF) session from the force-field artifact and
uses the active immutable fit protocol by default.

## Acceptance criteria

The boundary remains qualified when:

1. `matrix-gui` can install without scientific owner packages except the
   explicit runtime adapter extra;
2. GUI imports contain no NumPy/SciPy or owner-kernel imports;
3. every scientific operation is launched through an owner command/API;
4. NPT/MC/MD checkpoint and provenance fixtures remain schema compatible.
