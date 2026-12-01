# nano-Matrix tool names and roles

This note keeps the nano-Matrix public tool names, acronyms and scientific ownership
separate. New modules should have a MATRIX-themed name only when the name can
also be read as a useful acronym and does not hide the computational contract.

For the standard order in which these tools are used together, see
`MATRIX_TOOL_WORKFLOW.md`.

## Framework and orchestration

| Name | Expansion | Role | Package / command |
| --- | --- | --- | --- |
| MATRIX | Molecular Analysis Toolkit for Reusable Integrated eXperiments | Framework and package family. Owns shared state, package boundaries and command conventions. | `matrix-*`, `matrix` |
| nano-Matrix | Public project name | Integrated molecular-modeling suite. Stable `matrix-*` names remain compatibility identifiers. | `matrix-*`, `matrix` |
| KEYMAKER | Public orchestrator name, not a scientific kernel acronym | Conversational and menu-driven interface. Routes workflows and displays shared state, but does not own scientific parsers or kernels. | `matrix-gui`, `matrix gui` |

## Core molecular state

| Name | Expansion | Role | Package / command |
| --- | --- | --- | --- |
| ORACLE import | Functional role, no separate public acronym | Imports external structures, QM outputs, Z-matrices, SMILES/RDKit and local databases into normalized `xyzin` state, then invokes ORACLE perception when needed. The current command `matrix link preprocess` is a compatibility name, not the scientific LINK module. | `matrix-link` legacy package, `matrix link preprocess ...`, `matrix babel ...` |
| ORACLE perception | Operator for Recognition, Atom-typing and Continuous Local Equivalence | Performs continuous molecular perception and freezes topology, rings, symmetry, atom equivalence, synthons, redundant primitive coordinates and their Wilson B contract. It stops before force-field construction. | `matrix-chem`, `matrix-oracle`, ORACLE window |
| SMITH | Symmetry-Mapped Internal-coordinate Template Handler | Consumes ORACLE primitives and builds frozen ESALC contracts: special/composite families, non-redundant rows, symmetry labels, SYCART and Gaussian-readable exports. | `matrix-smith`, `matrix smith ...`; compatibility alias `matrix gicforge ...` |
| ESALC | Existing public coordinate name | Symmetry-adapted coordinates used by TRINITY. ESALC-I denotes internal coordinates and ESALC-C their Cartesian counterpart. | `#GIC`, `#SYCART`; legacy stored contracts may say SONIC |
| TANK | Topology-Aware Nano-fragment Kernel | ORACLE-owned LCB26 donor search, CM5/Mayer proposal transfer and geometry assembly. L2-family geometries are preferred; L1 geometry-only records are a declared fallback. | `matrix-oracle` TANK API; legacy `matrix-fragments` remains only for `#FRAGMENTS` compatibility |

## Structure and spectroscopy tools

| Name | Expansion | Role | Package / command |
| --- | --- | --- | --- |
| MORPHEUS / SEFit | SEFit = semi-experimental fit; MORPHEUS is the public tool name | Semi-experimental equilibrium-geometry refinement from isotopologue/rotational data, frozen GIC or SYCART coordinates, constraints and diagnostics. | `matrix-morpheus`, `matrix semiexp ...` |
| TRINITY | Torsional and Rovibrational Internal-coordinate Network for Integrated Theoretical spectroscopY | ESALC-consuming vibrational and force-field layer. Includes harmonic GF/PED, curvature improvement, large-amplitude DVR handoff and VPT2/VCI. | `matrix-gf`, `matrix-dvr`, `matrix-vpt2-vci` |
| SENTINEL | Symmetry-adapted Evolutionary Navigation Through Internal-coordinate Nonlinear Energy Landscapes | Selects PES points using sequential scans, genetic populations or Monte Carlo chains. | `matrix-sentinel`, `matrix sentinel run ...` |
| SERAPH | Solvent Environment Reconstruction by Adaptive Placement and Handoff | Prepares finite solid surfaces/interfaces and audited adsorption/diffusion handoffs. Solvent cavities, density compensation/equilibration, energies and clustering remain owned by ARCHITECT, SENTINEL/MIFUNE, ZAFF/LINK and CYPHER. | `matrix-seraph`, `matrix-seraph ...`; guided by KEYMAKER |
| RAMA | Reaction-path Analysis and Mapping Architecture | Maps ensembles of existing minima to candidate reaction paths. Reuses per-minimum SMITH ESALC definitions through a coherent union, SENTINEL genetic selection, LINK TS/IRC validation and CYPHER clustering. | `matrix-rama`, `matrix-rama ...` |
| CYPHER | Clustering and dYnamical PHase-space Ensemble Reduction | Shared, topology-agnostic trajectory-analysis and ensemble-reduction service. Provides scalable spatial observables, continuous descriptors and subset/expand/merge clustering to every MATRIX tool. | `matrix-cypher`, `matrix-cypher ...`, `matrix_cypher` |
| LINK | Level-aware Internal-coordinate Network for Kinetics and optimization | ESALC-consuming electronic-structure layer for minimum, constrained and transition-state optimization, Cartesian realization and E/G/H evaluation. | `matrix-link`, `matrix link ...` |
| ARCHITECT | Automated Refinement of Charges, Hessians, Internal coordinates, Torsions, Equilibria, and Coupled Terms | Constructs and parameterizes hybrid PIC/ESALC force fields from accuracy-ladder QM data, validates them and writes immutable ZAFF artifacts and library entries. It is not a potential backend. | `matrix-architect`, `architect ...` |
| ZAFF | Zoomable Asymptotically-Correct Force Field | Resident force-field family and analytic E/G/H runtime. “Zoomable” denotes a controlled path from compact transferable classes to molecule-specific resolution in typing, couplings, PIC/ESALC representation and accuracy, with every level tested against common Cartesian observables. | `matrix-zaff`, `--backend zaff --force-field ...`, `matrix.zaff.force_field.v1`, `*.zaff.json` |
| GF / PED | Wilson GF / potential-energy distribution | Harmonic TRINITY module in internal coordinates from frozen ESALC definitions and Cartesian Hessians. | `matrix-gf`, `matrix gf ...` |
| LOCK | Large-amplitude and Overall-rotation Coupled Kinetics | Native rovibrational engine. Couples one or two DVR large-amplitude coordinates to overall rotation and owns rotational spectra, Watson centrifugal distortion, Coriolis/q-cent integration and coupled-state assignments. | `matrix-rovib`, `matrix lock ...`; compatibility alias `matrix rovib ...` |
| THERMO | Thermochemistry | Thermochemical functions from normalized molecular, rotational and vibrational state. | `matrix-thermo`, `matrix thermo ...` |
| DVR | Discrete variable representation | TRINITY large-amplitude module. Converts scan/grid data into DVR levels and wavefunctions. | `matrix-dvr`, `matrix dvr ...` |
| VPT2 / VCI | Vibrational perturbation theory / vibrational configuration interaction | TRINITY anharmonic module from normalized QFF data. | `matrix-vpt2-vci`, `matrix vpt2-vci ...` |

## Reaction kinetics: BANE

See [BANE.md](BANE.md) for commands, desktop integration and input conventions.

BANE means **Barrierless and Activated Network Evaluation**. The three public
branches share the existing `matrix-kinetics` implementation and molecular
statistics; the names do not create separate scientific kernels.

| Name | Role | Existing interface |
| --- | --- | --- |
| BANE-A (activated) | Activated reactions, SCT--SCTST and reaction-path tunnelling | `matrix bane A REQUEST OUTPUT` |
| BANE-B (barrierless) | Automatic attachment domains and variational capture fluxes | `matrix bane B REQUEST OUTPUT` |
| BANE-N (network) | Energy- and angular-momentum-resolved master equations | `matrix bane N REQUEST OUTPUT` |

## QM adapters and execution

| Name | Expansion | Role | Package / command |
| --- | --- | --- | --- |
| QM adapters | Functional group name | Program-specific adapters for Gaussian, Molpro, MRCC and ORCA. They parse/promote external outputs into shared MATRIX sections. | `matrix-gaussian`, `matrix-molpro`, `matrix-mrcc`, `matrix-orca` |
| Engines | Functional group name | Discovery, build checks and launch wrappers for Fortran or vendored computational backends. | `matrix-engines` |

## Pending TRINITY branches

Current decision:

- DVR already provides the general route for one-dimensional and
  low-dimensional scan/grid surfaces.
- SENTINEL owns point selection for multidimensional PES/property acquisition;
  TRINITY owns molecular vibrational QFF/property-field fitting and export.
  ARCHITECT remains the owner of general transferable ZAFF fields.
- VPT2/VCI already owns QFF-based anharmonic solvers.
- MORPHEUS owns semi-experimental structure refinement.
- The external energy/gradient optimizer belongs under LINK because it consumes
  the same ESALC active spaces and B matrices but calls electronic-structure
  engines rather than performing vibrational analysis.
The useful lesson from SURVIBTM is the separation between point selection,
coordinate realization, fitted/analytic representation and downstream
vibrational analysis. SENTINEL, LINK and TRINITY now own those stages
respectively.
