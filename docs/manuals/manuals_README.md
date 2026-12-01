# MATRIX Manuals

This directory contains the user-facing manuals for the current MATRIX
workflows.

| Manual | Use it for | Main files |
| --- | --- | --- |
| ORACLE Manual | Installation, continuous perception, topology/symmetry, synthons, redundant PIC/B, reports, batch execution, primitive-space structural improvement and downstream ownership. | `oracle_manual.tex`, `oracle_manual.pdf` |
| MATRIX First Release Manual | Operational guide for all implemented first-release tools, shared xyzin contracts, release boundary and next-release exclusions. | `matrix_first_release_manual.tex`, `matrix_first_release_manual.pdf` |
| MORPHEUS Manual | Single-structure semiexperimental refinement, constraints, predicates, parameter classes, active coordinate models and fit diagnostics. | `morpheus_manual.tex`, `morpheus_manual.pdf` |
| SONIC / GICForge Manual | Automatic construction of non-redundant GICs, semantic coordinate requests, ring-puckering coordinates, butterfly coordinates, out-of-plane policy, symmetry adaptation, SYCART, Gaussian ReadAllGIC export and the Python/Fortran coordinate contract. | `gicforge_manual.tex`, `gicforge_manual.pdf` |
| TRINITY GF/PED Manual | Wilson GF analysis from Cartesian Hessians, frozen-SONIC Hessian transformation, Pulay-style scaling, frequencies, internal force constants, PED tables and large-amplitude DVR handoff. | `gf_manual.tex`, `gf_manual.pdf` |
| Multi-Structure MORPHEUS Manual | Shared class-correction refinement across related molecules or conformers, priors, hard constraints, synthon `Zeff` typing and ensemble diagnostics. | `multistructure_manual.tex`, `multistructure_manual.pdf` |
| Remote QM Execution on oracle | Operational guide for launching Gaussian GDV32/G16, Molpro 2025.3 and ORCA jobs on the private `oracle` Linux host, copying files and promoting outputs through MATRIX adapters. | `oracle_qm_remote_manual.tex`, `oracle_qm_remote_manual.pdf` |
| TONIC / CONIC / SONIC and typed-ONIC | Typed block ownership, self-contained artifacts, direct LINK/Keymaker launch, general sparse B-prime and integration fixtures. | `typed_onic_manual.md` |
| LINK–SENTINEL protocol | Genetic PES exploration, projected active variables, SONIC-to-Cartesian realization, partial optimization, E/G/H exchange and concurrent populations. | `link_external_driver_protocol.md` |
| SENTINEL implementation specification | Normative state machine, JSON messages, genetic-code adapter skeleton, errors and conformance checklist for collaborators. | `../specifications/link_sentinel_protocol_v1.md` |

Recommended reading order for a new workflow:

1. Read `matrix_first_release_manual.pdf` for the first-release tool map,
   command overview and next-release boundary.
2. Read `oracle_manual.pdf` before creating or auditing the shared molecular state.
3. Read `morpheus_manual.pdf` for the general refinement model.
4. Read `gicforge_manual.pdf` if the coordinate basis, semantic requests,
   symmetry labels or ring coordinates need to be inspected or debugged.
5. Read `gf_manual.pdf` for TRINITY harmonic GF/PED analysis using the same frozen SONIC
   definition.
6. Read `multistructure_manual.pdf` for homologous-series or conformer-pair
   refinements with shared class corrections.
7. Read `oracle_qm_remote_manual.pdf` before running Gaussian, Molpro or
   ORCA calculations on the remote `oracle` machine.
8. Read `link_external_driver_protocol.md` when a scan, optimizer, path method
   or sampler outside MATRIX must choose the next SONIC points.
9. Read `typed_onic_manual.md` before constructing or launching a mixed
   substrate/molecule/relative-pose ONIC direct sum.

All PDF files are generated from the adjacent LaTeX sources with `latexmk`.
For in-program help, use `matrix help`, `matrix help TOOL`,
`matrix manuals TOOL --format markdown` or the ORACLE GUI `Help` tab. These
views are generated from the same tool-contract metadata used to validate xyzin
sections, so missing-section guidance stays aligned with the CLI and GUI.

Developer-facing coordinate architecture rules live in
`docs/architecture/INTERNAL_COORDINATE_FRAMEWORK.md` and the change checklist in
`docs/architecture/DEVELOPER_WORKFLOW.md`.  Those documents are the reference
for future SMITH/SONIC refactoring: they require topology, geometry,
coordinate generation, numerical reduction and symmetrization to remain
separate, while preserving GICForge numerical behaviour unless an
explicit scientific change is requested.

## Manual Completion Plan

The current first-release manual pass is closed by `matrix_first_release_manual`
plus the specialist manuals listed above and the generated online help exposed
through the CLI and GUI. Fragment search, nano-LEGO assembly, production
LINK optimization, PySCF adapters, VSCF, vibronic spectroscopy and IP/EA
workflows belong to the next release and do not block this release.

| Manual | Status | Scope |
| --- | --- | --- |
| ORACLE Import / Preprocessing | Covered in release manual | Geometry/QM import, internal SWITCH SMILES realization, symmetry/topology execution, Avogadro handoff and generated xyzin sections. |
| SONIC / SMITH | Specialist manual plus release manual | Rename transition from GICForge/SMITH to SMITH/SONIC, semantic coordinate requests, fragment-aware GICs already implemented, Gaussian 16 compatibility export, symmetry projector, B matrix, Python/Fortran parity and golden tests. |
| TRINITY GF/PED | Specialist manual plus release manual | Standalone xyzin mode, Gaussian FCHK/log Hessian promotion, `#GF_PED`, geometry/frequency diagnostics, local force-field model, electrostatic/vdW subtraction, SONIC force-constant scaling and publication tables. |
| MORPHEUS | Specialist manual plus release manual | Standalone and GUI semiexperimental refinement workflows, local `se_geometries`, multi-structure refinements and exported diagnostics. |
| Rotational Spectroscopy / WMS-Rot | Covered in release manual | Local WMS-Rot engine, line-list generation, shared diagonalizer policy, database-comparison roadmap and publication exports. |
| Vibrational Spectroscopy | Covered in release manual | IR/Raman/VCD/ROA plotting, NIST gas-phase import policy, mirrored comparisons and hybrid level1+level2 spectra with normal-mode overlap checks. |
| Thermochemistry / Kinetics | Covered in release manual | Thermo tables, rovibrational DOS, current `#THERMO` outputs and planned `#KINETICS` extension boundary. |
| TRINITY VPT2/VCI | Covered in release manual | QFF input contract, VPT2/VCI run modes, CSV/report outputs and relation to the vibrational workbench. |
| TRINITY DVR | Covered in release manual | Direct DVR runs, post-run normalization, shared diagonalizer use and `#DVR` GUI state. |
| LINK–SENTINEL | Specialist Markdown manual | Batch-capable active-variable/SONIC/Cartesian/E/G/H exchange with SENTINEL next-population ownership and either LINK- or SENTINEL-owned electronic evaluation. |
| QM Adapters | Covered in release manual | One-adapter-per-format policy, Gaussian/Molpro/MRCC/ORCA promotion commands, shared `#CARTESIAN_HESSIAN`, `#NORMAL_MODES`, `#QFF`, electronic, orbital and `#PROPERTIES` sections, including quadrupole coupling promotion. |
| Remote QM Execution on oracle | Specialist manual plus release manual | Remote directory layout, `matrix-submit`, `matrix-status`, GDV32/G16 policy, Molpro 2025.3, ORCA module use, file transfer and adapter promotion. |
| ORACLE GUI | Covered in release manual | Project dashboard, spectroscopy workbenches, structure/synthon view, external viewers, missing-section guidance and export workflows. |
