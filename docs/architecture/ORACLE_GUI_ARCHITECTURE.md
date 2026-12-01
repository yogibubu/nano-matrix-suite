# ORACLE GUI Architecture

The canonical ORACLE GUI is the ORACLE tool window in `matrix-gui`, also opened
by the standalone `oracle-gui` command. It is a focused client of the enriched
XYZ perception state and must not implement private chemistry, parsers,
force-field fitting or coordinate-construction logic. The older
`matrix_oracle.app` multi-tool dashboard remains only as a compatibility module
and is not the publication GUI.

The allowed call path is:

```text
matrix_gui ORACLE view -> matrix_gui action -> matrix_oracle CLI/API -> xyzin sections
```

The forbidden call paths are:

```text
GUI view -> private XYZ/Gaussian/Z-matrix parser
GUI view -> private topology or synthon perception
GUI view -> direct Fortran executable without an oracle-* service boundary
```

## Project Windows

The MATRIX shell opens or creates the shared project. The ORACLE window then
imports or reanalyses geometry, displays the perceived state and writes the
complete human and JSON reports. Other scientific tools have separate windows.

The project/workflow windows are:

| Window | Responsibility | Main sections |
| --- | --- | --- |
| MATRIX shell | Project state, validation, section/workflow status | all sections |
| Tool Contracts | Standalone tool readiness from the current `xyzin` sections | all tool-owned sections |
| ORACLE Import / Preprocessing | Import XYZ, QM formats, Z-matrix, SMILES/RDKit and LCB25 | `#SOURCE`, `#BASIC`, `#SYMMETRY`, `#TOPOLOGY`, `#SYNTHONS` |
| ORACLE Structural Improvement | Posterior CV/BL1/PL1 primitive targets and reanalysis of the corrected geometry | `#PRIMITIVES`, `#SYNTHONS`, `#ACCURACY_LADDER_REFINEMENT` |
| ARCHITECT hand-off | Launch ZAFF construction without exposing force-field controls as ORACLE capabilities | `#PRIMITIVES`, `#SYNTHONS`, `#CARTESIAN_HESSIAN` |
| Molecule Editor / Avogadro Bridge | Open/edit the first XYZ block and reimport edited coordinates | XYZ block |
| Molecular Structure / Synthons | Inspect bonds, rings, charges, synthons and fragments | `#TOPOLOGY`, `#SYNTHONS`, `#FRAGMENTS` |
| SMITH | Build, symmetrize and diagnose SONIC coordinates | `#GIC`, `#SYCART` |
| GF / PED | Harmonic force-field analysis from Hessian plus GICs | `#CARTESIAN_HESSIAN`, `#GF_PED` |
| SEFit / MORPHEUS | Single-molecule and ensemble semiexperimental refinement | `#ISOTOPOLOGUES`, `#MORPHEUS` |
| LINK Geometry Optimization | Prepare external energy/gradient geometry optimization requests, optionally adding the exponential CV E/G/H field | `#GIC`, `#LINK` |
| Anharmonic: VPT2 / VCI / DVR | Run and collect anharmonic workflow state | `#QFF`, `#VPT2_VCI`, `#DVR` |
| QM Jobs | Generate Gaussian inputs and normalize QM output sections | `#CARTESIAN_HESSIAN`, `#NORMAL_MODES`, `#QFF` |
| Diagnostics / Regression | Corpus, Python/Fortran and benchmark audits | reports/artifacts |

## Scientific Workbenches

The final user-facing GUI must also expose domain workbenches. These collect
the project workflow outputs, perform domain-specific analysis and draw spectra
or figures. They still use the same `xyzin` sections and service boundaries.

| Workbench | Responsibility | Examples |
| --- | --- | --- |
| Rotational Spectroscopy | Collect rotational constants, corrections and assignments; draw rotational spectra. | local WMS-Rot Hamiltonian run, isotopologue comparison, SEFit residuals, WMS-Rot input export/reference launch, line-list/stick/envelope plots, publication CSV/SVG/PDF/LaTeX export |
| Vibrational Spectroscopy | Collect harmonic, GF/PED, VPT2/VCI and DVR data; draw vibrational spectra. | IR/Raman/VCD/ROA spectra from harmonic, anharmonic or hybrid level1+level2 data, mirrored IR/Raman comparisons, signed VCD/ROA comparisons, comparisons between separate xyzin files/calculation levels, normal-mode overlap heat maps, GF/GIC force-constant scaling, NIST gas-phase IR comparison, publication CSV/SVG/PDF export |
| Electronic Spectroscopy | Collect electronic-state and transition data; visualize orbitals/densities. | UV/visible stick/broadened spectra, orbital viewing through Avogadro/Avogadro2/Molden/MOrbVis, transition tables |
| Molecular Structure / Synthons | Inspect and publish structure, topology, fragments and synthon classifications. | structure tables, synthon maps, fragment maps, Avogadro editing |
| Thermochemistry / Kinetics | Collect thermochemical functions and kinetic-model outputs. | thermo tables, rovibrational DOS, kinetic comparisons, publication-ready plots/tables |

Publication export is a GUI contract: workbenches must export the final
accepted spectrum or table as machine-readable data plus vector formats suited
for papers. The first concrete export backend writes `#THERMO` tables to CSV,
LaTeX, SVG and PDF. Spectral plotting backends can implement the remaining
declared targets without changing the scientific services.

Orbital visualization is delegated to external viewers. ORACLE should prepare
or pass through supported files, then launch Avogadro/Avogadro2, Molden,
MOrbVis or another configured viewer through `matrix_oracle.commands`, rather
than embedding a private orbital renderer in the first GUI pass.

Rotational spectroscopy follows the same boundary. The GUI may open the
browser-based WMS-Rot reference application and may export a WMS-Rot input
through `matrix lock rotor-input`, while production calculations call the
native LOCK Hamiltonian through `matrix lock rotor-spectrum`. The
internal source of truth remains the shared `xyzin` sections, not browser
JavaScript or uploaded web-state.

Vibrational spectroscopy may fetch NIST IR data automatically only when the
NIST WebBook JCAMP record declares a gas-phase state. Condensed-phase records,
missing IR records or unparseable spectra are reported to the GUI as states
requiring explicit user instructions; they are not silently overlaid with
gas-phase theoretical spectra.

Hybrid vibrational spectra use `harmonic(level1) + [anharmonic - harmonic](level2)`.
Before applying that correction ORACLE compares `#NORMAL_MODES` from the two
xyzin files and requires a sufficiently large absolute overlap for every mode.
Frequency scaling is not part of this workflow; scaling of force constants
belongs to the GF/GIC force-constant model.

## Implementation Boundary

`matrix-oracle` owns only:

- project and section view-models;
- GUI command specifications;
- optional Qt widgets;
- file selection and user interaction state.

Scientific behavior remains in the owning packages:

- `matrix-chem` for ORACLE import, symmetry, topology and synthons;
- `matrix-smith` for GIC construction, symmetrization and B matrices;
- `matrix-gf` for GF/PED;
- `matrix-morpheus` for SEFit and MORPHEUS;
- `matrix-link` for LINK external energy/gradient geometry optimization state;
- `matrix-rovib`, `matrix-thermo`, `matrix-vpt2-vci` and `matrix-dvr` for
  their corresponding sections.
- spectrum drawing and publication export code should consume normalized
  ORACLE reports/CSV/sections and must not parse QM outputs privately.

The standalone entry point is:

```bash
oracle-gui [molecule.xyzin]
```

The equivalent MATRIX entry point is:

```bash
matrix gui ORACLE [molecule.xyzin]
```

Qt is optional and loaded only when the GUI process starts. Headless tests cover
the controllers without requiring a display server.

## Dashboard Runtime

The dashboard runtime is split in two layers:

- `matrix_oracle.dashboard.OracleDashboardController` is headless and testable. It
  loads the current project state, builds the available action list, checks
  required `xyzin` sections, assigns the repository working directory for
  `matrix` commands and records process logs.
- `matrix_oracle.app` is the optional Qt layer. It displays project state,
  sections, actions and logs, then launches selected commands through
  `QProcess` so long-running calculations do not block the desktop window.

The first operational dashboard actions are intentionally conservative:
validation, Avogadro launch, fragment build, GICForge build/report/B-matrix,
rovibrational summary, Thermo, VPT2/VCI collection and DVR collection.
Dedicated workflow tabs own commands that need additional file choices, such
as ORACLE import, Gaussian job control or FCHK promotion.

## Tool Contracts Tab

The Tool Contracts tab uses `matrix_oracle.contracts` and the central
`matrix_core.tool_contracts` registry. It lists each standalone tool, its
current name, future MATRIX-era name where defined, required `xyzin` sections,
missing sections and canonical CLI entry point.

The tab is read-only. It must not maintain a private readiness model or infer
scientific prerequisites from GUI state. The same readiness logic is exposed by
`matrix contracts --check-xyzin molecule.xyzin`.

## Structure And ORACLE Import Tab

The first dedicated workflow tab is the Structure tab inside the dashboard. It
uses `matrix_oracle.structure` and provides:

- source and output file selectors for ORACLE preprocessing;
- source-kind selection passed directly to `matrix oracle analyze`;
- Avogadro launch for the active `xyzin`;
- fragment build through the shared `matrix fragments build` CLI;
- read-only tables for saved `#TOPOLOGY` bonds/rings, `#SYNTHONS` rows and
  built `#FRAGMENTS`.

The Structure tab only displays saved ORACLE sections. It must not rediscover
bonds, rings, synthons or fragments in GUI code. Any refresh of molecular
state must go through `matrix-oracle` or the shared `matrix-fragments` service.

## Historical SMITH compatibility tab

The former dashboard contained a GICForge tab. It is not part of the canonical
ORACLE window: SMITH owns this workflow and exposes it in the SMITH window.
The compatibility module still delegates without duplicating construction:

- build SONIC through `matrix smith build`, with explicit controls for
  symmetrization and `#SYCART`; native out-of-plane coordinates are mandatory;
- write the SMITH report, evaluate the analytic B matrix and generate a
  Gaussian input with an optional export-only G16 improper-dihedral translation;
- display the frozen `#GIC` definition as read-only tables for primitives,
  frozen GICs, symmetry projector groups and reduction/symmetry diagnostics.

The tab reads `#GIC` with `matrix_smith.read_gic_definition_from_xyzin`.
It must not construct primitives, symmetrize coordinates or evaluate B rows in
GUI code. Those operations remain in `matrix-smith`, because the same
utilities are required by optimizers and least-squares fitting at each geometry
iteration.

## GF / PED Tab

The GF/PED tab uses `matrix_oracle.gf` and the `#GF_PED` section written by
`matrix gf`. It provides:

- optional Gaussian FCHK selection when the project does not already contain a
  `#CARTESIAN_HESSIAN` section;
- report and CSV output locations;
- controls for symmetry blocks, local force-field filtering, Pulay scaling,
  force-constant thresholding, electrostatic/UFF-vdW subtraction and 1-4
  scaling;
- read-only tables for frequencies, GIC labels/irreps, dominant PED
  contributions, the full PED matrix and run diagnostics.

The tab must not parse Gaussian/FCHK data, reconstruct Hessians or solve GF
itself. It launches `matrix gf`, then reloads `#GF_PED` through
`matrix_gf.read_gf_ped_section`.

## QM Jobs Tab

The QM Jobs tab uses `matrix_oracle.qm_jobs` and exposes the QM-adapter layer
without embedding parser logic in Qt:

- write Gaussian inputs from the frozen `#GIC` section through
  `matrix gicforge gaussian-input`;
- inspect and launch Gaussian work directories through
  `matrix gaussian status` and `matrix gaussian run`;
- run `formchk` through `matrix gaussian formchk`;
- summarize and promote Gaussian FCHK data into `#CARTESIAN_HESSIAN`,
  `#NORMAL_MODES` and `#QFF`;
- summarize and promote Gaussian rovibrational logs into `#VIBRATIONAL`,
  `#ROTATIONAL` and `#DELTABVIB`;
- summarize and promote Molpro/MRCC outputs through their single shared
  adapters.

The tab is allowed to collect file paths, executable names and switches. It
must not parse Gaussian, FCHK, Molpro or MRCC files directly. Normalization
remains owned by `matrix-gaussian`, `matrix-molpro`, `matrix-mrcc`,
`matrix-smith` and `matrix-chem`, and all promoted data must land in shared
`xyzin` sections.

## SEFit / MORPHEUS Tab

The SEFit tab uses `matrix_oracle.sefit` and the `#MORPHEUS` section written by
`matrix semiexp`. It provides:

- SEFit/MORPHEUS job selection, output directory selection and backend choice;
- explicit control over whether the active `xyzin` is updated with
  `#MORPHEUS`;
- optional CLI arguments for advanced MORPHEUS controls such as iteration
  limits, coordinate model, robust loss and constraints;
- read-only tables for `#ISOTOPOLOGUES`, output artifacts and fit diagnostics.

The tab must not run least-squares logic or parse MORPHEUS CSV reports itself.
It launches `matrix semiexp`, then reloads `#MORPHEUS` through
`matrix_morpheus.read_morpheus_section`.

## Electronic Spectroscopy Tab

The Electronic tab uses `matrix_oracle.electronic`. It is operational as a
section/viewer and publication workbench. It provides:

- read-only tables for normalized `#ELECTRONIC`, `#TRANSITIONS` and
  `#ORBITALS` sections when a QM adapter has created them;
- Molden and Avogadro/Avogadro2 launch controls for orbital, density, FCHK,
  Molden or cube-style files selected by the user;
- automatic viewer selection from the selected `#ORBITALS` row: Avogadro for
  geometry records, Molden for FCHK and for Molden/Cube when Molden plus
  XQuartz are available, and MOrbVis as the browser fallback for Molden/Cube;
- a MOrbVis launcher for browser-based WebGPU/CPU orbital and density viewing
  from Molden or Cube files, with the reference paper stored in
  `bibliography/`;
- publication export of electronic transition tables and stick/broadened
  spectra to CSV, SVG and PDF.

The tab must not infer excited states, oscillator strengths, densities or
orbital data from raw QM output. Gaussian adapters in `matrix-gaussian` write
the normalized sections; future QM adapters must follow the same single-adapter
pattern.

## Thermo / Kinetics Tab

The Thermo/Kinetics tab uses `matrix_oracle.thermo_kinetics`, `matrix-thermo`,
`matrix-rovib` and `matrix-kinetics`. It provides:

- `matrix rovib summarize` for normalized rotational/vibrational state;
- `matrix thermo` execution with report, `#THERMO` update, low-frequency cutoff
  and low-positive-frequency controls;
- direct vibrational DOS generation through `matrix rovib dos`;
- rovibrational DOS, rotational DOS and Q(T) generation through
  `matrix rovib dos-rovib`;
- canonical unimolecular TST and microcanonical RRKM through
  `matrix kinetics single`, with a network-ready species/channel manifest;
- read-only tables for `#THERMO`, standard DOS output files and `#KINETICS`;
- publication table export from `#THERMO` to CSV, LaTeX, SVG and PDF.

The publication export currently covers thermochemistry tables because
`#THERMO` is normalized. Spectrum plotting and kinetic plots remain future
backends. `#KINETICS` is owned by `matrix-kinetics`; multiwell collisional
master-equation propagation remains outside the single-reaction implementation.

## LINK Tab

The LINK optimization tab uses the ORACLE controller and the `#LINK` section written by
`matrix link prepare`. It provides:

- external engine command entry;
- run-directory selection;
- coordinate model and active-space selection;
- trust-region and convergence tolerance fields;
- read-only tables for saved settings and expected output paths.

The tab does not implement geometry optimization or external energy/gradient
parsing in Qt. It prepares the autonomous `#LINK` request and reloads it through
`matrix_link.read_link_section`.

## Generic Workbench Tabs

The Anharmonic, Diagnostics, Rotational, Vibrational, Electronic and
Thermo/Kinetics tabs use `matrix_oracle.workbench`. They expose the central
`matrix_oracle.workflows.WindowSpec` contract as four read-only tables:
required/produced sections, available actions, capabilities and publication or
viewer exports. The former Rovib/Thermo utility view is part of
Thermo/Kinetics, because rovibrational summaries and densities are inputs to
thermochemistry and kinetics rather than a separate publication workbench.

These tabs are intentionally thin until their plotting or launcher controllers
are implemented. They must not duplicate parser, projector, GF, SEFit,
VPT2/VCI, DVR, thermo or spectroscopy logic. A workbench becomes operational by
adding or improving the owning service/CLI and its `xyzin` sections, then
teaching the GUI to call that service.

When an action is not ready, the GUI must report both the missing `xyzin`
sections and the tool/window that normally creates them. The source of truth is
`matrix_oracle.guidance`, shared by the dashboard, workflow state and workbench
tables.
