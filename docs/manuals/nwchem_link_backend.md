# NWChem through Keymaker and LINK

NWChem is an ordinary MATRIX electronic-structure backend. The user selects
the method, basis, resources and execution target in Keymaker; Keymaker
resolves the installation and LINK writes, launches and parses every energy or
gradient point. User-facing workflows must not require an NWChem command line.

## Installation profile

Each machine records NWChem as an `ExternalProgram` in
`~/.config/matrix/environment.json`. A nontrivial installation is represented
by a structured `ProgramLauncher`: the NWChem executable, an optional runner,
an argument vector, an optional clean-environment policy and explicit
environment variables. Argument placeholders `{executable}`, `{processes}`
and `{threads}` are expanded without invoking a shell. Machine-specific paths
therefore remain in the Keymaker environment profile and never enter LINK.

The current qualified installations are NWChem 7.2.3 in the dedicated `nwchem`
environment on Apple Silicon and ORACLE. ORACLE uses its micromamba runner with
`--clean-env`, so the environment's OpenMPI 5 runtime cannot be contaminated by
the host-wide OpenMPI installation. MAC-STUDIO is not part of this qualification.

## Scientific and optimizer contract

LINK requests Cartesian atomic gradients in hartree/bohr and records the
coordinates returned by NWChem. SCF, unrestricted open-shell SCF, DFT and MP2
outputs are parsed through a common fail-closed result contract. Explicit SCF,
input and MPI failures are errors; incomplete output is never promoted as a
point result.

For geometry optimization the NWChem database and its companion files are
private to an evaluation. LINK promotes them only when the corresponding trial
step is accepted. A later trial may restart from that accepted state, whereas
rejected or incomplete trials cannot become restart sources. The point
provenance records method family, process count, threads per process, memory,
restart format and restart-source role.

## Complete Keymaker path

The production sequence is:

1. Keymaker registers the molecular input.
2. ORACLE perceives and freezes the molecular contracts.
3. SMITH constructs the requested SONIC/SYCART chart.
4. Keymaker stages the exact launch plan and binds the user's authorization to
   its digest.
5. LINK optimizes the geometry and launches NWChem through the structured
   machine profile.

Calling LINK on raw Cartesian coordinates is intentionally rejected: a
symmetry-adapted, translation/rotation-free SYCART or a certified SONIC chart
must be constructed first.

## Qualification

Unit and parser tests run in the ordinary CI jobs. The
`scientific-qualified.yml` workflow can additionally exercise a real NWChem
installation when the runner is explicitly labelled and configured for it.
The September 2026 local/ORACLE qualification, including complete H2O and
benzene optimizations and the MPI/restart timings, is recorded in
[`../reports/NWCHEM_LINK_QUALIFICATION_20260914.md`](../reports/NWCHEM_LINK_QUALIFICATION_20260914.md).
