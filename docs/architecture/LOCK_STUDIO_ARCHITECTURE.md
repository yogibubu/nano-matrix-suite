# LOCK Studio architecture

## Decision

LOCK Studio is the local graphical front end for the complete LOCK engine.
It is implemented in `matrix-gui` with PySide6 and is launched as the existing
rotational-spectroscopy MATRIX window. WMS-Rot remains the installation-free
browser application and the functional reference for a concise spectroscopy
workflow. LOCK Studio reuses that workflow design without inheriting its
monolithic JavaScript or duplicating its Hamiltonian.

The Studio consumes `matrix.lock.staged_project.v1`; it does not maintain a
separate scientific model. Its **Scientific workflow** view shows the current
`explore`, `refine`, or `validate` stage, objective promotion gates, the
selected registered operator hierarchy, numerical resource plan and the
QM-to-Hamiltonian parameter graph. A graphical run and a
`matrix lock project` run therefore make the same promotion decision and
retain the same content hashes, state identities and checkpoints.

## User workflow

The main window follows five stages:

1. **Prepare**: open a MATRIX project or import WMS-Rot/CALPGM data; obtain
   geometry, symmetry, LAM coordinates and QM predicates from ORACLE, SMITH and
   TRINITY contracts.
2. **Model**: inspect the generated operator manifest and select rigid,
   centrifugal-distortion, RAM/DVR, spin, hyperfine, field and rovibronic
   contributions.
3. **Simulate**: calculate levels, intensities and spectra with live graphical
   inspection and reproducible output paths.
4. **Assign and fit**: combine the WMS-Rot-style simple fit entry with LOCK
   assignment, robust residuals, predicates, covariance and hierarchy reports.
5. **Interpret and export**: inspect eigenvectors, residual structure and
   parameter identifiability; export catalogs, tables, plots and complete LOCK
   artifacts.
6. **MORPHEUS**: collect native LOCK fits for the parent and substituted
   isotopologues, declare the isotope substitutions and vibrational corrections,
   and build one observation file accepted directly by the MORPHEUS
   semiexperimental structure fit.

The first desktop increment exposes the existing typed MATRIX actions in this
flow and displays generated spectrum or residual graphics in the same window.
KEYMAKER exposes an **Open LOCK Studio** action for the active project and also
recognizes explicit requests such as “apri LOCK Studio” or “open LOCK Studio”.
It passes the current project root and most recent `xyzin` to the normal MATRIX
tool-window launcher; no second project or private state is created.

## Scientific boundary

Widgets never implement Hamiltonian terms, parse QM output or diagonalize a
matrix. They construct requests handled by `matrix-rovib`, while the normal
MATRIX job runner records logs, checksums and manifests. The shared operator
boundary is `matrix.lock.operator_manifest.v1`. A backend supplies primitive
matrices for rotation, DVR/LAM, electronic spin, nuclear spin and fields; the
manifest compiler produces the existing factorized LOCK model and its exact
parameter derivatives.

The LOCK–MORPHEUS boundary consists of
`matrix.lock.morpheus_handoff_request.v1` and
`matrix.lock.morpheus_handoff.v1`. LOCK projects each spectral-fit covariance
onto the fitted rotational constants and exports the resulting uncertainties.
The complete 3 by 3 covariance is retained both in the observation and with the
fit provenance. MORPHEUS applies an inverse-square-root covariance block to the
residual and Jacobian of each isotopologue. Positive-semidefinite blocks from
exactly constrained LOCK parameters use a Moore--Penrose inverse square root.
For moment fits, MORPHEUS first propagates the rotational-constant covariance
through the analytic constant-to-moment Jacobian. Vibrational corrections are
mandatory and carry their source and sign convention, including an intentional
zero correction.

`#ISOTOPOLOGUES` persists the same covariance as six independent symmetric
matrix elements under `COVARIANCE_MHZ2`. The MORPHEUS result contract adds a
per-isotopologue covariance diagnostic table and an observed/calculated plus
residual SVG. LOCK Studio opens the ordinary MORPHEUS tool window through the
shared MATRIX shell callback; it does not launch a second process or duplicate
the fit implementation.

`tools/validation/validate_lock_morpheus_correlated.py` qualifies the complete
boundary with three independent native LOCK spectral fits for H2O/HDO/HOD,
the typed covariance handoff, correlated MORPHEUS fitting, xyzin persistence
and regenerated diagnostics.

The reduced `portable` and `wms-rot` profiles can be evaluated in Pyodide. The
`lock-full` profile additionally permits contracted DVR spaces, coupled-F
blocks and compiled matrix-free execution. Profile selection changes available
capabilities and does not change the mathematical definition of a shared term.

## Presentation boundary

The local desktop uses the MATRIX visual identity and retains the successful
WMS-Rot sequence: input, calculation, fit, interpretation and export. The
layout has persistent controls on the left and a graphics/results surface on
the right. Further increments should add linked line-table selection,
interactive residual brushing and an operator-tree editor backed solely by the
manifest schema.
