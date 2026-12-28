# Indole electronic references and signed coupling acquisition

This research extension supplies completed references to the existing `solution-anharmonic-ensemble-pmm.v1` assembly contract. It does not change that immutable manifest, invent a new registered menu route, acquire an unbudgeted DVR potential or insert new results into the Perspective.

## Which nonadiabatic quantity?

The 2026 indole work (JCP 164, 174308, DOI 10.1063/5.0320024; methodological details and archived scripts/data at DOI 10.5281/zenodo.17981886) uses a transition-dipole-overlap quasidiabatization. Its interstate matrix element is an **energy**. It is not the Cartesian derivative coupling `<psi_i|d/dq|psi_j>`, which has inverse-coordinate units. A stationary vibronic model can consume the signed energy matrix and its coordinate dependence. Do not additionally insert the same coupling as an adiabatic Born–Huang kinetic term.

The electronic basis transformation acts on both `H` and transition moments. The implementation uses `H_d = U.T diag(E_ad) U`, `mu_d = U.T mu_ad`. A common molecular frame and an identified reference gauge are mandatory. Taking absolute values of coupling fluctuations destroys information required by correlations and coherent Raman amplitudes.

## Acquisition and state identity

Use full LR-TD-CAM-B3LYP, not an undeclared Tamm–Dancoff approximation. The original paper's 6-31+G* basis and a matched aug-cc-pVDZ pilot serve different comparisons. Pin geometry, charge, multiplicity, solvent/embedding, functional, basis, grid and convergence settings. Gaussian is the primary CAM backend in this workflow; PySCF is the MC-PDFT backend. A four-root acquisition retains nearby states for character checks instead of assuming that the first two energy-ordered roots always remain La/Lb.

`read_gaussian_transition_frame` reads every ETran state from an SP FCHK and requires the SCF energy: Gaussian's `Total Energy` may be an excited-state energy. It does not require an irrelevant vibrational Hessian. `align_transition_frame` reuses SMITH's proper mass-weighted Eckart value alignment, preserves atom/isotope order, and rotates **all** transition dipoles. No derivatives of singular vectors or new kinetic metric are introduced. Method and embedding identities must be checked against the producing input/log and manifest; the FCHK reader does not certify them from a filename.

Retain full state character/transition-density information when acquiring new frames. Existing APOC character and subspace tracking APIs are available, but a ground-to-state dipole alone does not establish wavefunction continuity. Ambiguous signs or an intruding state require additional electronic information or a revised approved state space, not a smoothed absolute coupling.

## Local coupling field and stationary response

`dipole_quasidiabatic_pair` implements the two-state Gram rotation with an explicit reference gauge. `quasidiabatize_series` supports a common fixed reference for independent configurations or sequential following within a time-ordered segment. Dark/degenerate dipole frames, ambiguous assignment and insufficient overlap fail explicitly. The default 0.1 direction-cosine gate is a conservative qualification setting in this implementation, not a numerical threshold attributed to the 2026 authors.

`fit_local_lvc` takes an already acquired finite point set in declared coordinates. It fits the signed excitation-gap matrix and dipoles using disjoint training/held-out points, records units and coordinate identity, and reports the held-out matrix/dipole errors against explicit caller-supplied limits. Failure does not trigger extra QM acquisition or a fitted experimental energy gap. Production point acquisition needs a separately approved finite plan. An accurate vacuum block and a lower-level solvent-minus-vacuum matrix increment must share state character and gauge.

`coupled_reference_from_local_lvc` connects a qualified field to the existing coupled vibronic owner, thermal transition sums, coherent KHD Raman and reference-plus-PMM ensemble. It requires the projected final/initial overlap and coordinate transition matrices explicitly: multiplication after truncation is not assumed to reproduce projection of an operator product. Coordinate units/identities and geometry/environment identities are checked.

The gap-field construction adds the fitted excitation matrix to a **shared S0 nuclear Hamiltonian**. It must not be added again to independently complete state-specific excited-surface Hamiltonians. General anharmonic diagonal blocks and dressed coupling/property operators remain the responsibility of their GVPT2/DVR/selected-PDVCI producers. The local LVC fit is not a replacement for their force fields, metric qualification, basis convergence or thermal-tail checks.

## What the real archived data do and do not validate

The archived authors' Gram-rotation code was rerun before the extension. All 20,000 vacuum/water frames reproduce its local eigenvalues and coupling magnitude to about 5e-15 eV; Hamiltonian and dipole reconstruction are similarly accurate. Independent synthetic tests also check signed zero crossings, root swaps, phase/rotation covariance, optical resolvents, held-out nonlinear-fit rejection and actual thermal-owner consumption.

The stricter continuous-gauge checks fail first at frame 721 in vacuum and 1631 in water (zero-based indices). These failures do not prove an electronic-state intrusion: they flag that dipole-only following has insufficient information under the stated gate. No globally qualified signed trajectory or bath is exported. Local independently phased matrices remain explicitly diagnostic. The archived second-state files are named shifted and their traces differ from the separately supplied processed Hamiltonians; no offset is silently removed or fitted.

The repository supplies an indole Amber topology/restart. It does not supply the complete nuclear trajectory coordinates needed here to fit an indole coordinate-dependent LVC field. Availability of a `.prmtop` is not a qualified native MIFUNE import: no such importer was added in this extension. New sampling remains classical MD, with a pinned validated atomistic model and a separately approved sampling/acquisition plan; no new AIMD was launched.

## MC-PDFT pilot

The user approved equal-weight S0/Lb/La averaging, retaining separately optimized S0 as a control. The pilot uses the archived geometry, aug-cc-pVDZ and AVAS-selected CAS(10,9). S0 and SA3 checkpoints and wavefunctions are retained. Completed SA-CASSCF states are postprocessed by `pdft_from_completed_casscf`, using the native PySCF 2.14 MC-PDFT/CMS/L-PDFT steps without repeating orbital optimization. An independent comparison with the complete original upstream kernels qualifies this postprocessing.

Raw state energies alone do not assign La/Lb. Preserve the state-interaction matrix, transition-density/NTO diagnostics and state character; distinguish unrelaxed CI diagnostics from analytic PDFT transition moments. Use the explicitly installed property-plugin class for L-PDFT transition moments: relying on a class monkey-patch before importing the plugin is insufficient. A pi-only active-space pilot does not establish convergence against sigma/Rydberg correlation, basis size or integration grid. No energy was tuned to experiment. The forthcoming MRCC double-hybrid release remains a separate future comparison.
