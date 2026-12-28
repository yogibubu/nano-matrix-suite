# Solution anharmonic ensemble and PMM integration, v1

Entry point: `matrix-keymaker --solution-spectroscopy REQUEST.json --solution-output RESULT.json [--solution-directory RUN_DIRECTORY]`.

This executable integration profile reuses the established scientific owners. It does not choose electronic methods, acquire new electronic points, change force constants, refit a solvent or enlarge a variational space. It registers one new exact Keymaker action, `prediction_assignment/seraph.solution_spectroscopy`. Previous manifests and their methods remain unchanged.

Install the optional runtime with `matrix-seraph[solution]` alongside Keymaker. Package resources contain the immutable protocol manifest, catalog v31 and calculation atlas v38. Imports remain lazy so ordinary CYPHER/SERAPH installations need not import spectroscopy dependencies.

## Ordered handoffs

| Stage | Owner called | Concrete output and next decision |
| --- | --- | --- |
| `solvents` | ZAFF solvent library | Model-specific solvent inventory, boundary source and sphere-calibration provenance. This lists available parameters, not universal spectral validation. |
| `environment` | ORACLE `analyze_structure`; ARCHITECT `build_solvated_ellipsoid` | Perceived solute, isotope-ordered MIFUNE initial state, whole-molecule cavity carved from a spherical parent, canonical ellipsoid and source hashes. Existing identical preparations are reused; conflicting ones are preserved and rejected. |
| field preparation | Existing ARCHITECT/ZAFF field owners | A separately prepared frozen analytic field artifact. The integration does not create missing solute charges or invent mixing rules. The explicit `evaluator_factory` remains the established MIFUNE interface. |
| `dynamics` | MIFUNE `_load_evaluator`, `run_configured_dynamics` | Explicit equilibration or production segment, trajectory and restart checkpoint. Field/boundary/config identities enter restart metadata. Production requires the actual equilibration evidence file and hash, and inherits its complete checkpoint including momenta and random/bias state. No replacement of an existing checkpoint is allowed. |
| `describe` | CYPHER `solute_solvent_distance_descriptors` | Actual MIFUNE frames in a permutation-invariant solvent-distance descriptor. HB signatures and quantum-shell atom maps are supplied by the declared perception analysis. Biased trajectories require explicit conditional reweighted probabilities. |
| `prepare` | CYPHER `cluster_phase_space` | Clusters conditional on conformation, hard HB/shell partitions, real representatives and physical weights. A typed list of pending LINK reference refinements and TRINITY anharmonic calculations is emitted; none are silently declared complete. |
| reference calculations | Existing LINK/ONIOM and TRINITY/GDV owners | Refine the chosen sampled representatives with declared mobile/frozen coordinates; acquire only authorized missing fields. Export completed eigenstates and jointly transported operators with `matrix_trinity.solution_pmm.reference_from_owner`; selected PDVCI uses `reference_from_pdvci`, which calls the existing dressed property owner. |
| `assemble` | TRINITY `hdc_transition_spectrum` and thermal populations; operator PMM; CYPHER averaging | Weighted anharmonic reference spectra, within-group frame-minus-reference correction and their sum, each separately recorded. Missing references, changed shell/basis, wrong temperature or a nonzero reference perturbation fail. |

The initial `environment` stage takes the explicit ORACLE options and solute isotope masses. The solvent recipe supplies rigid construction geometry and masses. The field selected for MD must retain the intended molecular model: DMSO's Bordat four-site model is not silently described as GAFF2/CM5. The generated Cartesian MIFUNE initial state does not invent SHAKE/RATTLE constraints or rigid-body integration settings; callers must retain the corresponding already established integrator/constraint protocol.

Pure-solvent calibration belongs in a sphere. The existing calibrated radial potential is mapped consistently onto the solute-containing ellipsoid. Recheck shell density and boundary clearance after insertion, deformation and any change of the atomistic model. This profile does not perform a new calibration.

## Nuclear models and vibronic extension

Every completed reference declares either `gvpt2+dvr` or `pdvci`, a rectilinear/curvilinear basis identity, force-field and kinetic hashes, producer and immutable geometry/environment identities. `motion_partition` has disjoint lists/maps:

- `small_amplitude_gvpt2`: coordinates treated perturbatively;
- `large_amplitude_quantum`: coordinate names mapped to `fourier` or `dvr`;
- `classical`: coordinates already sampled classically;
- `stretching_modes`: a subset of the perturbative coordinates;
- for PDVCI, `variational_policy` is `essential_resonance_block_with_perturbative_external_dressing`.

These are handoff requirements; they do not prove that an arbitrary supplied field is converged or correct. No full-CI promotion, new radial points, independent stretching ladder, change of kinetic operator or repeated external-state calculation is authorized by this profile.

The producer must include the curvilinear kinetic metric and transform Hamiltonian and property operators consistently before export. The integration never converts a coordinate-dependent potential to an operator by keeping an unrelated constant kinetic metric.

For electronic/vibronic transitions, `final_surface` carries its own completed nuclear Hamiltonian and identities; the rectangular transition operators have `(final basis, initial basis, components...)` order. PMM supplies a separate `delta_final_hamiltonian_cm` and `final_basis_id`. Existing two-sided TRINITY contractions are reused. The initial populated surface is explicit, so emission is represented by selecting the emitting surface as initial; electronic absorption and emission populations are not silently interchanged.

## PMM and observables

The new operator adapter evaluates the established PMM expression in one fixed retained basis:

`H(frame) = H(reference) + delta_H(frame)`.

The quantum-reference and low-level environmental subtraction must already be represented by `delta_H`; its value and all property corrections vanish at the sampled representative. The same unitary transformation acts on both optical vertices/property operators. This is a fixed-basis local PMM approximation, not a new electronic-structure method. Electronic PMM is owned by `matrix_apoc.pmm` (`matrix-apoc pmm`), with native electronic-backend acquisition owned by LINK (`matrix_link.electronic_pmm` for GDV). MATRIX-Gaussian is an internal backend library. The existing GFN2 projected-charge exports remain compatible aliases; differential tight-binding models remain in `matrix_gfn2.beyond_pmm`. Existing analytic Hessian/dipole IR differences remain in `matrix_cypher.spectroscopy`. See [the common-reference electronic PMM application](../apoc-common-reference-pmm.v2/README.md) for tool ownership, native checkpoints and independent controls. Their outputs must be expressed in the matching reference basis; no Cartesian-Hessian-to-state-matrix identity is assumed.

`observable_channel` binds IR, VCD, Raman and off-resonant ROA to existing TRINITY contractions. Complex nonsymmetric Raman tensors retain their antisymmetric part, the original 90-degree orientation average and vacuum photon-count prefactor. ROA retains the existing SCP(180) activity convention and is not promoted to resonance ROA. The extracted Raman invariant helper is shared with the existing SATI calculation, whose numerical conventions are preserved.

A supplied complex polarizability at a laser frequency is not an explicit two-surface KHD calculation. Resonance Raman intermediate-state response still belongs to SATI/GDV L718 and must supply compatible per-laser transition operators and their environmental corrections; neither missing intermediate states nor their damping are inferred by this assembler. Explicit owner bilinear forms allow further electronic/chiroptical channels with declared units and conventions. A channel label is not a physical-unit conversion.

TRINITY's existing CODATA-2010 thermal convention is retained. The canonical distribution is over the supplied finite model. Optional retained thermal mass is tied to a specific temperature and is never renormalized. The result explicitly reports `scientific_accuracy_certified: false` and does not infer a complete thermal tail, full variational convergence or molecular experimental validation. Line-rendering HWHM is separate from intermediate-state lifetime/dephasing damping.

## Examples and verification

`examples/solution_spectroscopy/run_example.py` exercises conditional clustering, completed small reference exports, a reference-plus-PMM ensemble and the actual registered Keymaker CLI. It is an analytic interface example, not new molecular research or an experimental spectrum. `tests/test_solution_environment.py` additionally runs a four-step zero-field MIFUNE interface fixture from real ORACLE/cavity preparation into CYPHER descriptors.

Production calculations and substantial qualification suites run on a verified Oracle or MAC-STUDIO host. Preserve/reuse existing trajectories, fields, reference states and checkpoints. Tests and their exact scope are recorded in `docs/reports/solution_spectroscopy_20261223/README.md`.

## Branch integration boundary

This profile is developed on an isolated branch from `7037d6eabd0af346856a568486810fe537fcd446`. The original reference and optical checkouts have unrelated working-tree changes and are not overwritten. If integrating into a checkout whose catalog has advanced independently, regenerate the combined catalog/atlas while retaining every existing route; do not replace its current catalog with an older source membership.

The selected-PDVCI adapter calls `matrix_pdvci.dressed_transition_matrix` on completed converged results. It preserves the small variational space and second-order external dressing rather than treating approximate full-space wavefunctions as a new variational basis. Each property component retains its declared symmetry character. The adapter is currently same-surface; cross-surface dressed moments must be exported by the corresponding existing two-surface owner. Real periodic DVR and selected-PDVCI owner exports are covered by analytic interface regressions.
