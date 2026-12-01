# Complete cumulative reaction probability: immutable protocol v1

KEYMAKER identifier: `kinetics-complete-crp.v1`.
Calculation class: `kinetics.complete_crp.v1`.
Route: `prediction_assignment / kinetics.complete_crp`.
Entrypoint: `matrix_kinetics.complete_crp.run_complete_crp_request(path)`.

This protocol computes the complete statistical CRP **within the declared
adiabatic, separable SAM/LAM/rotation model**. It does not assert exact
multidimensional scattering. It is applicable to any molecule for which the
upstream owners provide the required fields and convergence evidence. Its
output preserves the energy and angular momentum labels required by the
resident two-dimensional master equation.

## Scientific definition

For a reaction channel, let n denote a bound small-amplitude occupation, l a
LAM level (possibly a joint level of coupled torsions), and a a rotational
level in the J sector. The supplied probabilities already contain the
reaction-coordinate dynamics:

    N(E,J) = g_path sum_(n,l,a in J) w_n w_l w_a
             P_n(E - epsilon_l - ZPE_LAM - epsilon_a).

All absolute energies use one reference. The SAM vacuum energy and electronic
barrier belong to P_n and are never multiplied back into N. LAM ZPE is added
once. Rotational weights contain the desired M, spin and symmetry factors;
the assembler adds no extra (2J+1). Path multiplicity is applied once at the
end. The same conventions must be used in the well density of states.

The canonical closure uses the resident positive quadrature owner:

    k(T) = c / Q_R(T) integral N(E) exp[-hc E/(k_B T)] dE,
    N(E) = sum_J N(E,J).

The units of Q_R determine the concentration units of k. Q_R is the complete
reactant partition measure, including its anharmonic, LAM, rotational,
electronic and translational contributions. A single-species partition
function must not be substituted for a bimolecular concentration measure.
The result therefore uses the neutral field name `canonical_rates`.

## Acquisition and resident scientific owners

1. **Native fields.** Prepare minimum, saddle and path fields with the existing
   SMITH/GF/TRINITY ESALC-I operations, including metric derivatives and the
   declared quartic coverage. Use the lowest symmetry common to the reactive
   channel. The unique unstable saddle coordinate is excluded from bound-state
   occupations. LAM coordinates are removed from the SAM inventory.
2. **Local transmission.** TRINITY owns the transition-state normal form and
   Miller transmission. `advanced_tunneling.miller_hdc_frozen_observables`
   already computes energy-resolved observables in the resident SENTINEL
   frozen parallel Wang–Landau measurement. The helper
   `sam_crp_from_frozen_miller` uses that implementation and
   `MicrocanonicalFlux.from_miller`; it does not introduce a second sampler.
   Exact enumeration is permitted for independently tractable small controls.
3. **Resonances, regularization and completion.** Existing TRINITY
   GVPT2/HDCPT2 and regularized polynomial owners define the scalar occupation
   energies. Their evidence must cover the requested occupations and quantify
   every excluded reactive channel. Ground-state ZPE remains the independent
   resonance-free vacuum expression. A finite occupation or action window
   never becomes a complete molecular spectrum merely by changing its label.
   The omitted contribution must be bounded in the requested temperature
   interval. A divergent or descending occupation branch fails qualification.
4. **Deep tunneling.** Obtain channel probabilities from the existing
   SCTST-core/SCT-tail continuation on the physical path, preserving its
   switch, effective mass and common saddle data. A minimum of separately
   calculated SCT and SCTST curves is **not** this continuation. There is no
   default replacement or reference-rate multiplier in this protocol.
   One-coordinate VTST, when requested, minimizes flux over actual alternative
   dividing surfaces and retains those surfaces as separate evidence.
5. **LAM and rotation.** Use validated analytic-fit DVR levels under
   `dvr-sparse-analytic-fit.v1`. A joint LAM spectrum can represent several
   coupled modes; independent spectra state their separability explicitly.
   The resident ROVIB/LOCK asymmetric-top solver supplies the rotational
   energies, without replacing them by a near-prolate approximation. The
   assembler accepts integer or half-integer J with explicit state weights;
   electronic-spin coupling remains the spectrum owner's responsibility.
6. **Assembly.** `matrix_rovib.statistical_convolution.convolve_discrete_measure`
   performs all spectral convolutions using `positive_direct`, preserving
   exact zeros without an FFT low-energy floor. Positive spectral shifts are
   evaluated only inside the supplied SAM energy window. The SAM physical
   threshold certifies zero flux below its lower support. High-energy support
   is truncated and its missing integral must have an explicit bound.
7. **Qualification.** Compare canonical back-integration with independently
   computed channel integrals at all requested temperatures. The independent
   rates must be calculated before assembly, with their own provenance; using
   the assembled CRP to manufacture its expected values defeats this gate.
   Bound occupation truncation, finite LAM/rotor spectra, energy tails, J tails
   energy-grid refinement and WL statistical uncertainty separately. Their summed relative budget must
   fit within the declared tolerance. A caller cannot promote failed closure.
8. **Master-equation handoff.** Construct `ResolvedMicrocanonicalFlux` directly
   from the returned `energy_cm`, `j`, `crp`, `energy_reference`,
   `included_sectors` and `provenance`. Its existing `rates(states)` computes
   k(E,J) with the matching well state measure. No capture rescaling or
   missing J interpolation is introduced. Capture and inner product CRP are
   distinct network objects.

## Versioned request contract

Top-level fields are exactly:

- `schema`: `matrix.kinetics.complete_crp.request.v1`;
- `energy_reference`, `basis_id`, `bound_mode_ids`;
- `sam`: absolute uniform `energy_cm`, SAM-only `crp`, `mode_ids`, `method`,
  `physical_open_threshold_cm`, `already_included_sectors: ["SAM"]`,
  `path_degeneracy_included: false`, common
  reference/basis, `qualification` and `evidence`;
- `lam`: a list, including an explicit empty list when absent. Each item has
  `mode_ids`, ground-relative `excitation_cm`, `weights`, `zero_point_cm`,
  `fit_protocol`, `validated` and `evidence`;
- `rotation`: resolved `blocks` with `j`, `excitation_cm`, `weights`, explicit
  `weights_include_m_degeneracy`, `symmetry_and_spin_included`, and `evidence`;
- `path_degeneracy`;
- `validation`: `temperatures_K`, `log_reactant_partition`, `independent_rates`,
  `relative_tolerance`, `evidence` and one vector per temperature for
  `omitted_occupation_relative_bound`, `omitted_spectrum_relative_bound`,
  `energy_tail_relative_bound`, `j_tail_relative_bound`, `grid_refinement_relative_error`, and `sampling_relative_standard_error`.

Each evidence item declares its owner and upstream artifact SHA-256. These
identities trace the scientific evidence; the assembler validates contracts
and arithmetic, while upstream owners validate the contents of those artifacts.
The request SHA-256 binds every array, certificate and convention to the output.
An upstream certificate is required for reaction-mode exclusion, metric terms,
single ZPE counting, complete occupation domain, regularization, action-domain
validity and quantified channel exclusions. Frozen parallel Wang–Landau also
requires completed measurement, independent replicas and complete energy range.

## Immutability and regression coverage

The new manifest is frozen by the existing KEYMAKER library fingerprint and
catalog v16 / atlas v30. Catalog v15, atlas v29 and all previous protocol
manifests remain intact. `complete_crp_v1.lock.json` pins the assembler and 11
resident transmission, normal-form, HDCPT2, Wang–Landau, ZPE, rotor,
rate-normalization and convolution modules. Its own digest
is bound into the frozen manifest. The entrypoint checks these fingerprints
before every request; modified pinned implementations require a new version.

Regression coverage compares an independent explicit state sum with the
assembled resolved flux, tests absolute-origin invariance, verifies input
immutability and content identity, and rejects double counting, missing modes,
uncertified WL/continuation data, failed canonical closure, excessive tails and
implementation tampering. Existing Miller, shared-statistics and ME flux tests
provide upstream regression coverage. Numerical tests run on Mac Studio.

A validated generic assembler does not certify the OH + C2H4 molecular inputs.
That case requires its actual anharmonic SAM field, physical path continuation
and qualified torsional DVR spectra. The empirical 2.96% ratio is not an input
to this contract and supplies no evidence for the missing molecular CRP.

Run through KEYMAKER: `matrix-keymaker --kinetics-complete-crp request.json`.

## Theoretical references

The local normal-form transmission follows Miller, Hernandez, Handy,
Jayatilaka and Willetts, *Chemical Physics Letters* **172**, 62–68 (1990),
[DOI: 10.1016/0009-2614(90)87217-F](https://doi.org/10.1016/0009-2614(90)87217-F).
The equivalent canonical representation and its relation to the channel
integral follow Hernandez and Miller, *Chemical Physics Letters* **214**,
129–136 (1993),
[DOI: 10.1016/0009-2614(93)90071-8](https://doi.org/10.1016/0009-2614(93)90071-8),
and Hernandez, *Journal of Chemical Physics* **101**, 9534–9547 (1994),
[DOI: 10.1063/1.467985](https://doi.org/10.1063/1.467985).
These relations justify canonical back-integration as a closure test for the
same model. They do not equate a local saddle expansion with a globally
qualified deep-tunneling transmission, which is why path continuation and its
upstream evidence are explicit in this protocol.
