# General spectral-pair kinetic qualification

Owner APIs: `matrix_trinity.joint_spectral_tail`,
`matrix_rovib.subspace_transport`, `matrix_kinetics.spectral_replay`, and
`matrix_kinetics.molecular_qualification`.

The existing KeyMaker action `kinetics.molecular_qualification` uses
`run_molecular_qualification`. It accepts the additional request schema
`matrix.kinetics.spectral_qualification_request.v1`; the existing same-level
request and its behavior are unchanged. No molecule-specific rule is embedded
in these owners.

## Frozen inputs and scope

Follow `dvr-sparse-analytic-fit.v1`: reuse an explicitly approved finite sample
set, retain reserved coefficient checks and input hashes, evaluate dense DVR
nodes only from the fitted function. Numerical refinement never acquires PES,
electronic, Hessian or IRC points. Heavy work runs on a verified remote host.
Keep completed checkpoints and reject mismatched identities.

1. Qualify reserved fit errors, the kinetic metric and the absence of lower
   spurious wells in the declared fitted domain. State separately whether the
   functional family was chosen before or after inspecting reserved points.
2. Follow the fixed Hermitian operator with `continue_spectral_coupling`,
   selecting every label used by the largest tested table. Check initial-step
   refinement and a second modal basis. Retain physical eigenvalues, including
   inside transported spans. Unresolved individual labels must not be repaired.
3. Use `pair_spectral_residual` to subtract the common local quadratic energy
   fixed by the six occupations with total quanta at most two. This prevents
   counting the acquired local coupling twice.
4. For a complete occupation model, add a
   `BoundedPairSpectralCorrection` to its existing coercive energy. Every mixed
   coefficient remains. The residual holds its edge value outside the table;
   its boundedness preserves coercivity. Check the full energy's linear lower
   bound and repeat the observable at two or more table sizes **using the same
   transported labels**. Vary the label cohort separately.
5. Reuse frozen Wang–Landau state-count weights. A changed excitation energy
   changes the Boltzmann factor, not the count of that state. Include the exact
   low band once, preserve all states and regenerate density/number of states
   with the same corrected energy. No new WL adaptation is needed for this
   bounded perturbation within the covered measure; retain the inherited
   missing-energy bound multiplied by `exp(-beta*minimum_residual)`.
6. For the declared rigid channel-shift approximation, add the same residual
   to the entire path potential and the local core energy. Keep mass, slopes,
   transmission shape, LAM and rotational convolution, and reactant denominator
   unchanged. `shift_canonical_channel_integrals` applies the exact identity
   `I_new(beta)=exp(-beta*delta)*I_old(beta)` only if the channel endpoint
   threshold exceeds the fixed reactant floor before and after the shift.
   Otherwise reject replay and recompute that canonical integral. This identity
   does not establish that the physical higher-order residual is constant along
   the IRC. Propagating a nonconstant residual requires a separate path model.

## Automatic decision

Supply positive rates at ordered temperatures, explicit units and model scope,
source hashes, and the following evidence:

- maximum reserved fit error;
- minimum metric eigenvalue;
- minimum successive overlap probability for all selected labels;
- minimum certified full-energy linear bound;
- table, modal-basis and state-transport rate controls.

Additional controls are checked too. Each control can supply a candidate rate
array relative to the selected result, or an explicit `candidate_rates` /
`reference_rates` pair to isolate a different common baseline (for example
label-cohort variation at fixed table size).

The caller freezes tolerances before using the result. Defaults retain the
existing molecular qualification numerical budget: 1% relative rate change;
the fit/overlap defaults are 10 cm^-1 and 0.90. Every gate is reported
separately. Missing evidence prevents promotion. A successful result qualifies
this numerical model, not absolute molecular accuracy or an unsupplied full
variational spectrum. No input is clipped, sorted into new occupation labels,
or changed to obtain a pass.
