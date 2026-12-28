# Global capture fit: all-point exclusion amendment v1

Authorization: the user explicitly approved “Sì: tutti i punti, con verifica
per esclusione”. This amends only the data roles and validation procedure of
`capture-global-radial-angular-v1`; its physical functions, kernel, coefficient
solver, parameter grid, tolerances and asymptotic window are retained.

All acquired configurations enter the final coefficient fit: 316 CH3OH + OH,
424 H2S + OH, and 424 syn-vinyl-alcohol + CN. Original source bytes, identifiers
and legacy role arrays remain unchanged and fingerprinted. Former controls
are now construction data, not independent validation.

For every one of the same 24 parameter candidates, independently omit each
complete configuration and its symmetry orbit. Also omit each entire acquired
radial ray, including former controls geometrically on that ray. The existing
geometric ray membership tolerance is 1e-7; symmetry-orbit grouping uses the
existing 1e-10 descriptor tolerance. No target values determine membership.
Refit both the nonnegative physical coefficients and energy–gradient kernel
residual on every retained subset; recompute their native normalization and
column scales from that subset. No held-out configuration contributes to its
own coefficient solve. Fixed charge parameters retain their frozen provenance;
exclusion errors are conditional on that fixed component.

The candidate score is the mean of the same Huber score, applied to each
exclusion scenario's RMS error normalized by 1e-4. The finite grid and tie
rules remain unchanged. Scores may rank failed candidates for diagnosis;
a small relative rank is not an accuracy qualification. Require maximum
energy error <=1e-4 Eh and maximum projected-gradient error <=1e-4 Eh/bohr
on the all-point fit, every single-configuration exclusion and every whole-ray
exclusion. Retain the original radial shape tests. No candidate is released
for VRC or MD by this benchmark alone; full force/domain qualification is
still required.

The CH3OH + OH positive reference must pass before transfer to the other two
systems. Stop after the finite grid when it fails; no automatic expansion of
regularization, resolution, data or budget. No new QM is authorized.

The executed CH3OH geometry grouping yields 316 single-configuration and six
whole-ray exclusions: 322 exclusions plus one pooled fit for each candidate,
7752 coefficient solves in total. Completed coefficient solutions and deletion
reports are reused on export resume. The `--finalize-only` path requires all
24 complete coefficient/deletion checkpoints and refuses missing checkpoints;
it does not authorize or perform new fits. Separate export provenance retains
the original numerical driver's fingerprint.
