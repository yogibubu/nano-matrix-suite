# Matched VG, VH and AH thermal controls

KeyMaker `sati-coupled-thermal-vibronic.v6` extends the existing full-initial-trace owner to VG. Earlier request versions and manifests retain their original contracts.

`matrix_trinity.local_lvc_dvr.vertical_gradient_dvr_partition` takes a qualified VH partition at S0 geometry, sets the adiabatic curvature and kinetic metric to those of S0, and removes the retained electronic-state response exactly once before explicit coupling. The supplied gradients, optical operator, electronic gauge, coordinate map and finite DVR acquisition remain identified. This is the VG approximation for the small-amplitude modes with the same independently fitted promoted potential.

`harmonic_fields_from_local_partition` restores all original initial normal coordinates by the inverse canonical transformation for the entirely harmonic control. Its scalar coefficient factor carries no physical DVR mode. Requests therefore supply an empty promoted-coordinate list and mark the fit/DVR-only qualifications as `NOT_APPLICABLE`. The owner independently checks the VG curvature and metric, the scalar factor and the absence of hidden DVR interactions.

The 31 passing Oracle tests cover independent physical Boltzmann spectra, FC/HT sources, canonical round trips, finite-difference electronic curvature reconstruction, unchanged legacy contracts, both VG routes, checkpoint reuse and registry integrity. The separate eight-thread execution qualification reproduces all four third-budget AH/VH profiles within 4.46e-10 relative integrated difference; production resumes verified checkpoints with unchanged models and thresholds.

These implementation checks do not certify convergence of a molecular spectrum. Completed finite-basis calculations that fail the declared profile criterion remain `numerical_controls_pending`. In particular, the harmonic VG responses at the tenth original basis budget do not yet meet the 0.5% basis criterion. The subsequent state-displaced pilot is an explicitly approved numerical representation, with its own qualification and checkpoints.
