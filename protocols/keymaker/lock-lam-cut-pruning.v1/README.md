# KEYMAKER protocol for LOCK cut-product pruning

`lock-lam-cut-pruning.v1` is registered by identifier. Its numerical
owner is `matrix_rovib.lam_pruning_protocol`. It takes a SHA256-pinned
LOCK or TRINITY surface and a finite list of product counts, J values,
observable tolerances and retained LAM states. The surface, metric,
scalar terms, and quadrature remain fixed throughout the test.

The protocol compares the unpruned solution and the pruned solutions.
For every pruned basis it also compares independent rotational
diagonalizations with symmetry-based reuse. A count qualifies when
the observables and rotational spectra pass at that count and are
confirmed on a genuinely larger retained basis. Completed stages can
be resumed in the same output directory using the frozen request.

## Methoxyacetaldehyde reference

`methoxyacetaldehyde_lock_grid.npz` contains the archived hybrid
electronic surface and kinetic fields for the methyl phase and
skeletal displacement, sampled on one common LOCK quadrature. There
are 45 periodic methyl points and 25 interior confined points. The
effective potential includes spectator ZPE and the geometric scalar.
The input selects every eighth methyl point from the archived
120-point symmetry period and uses cubic interpolation from the
archived Gauss–Legendre grid in the skeletal coordinate. The archive's
original Fourier–sine calculation and this LOCK quadrature have
different discrete primitive spaces.

The request freezes 27 contracted LAM states and J = 0–4. Its
observables include the ground-state A/E gap, the signed differences
corresponding to each of the three resolved A/E doublets, and the
separation between the two E components reported as blended. It
sets the rotational symmetry check at 1 Hz. The supplied Oracle
report accepts 320 products per sector out of 375, with confirmation
at the larger counts. The gap changes by about 0.0694 kHz and the
largest change among the three resolved splittings is about
0.00091 kHz. The E–E separation changes by about 0.00495 kHz.
The rotational reuse check gives a maximum difference of 0.096 Hz
at the accepted count.

Run the pinned example on the host declared in its request:

    python -m matrix_rovib.lam_pruning_protocol \
      protocols/keymaker/lock-lam-cut-pruning.v1/methoxyacetaldehyde.json \
      --outdir methoxy-cut-qualification

The result is `qualification.json`. The example uses the existing
electronic surface. Domain and grid convergence and comparison with
measured line intensities are separate qualifications.
