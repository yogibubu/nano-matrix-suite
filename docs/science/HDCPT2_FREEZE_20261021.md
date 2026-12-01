# Enhanced HDCPT2 scientific freeze, 21 October 2026

This commit closes the software scope used by the first HDCPT2 Letter:

- explicit effective X and optional falling-cubic Y energies;
- declared semidiagonal/full mechanical fields, generic electrical derivatives;
- bounded initial nuclear frames, same-Hamiltonian residual refinement, and
  branch/subspace energy/operator transport;
- stable-channel saddle normal forms and fixed-action transverse statistics;
- certified Q/U/Cv occupation domains and independent bounded canonical sampling;
- compiled parallel independent and replica-exchange windowed Wang–Landau paths;
- frozen-only measurement, microcanonical callback observables, checkpoint reuse,
  energy-cut status guards, and separable rotor convolution.

The focused qualification is recorded in
`docs/science/qualification/hdcpt2_20261021.txt`: 70 passing cases. Molecular
inputs, source hashes, environment, independent reference results and complete
sampling checkpoints accompany the HDCPT2-extension manuscript repository.
The evidence distinguishes finite-matrix agreement from force-field accuracy,
scalar energy continuity from basis-gauge transport, and domain certification
from sampling precision. Original APIs retain their declared formulations.

No hot-band transition-strength accumulator, complete high-temperature spectrum,
or radiative cooling cascade is included in this freeze. Those belong to a
separate development and manuscript. No new QC jobs, push, remote synchronization
or additional numerical benchmark is part of the closure.
