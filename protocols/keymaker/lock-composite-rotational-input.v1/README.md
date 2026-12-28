# Composite quantum-chemical rotational input

Use this protocol for LOCK molecular rotational predictions and QM predicates.
The equilibrium reference is the BDPCS3 bond-corrected DPCS3 geometry.
B3LYP/6-31+G(d) supplies the mode-resolved vibration–rotation constants.
Extract the alpha rows with the Gaussian adapter.

Express the tensors in the same ordered isotopic molecular frame. The
passive correction is minus one half the sum of the alpha rows outside
the explicit large-amplitude space. The explicit modes contribute
through the contracted Hamiltonian. Keep the geometry, force-field,
mode-partition and axis-map provenance. If a required input is absent
or incompatible, report the missing item. A different electronic
recipe requires explicit approval and a distinct protocol version.

Assemble the already acquired inputs with:

    keymaker --assemble-composite-rotational-input request.json

Use request schema matrix.lock.composite_rotation_request.v1 with the
following fields:

- equilibrium_level (BDPCS3) and equilibrium_tensor_MHz (3 by 3).
- vibration_rotation_level (B3LYP/6-31+G(d)) and harmonic_frequencies_cm1.
- alpha_rows, with mode, a_MHz, b_MHz and c_MHz for each mode.
- alpha_axes_in_equilibrium_frame, with the B3LYP axes as columns.
- explicit_modes, with one-based source indices. Use an empty list
  for a semirigid calculation.

The result gives the equilibrium tensor, passive correction and combined
tensor in MHz, with the protocol and request checksums. A fit in another
effective representation must transform the rotational operator before
comparison. The assembly command schedules no electronic jobs. Published
Hamiltonians retain their published parameters for implementation checks.
