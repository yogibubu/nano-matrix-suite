# Independent-state reference completion for coupled AS/AH spectra

User authorization, 28 December 2026: solve the AH memory failure and converge
both AS and AH from the independent references, preserving the model, numerical
tolerances and checkpoints. Owner: `matrix_trinity.independent_reference_workflow`.

The source request remains the complete v16 common-frame quadratic Hamiltonian.
For every electronic state, diagonalize its supplied adiabatic potential and
kinetic matrices and translate to its own quadratic minimum. These are actual
independent-state vibrational eigenfunctions, including all mode mixing and
state-dependent frequencies. The A2 auxiliary surface remains the same VH
quadratic in the independent and coupled models. No DVR is introduced.

The electronic Hamiltonian acts as an identity on the auxiliary initial-state
oscillators. Its matrix elements therefore vanish exactly between different
auxiliary occupations. Store rectangular Gaussian coupling blocks only within
each conserved sector, and propagate those sectors separately. This removes
the dense square of the complete thermofield space without a coefficient
cutoff, matrix-element approximation, or change in temperature.

Use the registered Gaussian recurrences and the existing stationary quadrature.
The independent finite-basis spectrum is a complete line sum. The observable
is `rho_exact_independent + rho_coupled_basis - rho_independent_basis`, with
both coefficients fixed at one. Both finite terms use exactly the same basis.
The numerical priorities include both original and response-subtracted optical
fields; they select functions, never change the physical operators.

The exact independent reference must carry the original source-request hash,
include every electronic state and pass the original time-step qualification.
The original resource limits, broadening, quadrature and basis tolerances
remain mandatory. Optical completeness, correction convergence and negative
area are checked separately, before normalization for display. No missing
strength is renormalized or negative density clipped. Each new representation
has a separate checkpoint identity. All previous checkpoints remain immutable.

Verification includes linear Gaussian matrix elements against direct
quadrature, Hermiticity, a thermal spectrum against a separate physical
eigensystem and explicit Boltzmann sum, original-owner profile agreement,
matched-reference rejection tests and checkpoint reuse. Molecular convergence
is a separate required gate; passing unit tests or launching is not completion.
