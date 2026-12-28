# AS/AH restart from state-displaced reference functions

User authorization: 28 December 2026, restart the pyridine convergence using
the independent reference as a better basis. `v17` preserves the full `v16`
AS/AH, NAC and FC/HT coefficient fields, MC-DFT anchors, temperature,
broadening, resource limits and convergence tolerances.

The existing SATI state-displaced harmonic assembler uses the stable S0
reference frequencies and state-specific force-balance centres. Complete
state curvatures, metrics and mode mixing remain explicit in the operator.
Thus this first restart reuses the independent-state displacements as a
numerical preconditioner; it does not assert a complete state-specific AH
eigenbasis. The auxiliary VH state retains its signed potential without
inventing an auxiliary minimum. Gaussian interblock integrals and exterior
ladder moments are evaluated by the existing owners.

The existing optical-source completion retains the exact FC/HT source span
as additional vectors, without amplitude renormalization. A scalar algebraic
identity represents no DVR degree of freedom. Old coefficient-space caches
are immutable; new basis vectors have a separate cache identity. Source,
Hamiltonian and independent small-system profile controls are required before
application. A trial or launch is not molecular spectral convergence.
