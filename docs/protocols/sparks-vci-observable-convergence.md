# Observable convergence of a selected VCI photoionization window

The physical Hamiltonian, composite-field receipt, continuum amplitudes,
derivative frame, energy origin and linewidth remain fixed. Electronic
acquisition is not part of this numerical convergence procedure. Retained
spaces are nested and checkpoints preserve the accepted states.

Use `scripts/evaluate_sparks_variational_window.py` to contract all retained
final eigenstates within six Gaussian linewidths of the requested window.
The initial ground vector and all supplied modes enter the full two-surface
Gaussian contraction. Linear forces and native cubic/quartic terms remain
present. No stationary-reference replacement is made.

For a Gaussian standard deviation of 50 cm^-1, compare consecutive profiles
on the same physical axis, without translating or rescaling them. The stopping
criteria are 3 cm^-1 for resolved band maxima, 5% for integrated strengths of
resolved groups, and 2% for the absolute profile L1 difference divided by the
reference window area. Reference maxima with at least 1% prominence and the
intervening minima define fixed groups. Groups carrying less than 1% of the
window area remain in the profile test. Vary the initial and final spaces
separately to expose compensating errors. An unchanged space cannot pass a
convergence test. Individual resonant eigenvector identities are diagnostic;
they are not a stopping requirement.

The exact initial operator strength and its projection onto the entire retained
final product basis are reported separately. Window stability is a numerical
comparison of the supplied finite-space spectra; it is not a bound on omitted
molecular intensity or an electronic/potential-model error estimate.

The optional `--check-td` control compares an independent Chebyshev propagation
of the complete retained Hamiltonian with its full eigenstate sum. The same
projected FC+HT source vectors are used, with no physical channel truncation.
The propagation tolerance is 1e-6; a relative maximum correlation difference
below 1e-5 checks the contraction and propagation on that finite Hamiltonian.
