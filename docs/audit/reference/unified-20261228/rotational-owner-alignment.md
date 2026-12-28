# Shared body-fixed angular and transition-vector convention

The user authorized removing the extra conjugation in the transition-vector
adapter on 28 December 2026. The retained native rotor Hamiltonian, angular
operators and rigid-rotor dipoles remain unchanged.

The preceding six-representation diagnostic records body-vector commutator
errors of 3.16–3.46 and frame-covariance errors of 0.26–0.48 with the adapter.
Using the existing native dipoles directly gives maximum errors 4.45e-16 and
2.01e-16, respectively (`body-vector-owner-diagnostic.json`).

`body_fixed_direction_cosines` now uses those same existing native matrices.
The 49-test control group passes, including Watson's commutators and controlled
published-reference cases, transported-state covariance, the normal-coordinate
HW Taylor check, torsion-pair fitting and archived-protocol preservation.
Another 55 controls pass for HW operators, fundamental responses, native-rotor
covariance, NAC conversion and native-build prerequisites.

The two latter interface checks preserve their production owners. The native
build test patches NumPy where it is imported, rather than assuming a module
global. The NAC check accounts only for the a-priori floating-point dot-product
bound 8 epsilon |a| |B| at an analytically cancelling component; electronic
NAC denominators, gaps, nonzero references and physical thresholds are intact.

The historical catalog check follows the already approved archive registry
for CRP v1 and still requires its original exact SHA-256. The active CRP v2
and frozen v1 bytes are unchanged. ARCHITECT's torsion-pair selector imports
the existing matrix_qm fit owner directly instead of its compatibility facade;
no fit function, coefficients or selection rule changes.
