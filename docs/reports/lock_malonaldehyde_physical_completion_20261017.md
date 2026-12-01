# LOCK malonaldehyde physical completion — 2026-10-17

## 1. Frozen implementation increment

Commit `0010c60e4` freezes the sparse coupled-$F$ solver, selected-$K$ NOFC,
Born--Huang accounting, local-channel catalog API, and non-Abelian two-LAM
qualification. This report records the corrected malonaldehyde production
reduction and its independently reproducible artifacts.

## 2. Production tunneling coordinate

The production Hamiltonian starts from the Bowman $Q_{im}$ construction. A
fixed rectilinear mass-scaled imaginary transition-state normal coordinate is
scanned while the orthogonal modes are relaxed. The multichannel extension
retains one rectilinear transverse coordinate and contracts the remaining bath.
The kinetic operator uses the constant rectilinear masses and omits the variable
effective mass and VAM of the relaxed manifold, as in the basic Bowman
approximation. The order-four DVR
splitting is `19.052816 cm^-1`. Second-order 1-, 4-, 8-, and 16-channel values
are `19.224868`, `19.175031`, `19.145087`, and `19.136496 cm^-1`; every channel
calculation reproduces the archived Hamiltonian to better than
`6e-11 cm^-1`.

## 3. Induced-metric negative control

The mass-weighted Cartesian audit gives a maximum normalized metric coupling
between the two explicit coordinates and the six contracted local modes of
$3.97\times10^{-14}$, so the local contraction is separable to numerical
precision. Applying the metric induced on the curved relaxed manifold gives
`4.177208 cm^-1`; geodesic-grid extrapolation gives `3.09517(251) cm^-1`.
These values diagnose the known failure of MEP arc length for malonaldehyde and
are not used as the physical prediction. The edge-flux implementation remains
gauge covariant and counts the Born--Huang defect exactly once.

## 4. GDV dipole-moment surface

The symmetry-reduced B3LYP/6-31+G(d) DMS uses 30 rectangular training points
and 20 independent validation points. Validation RMS is `0.004388 D`, maximum
absolute error is `0.014266 D`, and PI covariance closes to
$1.9\times10^{-14}$ D. A calculation on `mac-studio` verified the migrated GDV
execution path. No further job was submitted to ORACLE after migration.

## 5. Spectrum and experiment

The DMS contracted with the production $Q_{im}$ wavefunctions is Hermitian to
numerical precision. The physical catalog through $J=15$ contains 7304 lines
above a relative intensity threshold of $10^{-6}$. A blind, zero-fit comparison
to 21 resolved parent-preserving CDMS rotational lines through $J=3$ gives RMS
`277.170 MHz`, mean residual `+185.507 MHz`, and maximum absolute residual
`586.124 MHz`. Three tunneling-changing lines give RMS `35067.048 MHz`.

The QM tunneling gap is `571189.043 MHz` (`19.052816 cm^-1`); the global
spectroscopic fit gives `647046.267 MHz` (`21.583140 cm^-1`), a `+13.2806%`
refinement. The complete 58-parameter fit gives training RMS `0.048010 MHz`,
deterministic in-range holdout RMS `0.060695 MHz`, and untouched $J=51$--60
RMS `0.431789 MHz`. The hierarchy still selects octic Watson plus RAS8.

The independently regenerated NPZ is byte-identical to the frozen artifact, and the end-to-end validator passes 23 of 23 checks.

## 6. Automatic coordinate handoff

SMITH now derives the mass-scaled rectilinear $Q_{im}$ coordinate from a
certified index-one Hessian without molecule-specific labels. ORACLE supplies
the point group and Cartesian symmetry actions; the malonaldehyde coordinate
has characters $(1,-1,1,-1)$ in the recorded $C_{2v}$ operation order and unit
mass-metric overlap with the archived mode. Isotopic masses are inputs to the
coordinate construction, so isotopologues rebuild the direction and curvature.
LOCK consumes this versioned contract with a constant kinetic coefficient, zero
induced geometric scalar, and omitted VAM. Periodic coordinates and saddles with
more than one negative mode fail closed.
