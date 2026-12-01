# Native harmonic vibronic increment — 2026-10-20

Implemented in TRINITY and exposed through LOCK. The common input is a frozen
nonredundant ESALC chart and the two native harmonic F/G fields. The existing
Wilson-GF solver supplies state-specific modes and metrics. No Cartesian
normal-mode substitution or orthogonal-polar approximation is made to the
internal-coordinate map.

- TI: normalized Gaussian/Hermite recurrences, linear HT insertions, retained
  FC/HT interference, finite-temperature initial populations, class/quanta/
  state/transition/cache budgets, exact strength sum-rule coverage. No
  renormalization hides incomplete progressions or missing thermal populations.
- TD: independent analytic thermal Gaussian contraction, not a finite-state
  sum or Fourier-transformed TI progression. Determinant phases use the
  analytic unit-disk logarithm. Time chunks respect a declared workspace budget.
  Carrier-demodulated Fourier spectra include Gaussian/Lorentz dephasing,
  time-window and aliasing diagnostics and retain negative-density diagnostics.
- Both absorption and emission transform coordinates, displacement, transition
  dipole and its derivative consistently. Stable vertical quadratic expansions
  include the minimum/energy shift and the linear-property reference shift.
- `matrix trinity vibronic` and `matrix lock vibronic` call the same service,
  with an explicit request schema and serializable real/imaginary correlations.
  Incomplete requested internal controls return exit status 2 with the result.

The illustrative two-mode ESALC fields produce 660 TI lines. Captured strength
is 0.9999999999982 of the exact sum rule. Independent TI/TD correlation and
broadened-spectrum integral differences are about 1.9e-12. The coordinate map
has orthogonality error 0.0444, exercising the retained distinct Wilson metrics.
The spectrum and residual figure are saved alongside this report.

Deterministic checks include the displaced-oscillator Poisson progression,
HT activation of a forbidden Condon band, thermal hot bands, complex transition
properties, absorption/emission TI/TD agreement, coordinate and mode-sign
invariance, stable vertical expansions, both CLI aliases, explicit precision/
budget failures, and a 20-mode TD calculation through the native TRINITY field
adapter without level enumeration.

- Broad numerical/GUI regression: **768 passed in 52.95 s**.
- Final targeted tests: **18 passed in 1.34 s**.
- Ruff, whitespace and request-schema checks pass.

L718.F and its local keyword guide were inspected as references; FCclasses3
and the published TI/TD methodology were reviewed through primary sources.
No reference-program source is distributed. These results do not establish
complete numerical or feature equivalence with GDV or FCclasses3. The service
returns raw electric-dipole strengths for harmonic two-state models; it does
not claim absolute optical cross sections, nonadiabatic/anharmonic dynamics,
rotational contours or molecular accuracy from these illustrative fields.
Time-window checks alone do not certify time-step/aliasing convergence.

Reproduction and conventions are in `docs/TRINITY_vibronic_harmonic.md` and
`examples/trinity/esalc_vibronic/`. No QM jobs, remote synchronization, manuscript
changes, commits or pushes were made for this increment.
