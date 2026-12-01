# Intensity-aware resonance selection: vp2td-intensity-v1

This profile extends the pair selection of the VP2TD polyad protocol v2.
Select it explicitly with `resonance_policy="intensity"` in the fixed or
adaptive SONIC/ESALC solver, or the complete-field KeyMaker ESALC-I driver.
Existing default policies and the `gdv` comparison profile retain their
previous meaning. Complete quartic coverage is required for the combined
Fermi/Darling–Dennison calculation; unavailable derivatives are not zeros.

Reference: Q. Yang and J. Bloino, J. Phys. Chem. A **126**, 9276–9302 (2022),
[doi:10.1021/acs.jpca.2c06460](https://doi.org/10.1021/acs.jpca.2c06460).
The dual energy/coefficient principle follows this reference; the exact-pair
energy scores and generalized directed screening below are our extensions.

## Pair decisions

Let delta be the absolute harmonic energy difference and v the absolute
actual coupling, including oscillator occupation factors. Define
`s = 2*v*v / (hypot(delta, 2*v) + delta)`, with `s(0,0)=0`.

| Pair class | Gap window | Energy test | Wavefunction test |
| --- | ---: | --- | --- |
| Fermi 1:2 | 200 cm^-1 | `s*s/delta >= 1 cm^-1` | `abs(W)/delta >= 0.1` |
| DD 1:1, 2:2, 1:3 | 100 cm^-1 | `s >= 1 cm^-1` | `max(abs(C2_ab),abs(C2_ba)) >= 0.3` |

Within the window, either test selects the pair. For Fermi, the energy score
is exactly the difference between the PT2 and isolated-pair exact energy
shifts. Its weak-coupling limit is the Martin index. For DD the energy score
measures the shift omitted when that off-diagonal second-order term is not
diagonalized. These scores are not collective-polyad error bounds.

`C2_ab` is the directed second-order wavefunction numerator divided by the
signed harmonic gap. Its cubic part uses existing sparse shared virtual
connections with source denominators. Already selected Fermi channels are
deperturbed and their folded `-A H1_PP` term is included using the other,
nonresonant denominator. No clipping of a divergent inverse denominator is
used. The quartic potential and kinetic contributions are included. The
Hermitian DD element is the mean of the two directed numerators. Replacing
both coefficients by this mean divided by the gap loses information and is
not the implemented test.

Exact/near degeneracy with a nonzero numerator selects the pair. Jointly
zero numerators/coupling do not select it. The numerical zero is 1e-12 cm^-1,
separate from physical selection thresholds. No ratio to a band intensity
is taken. This applies equally to hot-band partners.

Override the three positive finite thresholds through:

```python
result = solve_sonic_gvpt2_adaptive(
    field,
    resonance_policy="intensity",
    resonance_criteria={
        "energy_tolerance_cm": 1.0,
        "first_order_limit": 0.1,
        "second_order_limit": 0.3,
    },
    energy_tolerance_cm=0.01,  # target convergence between shells, distinct
    max_total_quanta=4,
    max_mode_quanta=4,
    polyad_excluded_modes=torsional_mode_indices,
)
```

## Graph, properties, and record

The existing targets, 4/4 variational caps, DVR exclusions, symmetry/gauge
transport, and target-only shell convergence remain in force. Higher
operator-connected virtual states are retained. Both initial and final
hot-band states use second-order property transport.

Accepted direct state pairs are recorded independently of numerical matrix
entries, including when contributions cancel in the final coupling. This
record accompanies the variational block and its coordinate-gauge transport.
Property dressing does not infer all-to-all exclusions from connected
component membership. Nonzero completion couplings within a block also
participate in its property exclusion mask as in the existing protocol.

`result.diagnostics["resonance_screening"]` stores the version and actual
thresholds. Each evaluated in-window candidate records energy/coefficient
scores and individual decisions; DD records both directed numerators.
Numerically divergent scores use a pole flag and `None`, not an invented
finite denominator. The human-readable report includes these decisions.

## Verification

`tests/test_trinity_resonance_screening.py` checks the printed Eq. 19 of
Yang–Bloino, direct finite-HO matrices with and without metric derivatives,
all DD classes, hot occupations, exact degeneracies, folded Fermi channels,
Hermitian cancellation, direct masks, and adaptive selection.

The manuscript SI section “Energy- and wavefunction-controlled resonance
selection” gives the equations and thresholds. Its H2CO archived-field
integration check is reproduced by `scripts/check_resonance_screening_h2co.py`
in the manuscript repository; no new QM calculation is needed.
