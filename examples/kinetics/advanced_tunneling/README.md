# Synthetic ESALC-I advanced tunneling examples

These five requests exercise the KEYMAKER native-field adapter:

```sh
keymaker --kinetics-tunneling examples/kinetics/advanced_tunneling/sct.json
keymaker --kinetics-tunneling examples/kinetics/advanced_tunneling/zct.json
keymaker --kinetics-tunneling examples/kinetics/advanced_tunneling/miller.json
keymaker --kinetics-tunneling examples/kinetics/advanced_tunneling/miller_hdc_enumeration.json
keymaker --kinetics-tunneling examples/kinetics/advanced_tunneling/miller_hdc_wang_landau.json
```

The examples are synthetic two-coordinate barriers, not molecular reaction data.
Their ESALC-I chart has identity G, zero G derivatives, one unstable direction
and a 200 cm−1 transverse oscillator. Electronic barrier energy is 1000 cm−1.
SCT/ZCT uses a prescribed finite parabolic barrier segment; the endpoint
thresholds are part of this truncated toy model. Its `asymptotes_confirmed`
assertion does not establish physical asymptotes for an actual reaction.
Miller/HDC uses a declared finite action window and a two-quanta occupation
cutoff. Rates demonstrate the numerical contracts, not molecular predictions.

For molecular use, replace the full native field, physical path endpoints,
transverse constrained fields and reactant partition function together.
All share one coordinate identity, isotope specification and energy origin.
Anharmonic ZPE uses ground-only perturbation theory. HDC regularization belongs
to the excited-state model sampled with Wang–Landau.

To add HDC/Wang–Landau CVT to SCT, provide `temperatures_K` and
`transverse_sampling` at request level. The latter contains
`log_reactant_partition`, `max_total_quanta`, `replicas`, `seed`, and optional
`sampling_controls`/`path_degeneracy`. The path must include `transverse_fields`;
optional `path.hdc_controls` contains `alpha` and `beta_cm2` for excited states.
Do not also provide `classical_rates_s1`: CVT computes those rates from the
sampled partition functions. The ZPE remains independent of these HDC controls.

See `docs/protocols/kinetics-esalc-tunneling.md` for units, equations and limits.
