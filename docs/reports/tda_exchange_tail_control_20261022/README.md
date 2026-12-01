# Onsite-preserving exchange-tail control

This auxiliary Oracle study keeps `a_SR=0.9*a_GS` on every atomic onsite term,
and uses `gammaK=gammaOhno*[a_SR+(1-a_SR)*erf(omega*R_AB)]` between atoms.
For positive omega its asymptote is 100% exchange. It is a phenomenological
control, not the Gaussian-integral range partition used by the main study.

| omega / bohr^-1 | Training MAE / eV | External MAE / eV |
| ---: | ---: | ---: |
| 0 | 0.4727 | 0.4466 |
| 0.005 | 0.4868 | 0.4886 |
| 0.020 | 0.6229 | 0.6725 |
| 0.050 | 1.0399 | 1.1250 |
| 0.100 | 1.6887 | 1.8250 |

All rows use the same 30 training and 34 assigned external states. There are
160 new full-space solves. This control also worsens the pooled MAE when the
short-range coefficient is held fixed. Moreover, effective atom-pair exchange
matrices become indefinite in some references from omega=0.02 onward
(minimum eigenvalues over the sample: -0.00125, -0.01696 and -0.04721 hartree
at omega=0.02, 0.05 and 0.1). Such profiles cannot be treated as a guaranteed
positive Coulomb integral model. They are not adopted.

State data, numerical checks and frozen formula are in `cases/`, `summary.json`
and `protocol.json`. Run `qualify_tda_long_range_exchange.py --tail-only` and
`summarize_tda_long_range_exchange.py --tail-only --plot` in the same isolated
Oracle root as the main study. No production source is changed. QUEST sources,
unresolved targets and attribution are those of the main frozen benchmark.

![Tail-only control](long_range_sensitivity.png)
