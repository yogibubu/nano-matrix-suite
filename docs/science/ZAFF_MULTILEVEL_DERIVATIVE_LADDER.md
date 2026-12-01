# ZAFF same-geometry L0/L1/L2 derivative ladder

ARCHITECT accepts three ordered level combinations:

| Contract | Common `0,±h` data | Derivative coverage |
|---|---|---|
| L0+L1 | L0 gradient + Hessian; L1 energy + gradient | L0 full cubic and semidiagonal quartic backbone; L1 harmonic diagonals, semidiagonal cubics, diagonal quartics |
| L1+L2 | L1 energy + gradient; L2 energy; L2 reference gradient | complete L1 harmonic matrix and semidiagonal cubics; L1 diagonal quartics; L2 diagonal cubics |
| L0+L1+L2 | union of the preceding data | L0 backbone, L1 local replacements, L2 diagonal cubics |

The optional L2 `±2h` energy-only extension replaces the diagonal quartics by
L2 values. It is not part of the default point count.

For an exact symmetric L1 stencil, define

```text
A = [g_j(+h)-g_j(-h)]/(2h)
B = [E(+h)+E(-h)-2E(0)]/h²
```

Then `H_jj = 2B-A` and `K_jjjj = 12(A-B)/h²`. The implementation uses a
three-point Hermite interpolant so the same identities remain valid for the
slightly nonuniform achieved SONIC displacements.

At displaced L0 points, the Cartesian Hessian is transformed only after the
analytic chain-rule term `sum_a g_a B'_a` has been removed. The sparse B′
contract is shared by ARCHITECT and TRINITY. Missing tensor sectors are encoded
as unavailable (`null`), never as numerical zeros.

Completed local-SONIC tensors are available at the public runtime boundary:

```bash
architect evaluate complete.zaff.json point.xyz --xyzin molecule.xyzin \
  --property energy --property gradient --property hessian
architect validate complete.zaff.json --xyzin molecule.xyzin --json
```

The runtime replaces supported diagonal Taylor terms by their serialized
physical Morse, inverse-power/SPF, cosine-angle or out-of-plane kernels. Terms
still awaiting a scan remain explicit Taylor fallbacks. Promoted coupled terms
are then added without their already-present harmonic contribution. The
instantaneous Wilson matrix and its sparse analytic derivative provide the
Cartesian gradient and Hessian chain rules.

## SURVIBTM-derived surface bases

The modern ZAFF basis library retains the useful functional ideas of SURVIBTM
without its monolithic global-state implementation:

- Taylor powers;
- Simons--Parr--Finlan `1-r0/r` powers;
- bounded Ogilvie `(r-r0)/(r+r0)` powers;
- complete and half-angle Fourier functions;
- associated Legendre functions of `x` or `cos(x)`.

Products of associated Legendre and azimuthal Fourier functions provide a
natural orientational basis for intermolecular coordinates. Coordinate
scaling, fixed/free coefficient partitions and SVD rank/conditioning reports
will be used for genuinely fitted residual surfaces. QM-derived ZAFF constants
remain fixed and are not passed through that numerical fit.
