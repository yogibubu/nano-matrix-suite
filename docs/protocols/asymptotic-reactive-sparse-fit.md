# Asymptotic reactive functions from a frozen sparse data set

This is an additional analytic family under the unchanged
`dvr-sparse-analytic-fit.v1` acquisition policy. The existing KeyMaker action
`dvr.fit_analytic_surface` accepts `family: asymptotic_barrier` in the typed
`matrix.dvr.analytic_surface_request.v1` input. The shared owner is
`matrix_dvr.asymptotic_surface`, dispatched by `matrix_dvr.analytic_surface`.

The owner accepts existing data only. It has no QM/PES callback and cannot
acquire midpoint samples. A failed validation gate raises an error and keeps
the acquisition plan unchanged. Dense DVR/propagation nodes evaluate only the
frozen fitted function.

## Functional form

Use a declared internal reaction coordinate `q`, with independently supplied
separated-channel energies `EL` and `ER`:

```
z = a*(q-q0)
t = expit(z + b*log(cosh(z)))             a > 0, |b| < 1
V = EL + (ER-EL)*t^2*(3-2*t)
       + t*(1-t)*sum_k c[k]*T_k(2*t-1)
```

The bounded exponential coordinate guarantees exactly `V(-infinity)=EL` and
`V(+infinity)=ER`, with vanishing derivatives. The polynomial acts on a bounded
bond-order-like variable; it is not an unbounded Taylor expansion in a normal
coordinate. These constraints establish the energy limits; they do not supply
an independently known dispersion coefficient or prove remote-tail accuracy.

Optional analytic slopes at the same geometries enter the variable-projection
fit with a declared length scale. Held-out indices exclude both energies and
slopes during validation. The full data are refitted only after that gate
passes. Degree and nonlinear shape parameters are independent of DVR size.

## Typed fields

The existing request fields remain required. Supply additionally
`left_limit_cm`, `right_limit_cm` and `state_identity`; optionally `slopes` and
`gradient_length_scale`. One ordered `grid_axes` vector is accepted. Generation
outside the sampled interval requires explicit `asymptotic_extrapolation: true`.
Optional `potential_bounds_cm: [lower, upper]` rejects an unphysical generated
potential. Output includes coefficients, physical limits, fit residuals, policy
and request fingerprints, and zero QM evaluations for generated grids.

## H + CH4 qualification

The first application uses 30 already archived CBE geometries, their original
electronic energies and native analytic CBE gradients at exactly those same
geometries. The internal coordinate is `r(H-H)-r(C-H)`. Six of the 30 points are
held out. No new electronic job or sample geometry was introduced. Another 83
previously archived points provide an independent check without entering the fit.

The mass-weighted IRC remains the kinetic coordinate. The geometry-only map
between it and the internal fit coordinate must be supplied separately; changing
the potential coordinate does not authorize using a unit kinetic mass in it.

This one-dimensional electronic fit does not establish a complete molecular
SAM/LAM/rotation partition, excited TS channel Hamiltonian, or absolute rate.
Those qualifications must be reported separately.
